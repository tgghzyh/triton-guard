"""Derive edge, round and copy obligations for a speculative trace."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .rollback import check_rollback

_Record = dict[str, Any]


def _bounds(events: list[_Record]) -> None:
    """Check the representation, including records beyond a failed transition."""
    for event in events:
        if type(event) is not dict:
            raise ValueError("expected a speculative event object")
        for key, value in event.items():
            if key in ("parents", "accepted"):
                low = -1 if key == "parents" else 0
                if type(value) is not list or any(
                    type(n) is not int or not low <= n < 2**32 for n in value
                ):
                    raise ValueError(f"invalid {key} indices")
            elif key in ("op", "request"):
                if type(value) is not str:
                    raise ValueError(f"expected a string for {key}")
            elif key != "source_generation" or value is not None:
                width = 64 if key == "slot" else 32
                if type(value) is not int or not 0 <= value < 2**width:
                    raise ValueError(f"expected an unsigned {width}-bit {key}")


def _compare(left: int, right: int) -> str:
    if left == right:
        return f"Equal {left} {right}"
    return f"{min(left, right)} < {max(left, right)}"


@dataclass
class _Round:
    owner: int
    generation: int
    parents: list[int]
    capacity: int
    last_event: int
    path: list[int] | None = None
    copies: int = 0

    @property
    def phase(self) -> int:
        if self.path is None:
            return 0
        return 1 if self.path and not self.copies else 2


@dataclass
class _Proof:
    calls: list[tuple[str, list[int], int | bool]] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)

    def resolve(self, active: _Round, path: list[int]) -> str | None:
        # Zero represents the initial state. Adding one keeps it distinct
        # from candidate zero, even on a tree with multiple roots.
        previous = 0
        live = len(active.parents)
        for node in path:
            # The out-of-range branch of accepted_edge ignores the parent.
            parent = active.parents[node] + 1 if node < live else 0
            valid = node < live and parent == previous
            self.calls.append(("edge", [live, node, parent, previous], valid))
            if node >= live:
                self.goals.append(f"{live} < {node} + 1")
                return "node"
            self.goals.extend(
                (
                    f"{node} < {live}",
                    f"{parent} < {node} + 1",
                    _compare(parent, previous),
                )
            )
            if not valid:
                return "path"
            previous = node + 1
        active.path = path
        if not path:
            self.close(active, 0)
        return None

    def close(self, active: _Round, copies: int) -> None:
        assert active.path is not None
        accepted = len(active.path)
        needed = int(accepted > 0)
        self.calls.append(("resolution", [accepted, copies], copies == needed))
        self.goals.extend((_compare(accepted, 0), _compare(copies, needed)))

    def copy(self, active: _Round, event: _Record) -> str | None:
        assert active.path is not None
        self.close(active, active.copies + 1)
        if active.copies:
            return "duplicate_copy"
        width, row, slot = active.capacity, event["row"], event["slot"]
        source_row, candidate = divmod(slot, width)
        live = source_row == row and candidate < len(active.parents)
        if not active.path:
            return "rolled_back" if live else "unexpected_copy"
        node, current = active.path[-1], active.generation
        expected = row * width + node
        self.goals.extend(
            (f"Equal ({row} * {width} + {node}) {expected}", _compare(expected, slot))
        )
        tag = event["source_generation"]
        if tag is None:
            # A different slot is already a contradiction. Never invent a tag.
            self.calls.append(("slot", [row, width, node], expected))
        else:
            self.goals.append(_compare(current, tag))
            self.calls.append(
                (
                    "copy",
                    [row, width, node, current, tag, slot],
                    expected == slot and current == tag,
                )
            )
        if expected != slot:
            if source_row != row:
                return "wrong_row"
            if not live:
                return "padding"
            return "slot" if candidate in active.path else "rolled_back"
        if tag is None:
            return "incomplete"
        if current != tag:
            return "stale_source" if tag < current else "future_source"
        active.copies += 1
        return None

    def observe(
        self, active: _Round, actor: int, index: int, event: _Record
    ) -> str | None:
        tag, current = event["generation"], active.generation
        action = int(event["op"] == "copy")
        phase = active.phase
        args = [active.owner, actor, current, tag, phase, action]
        allowed = active.owner == actor and tag == current and phase == action
        self.calls.append(("round", args, allowed))
        self.goals.extend(
            (
                f"{active.last_event} < {index}",
                _compare(active.owner, actor),
                _compare(current, tag),
                _compare(phase, action),
            )
        )
        active.last_event = index
        if tag != current:
            return "stale_generation" if tag < current else "incomplete"
        if active.owner != actor:
            return "wrong_request"
        if action == 0:
            return (
                "duplicate_resolve"
                if phase
                else self.resolve(active, event["accepted"])
            )
        return "incomplete" if phase == 0 else self.copy(active, event)


def analyze(events: list[_Record]) -> _Record:
    """Check one fixed-width pool, stopping at the first proven contradiction."""
    _bounds(events)
    # Reuse the schema and topological checks on the entire file. Cross-check
    # its verdict against the obligations derived directly from the events.
    reference = check_rollback(events)
    if reference.kind == "incomplete":
        return dict(
            kind="incomplete",
            step=reference.step,
            detail=str(reference),
            calls=[],
            goals=[],
        )
    proof = _Proof()
    rows: dict[int, _Round] = {}
    aliases: dict[str, int] = {}
    kind: str | None = None
    for index, event in enumerate(events):
        row, tag = event["row"], event["generation"]
        actor = aliases.setdefault(event["request"], len(aliases))
        active = rows.get(row)
        if event["op"] == "verify":
            if active is not None:
                old = active.generation
                proof.calls.append(("generation", [old, tag], old == tag))
                proof.goals.extend(
                    (f"{active.last_event} < {index}", _compare(old, tag))
                )
                if tag <= old:
                    kind = "stale_generation"
                    break
                if active.phase != 2:
                    raise ValueError("cannot reopen an unfinished round")
            parents, width = event["parents"], event["capacity"]
            proof.goals.extend((f"0 < {len(parents)}", f"{len(parents)} < {width} + 1"))
            rows[row] = _Round(actor, tag, parents, width, index)
        else:
            if active is None:
                raise ValueError("event has no matching verify round")
            kind = proof.observe(active, actor, index, event)
            if kind:
                break
    if kind is None:
        if any(active.phase != 2 for active in rows.values()):
            raise ValueError("unfinished speculative round")
        kind = "ok"
    step = None if kind == "ok" else events[index]["step"]
    if (kind, step) != (reference.kind, reference.step):
        raise ValueError("speculative evidence disagrees with rollback replay")
    return dict(
        kind=kind,
        step=step,
        detail=str(reference),
        calls=proof.calls,
        goals=proof.goals,
    )
