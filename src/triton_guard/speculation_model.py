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
    phase: int = 0
    code: int = 0
    path: list[int] = field(default_factory=list)


@dataclass
class _Proof:
    calls: list[tuple[str, list[int], int | bool]] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)

    def newer(self, previous: int, proposed: int) -> bool:
        fresh = previous < proposed
        self.calls.append(("newer", [previous, proposed], fresh))
        # Keep the order of the observations visible in the proof. Sorting
        # would yield the same goal for reuse 7 -> 8 and reuse 8 -> 7.
        if fresh:
            self.goals.append(f"{previous} < {proposed}")
        elif previous == proposed:
            self.goals.append(f"Equal {previous} {proposed}")
        else:
            self.goals.extend(
                (
                    f"{proposed} < {previous} + 1",
                    f"Equal {previous} ({proposed} + {previous - proposed})",
                )
            )
        return fresh

    def advance(self, active: _Round, action: int, code: int) -> int:
        if active.phase != action or (action == 1 and not code):
            target = 3
        else:
            target = 1 if action == 0 and code else 2
        self.calls.append(("advance", [active.phase, action, code], target))
        return target

    def resolve(self, active: _Round, path: list[int]) -> str | None:
        if active.phase:
            self.advance(active, 0, active.code)
            return "duplicate_resolve"
        # Zero represents the initial state. Adding one keeps it distinct
        # from candidate zero, even on a tree with multiple roots.
        previous = active.code
        live = len(active.parents)
        for node in path:
            # The out-of-range branch of accepted_edge ignores the parent.
            parent = active.parents[node] + 1 if node < live else 0
            valid = node < live and parent <= node and parent == previous
            code = node + 1 if valid else 0
            args = [live, node, parent, previous]
            self.calls.append(("extend", args, code))
            self.calls.append(("edge", args, valid))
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
            if not code:
                return "path"
            self.goals.extend((f"Equal ({node} + 1) {code}", f"{previous} < {code}"))
            previous = code
        active.code = previous
        active.phase = self.advance(active, 0, previous)
        active.path = path
        if not active.code:
            self.close(active, 0)
        return None

    def close(self, active: _Round, copies: int) -> None:
        accepted = len(active.path)
        needed = int(accepted > 0)
        self.calls.append(("resolution", [accepted, copies], copies == needed))
        self.goals.extend((_compare(accepted, 0), _compare(copies, needed)))

    def commit(self, active: _Round, actor: int, event: _Record) -> int | None:
        target = self.advance(active, 1, active.code)
        source = event["source_generation"]
        if source is None:
            return None
        row, slot, tag = event["row"], event["slot"], event["generation"]
        width, count, code = active.capacity, len(active.parents), active.code
        args = [
            active.phase,
            code,
            row,
            width,
            count,
            active.owner,
            actor,
            active.generation,
            tag,
            source,
            slot,
        ]
        if not (
            0 < code <= count
            and active.owner == actor
            and active.generation == tag == source
            and slot + 1 == row * width + code
        ):
            target = 3
        self.calls.append(("commit", args, target))
        return target

    def copy(self, active: _Round, event: _Record, target: int | None) -> str | None:
        duplicate = active.phase == 2 and active.code != 0
        self.close(active, 2 if duplicate else 1)
        if duplicate:
            return "duplicate_copy"
        width, row, slot = active.capacity, event["row"], event["slot"]
        source_row, candidate = divmod(slot, width)
        count = len(active.parents)
        live = source_row == row and candidate < count
        self.calls.append(("live_slot", [row, width, count, slot], live))
        base = f"{row} * {width}"
        if source_row < row:
            self.goals.append(f"{slot} < {base}")
        elif live:
            self.goals.extend((f"{base} < {slot} + 1", f"{slot} < {base} + {count}"))
        else:
            self.goals.append(f"{base} + {count} < {slot} + 1")
        if not active.code:
            return "rolled_back" if live else "unexpected_copy"
        node, current = active.code - 1, active.generation
        expected = row * width + node
        self.calls.append(("select", [row, width, active.code], expected))
        self.goals.extend(
            (
                f"Equal ({base} + {active.code}) ({expected} + 1)",
                f"Equal ({base} + {node}) {expected}",
                _compare(expected, slot),
            )
        )
        source = event["source_generation"]
        if source is None:
            # A different slot is already a contradiction. Never invent a tag.
            self.calls.append(("slot", [row, width, node], expected))
        else:
            if current != source:
                self.newer(current, source)
            else:
                self.goals.append(f"Equal {current} {source}")
            self.calls.append(
                (
                    "copy",
                    [row, width, node, current, source, slot],
                    expected == slot and current == source,
                )
            )
        if expected != slot:
            if source_row != row:
                return "wrong_row"
            if not live:
                return "padding"
            return "slot" if candidate in active.path else "rolled_back"
        if source is None:
            return "incomplete"
        if current != source:
            return "future_source" if current < source else "stale_source"
        if target != 2:
            raise ValueError("copy disagrees with round commit")
        active.phase = target
        return None

    def observe(
        self, active: _Round, actor: int, index: int, event: _Record
    ) -> str | None:
        tag, current = event["generation"], active.generation
        action = int(event["op"] == "copy")
        phase = active.phase
        args = [active.owner, actor, current, tag, phase, action]
        allowed = active.owner == actor and tag == current and phase == action
        target = self.commit(active, actor, event) if action else None
        if tag != current:
            self.newer(current, tag)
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
            return self.resolve(active, event["accepted"])
        return "incomplete" if phase == 0 else self.copy(active, event, target)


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
                proof.goals.append(f"{active.last_event} < {index}")
                if not proof.newer(old, tag):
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
