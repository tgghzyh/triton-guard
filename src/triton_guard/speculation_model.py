"""Derive edge, round and copy obligations for a speculative trace."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .rollback import check_rollback

_Record = dict[str, Any]
_LIMIT = 65_536
_PADDING = 1 << 32
_REJECT = (1 << 64) - 1
_CLOSED = (1 << 32) - 2
_COPY_ISSUES = (
    None,
    "wrong_row",
    "padding",
    "slot",
    "rolled_back",
    "unexpected_copy",
    "incomplete",
    "stale_source",
    "future_source",
)


def _bounds(events: list[_Record]) -> None:
    """Check the representation, including records beyond a failed transition."""
    if len(events) > _LIMIT:
        raise ValueError("too many speculative events for one proof")
    for event in events:
        if type(event) is not dict:
            raise ValueError("expected a speculative event object")
        for key, value in event.items():
            if key in ("parents", "accepted"):
                low = -1 if key == "parents" else 0
                if type(value) is list and len(value) > _LIMIT:
                    raise ValueError("too many speculative nodes for one proof")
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
    base: int
    last_event: int
    phase: int = 0
    code: int = 0
    copies: int = 0
    path: list[int] = field(default_factory=list)


@dataclass
class _Proof:
    calls: list[tuple[str, list[int], int | bool]] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)
    words: dict[int, tuple[int, int]] = field(default_factory=dict)

    def chain(
        self,
        active: _Round | None,
        event: _Record,
        actor: int,
        position: int,
        accepted: bool,
    ) -> None:
        """Carry the last admitted generation and selection on this row."""
        row, tag = event["row"], event["generation"]
        last, prior = self.words.get(row, (0, 0))
        mode = {"verify": 0, "resolve": 1, "copy": 2}[event["op"]]
        current = active.generation if active else 0
        owner = active.owner if active else 0
        code = active.code if active and mode else 0
        low = 0 if not mode else code if mode == 1 and code else _CLOSED
        result = (tag << 32) + low if accepted else _REJECT
        if accepted and last and result <= prior:
            raise ValueError("non-increasing speculative row state")
        self.calls.append(
            (
                "round_chain",
                [
                    prior,
                    row,
                    row,
                    last,
                    position,
                    current,
                    tag,
                    owner,
                    actor,
                    mode,
                    code,
                ],
                result,
            )
        )
        self.goals.append(f"{last} < {position}")
        if accepted:
            self.goals.append(f"Equal ({tag} * 4294967296 + {low}) {result}")
            if last:
                self.goals.append(f"{prior} < {result}")
            self.words[row] = position, result

    def budget(self, calls: int = 0, goals: int = 0) -> None:
        if len(self.calls) + calls > _LIMIT or len(self.goals) + goals > _LIMIT:
            raise ValueError("too many speculative obligations for one proof")

    def round_issue(
        self, active: _Round, row: int, actor: int, tag: int, action: int
    ) -> int:
        """Check the row before selecting the first identity or phase error."""
        current, phase = active.generation, active.phase
        args = [
            active.base,
            row,
            active.capacity,
            active.owner,
            actor,
            current,
            tag,
            phase,
            action,
            active.code,
        ]
        if active.base != row * active.capacity:
            raise ValueError("round base disagrees with opening")
        issue = 0
        if action == 3:
            # A new verify may change the owner but must advance the tag.
            issue = 2 if tag <= current else 3 if phase != 2 else 0
        elif current != tag:
            issue = 2 if tag < current else 3
        elif active.owner != actor:
            issue = 4
        elif action == 0 and phase != 0:
            issue = 5
        elif action == 1 and phase == 2:
            issue = 6 if active.code else 7
        elif action != phase or (action == 1 and not active.code):
            issue = 3
        self.calls.append(("round_issue", args, issue))
        return issue

    def finish(self, active: _Round) -> bool:
        accepted = len(active.path)
        self.budget(1, 1)
        complete = (
            active.phase == 2
            and accepted <= active.code
            and bool(accepted) == bool(active.code)
            and active.copies == int(accepted > 0)
        )
        args = [active.phase, active.code, accepted, active.copies]
        self.calls.append(("finish_round", args, complete))
        self.goals.append(_compare(active.phase, 2))
        return complete

    def open(
        self, active: _Round | None, event: _Record, pool: int, index: int, actor: int
    ) -> int | None:
        """Check the old round and every reference parent, even on rejection."""
        row, tag = event["row"], event["generation"]
        width, parents = event["capacity"], event["parents"]
        live = len(parents)
        old = phase = 0
        valid = True
        if active is not None:
            old, phase = active.generation, active.phase
            self.goals.append(f"{active.last_event} < {index}")
            issue = self.round_issue(active, row, actor, tag, 3)
            closed = self.finish(active)
            # Preserve the rollback checker's precedence for stale reuse
            # of an unfinished row.
            valid = self.newer(old, tag) and closed
            if valid != (issue == 0):
                raise ValueError("row reuse disagrees with retirement")
        self.budget(live + 1, live + 4)
        args = [int(active is not None), phase, old, tag, row, pool, width, live]
        valid = valid and width == pool and 0 < live <= width
        base = row * width if valid else _REJECT
        self.calls.append(("open_round", args, base))
        self.goals.extend(
            (f"0 < {live}", f"{live} < {width} + 1", f"Equal {pool} {width}")
        )
        if valid:
            self.goals.append(f"Equal ({row} * {width}) {row * width}")
        for child, parent in enumerate(parents):
            code = parent + 1
            self.calls.append(("draft_parent", [live, child, code], code <= child))
            self.goals.append(f"{code} < {child} + 1")
        return base if valid else None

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
            self.budget(3)
            # The out-of-range branch of accepted_edge ignores the parent.
            parent = active.parents[node] + 1 if node < live else 0
            valid = node < live and parent <= node and parent == previous
            code = node + 1 if valid else 0
            args = [live, node, parent, previous]
            self.calls.append(("extend", args, code))
            self.calls.append(
                ("edge_issue", args, 0 if valid else 1 if node >= live else 2)
            )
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
            self.budget(goals=2)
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
        active.copies += 1
        self.close(active, active.copies)
        if active.copies > 1:
            return "duplicate_copy"
        width, row, slot = active.capacity, event["row"], event["slot"]
        source_row, candidate = divmod(slot, width)
        count = len(active.parents)
        live = source_row == row and candidate < count
        location = 0 if source_row != row else candidate + 1 if live else _PADDING
        self.calls.append(("location", [row, width, count, slot], location))
        self.calls.append(("live_slot", [row, width, count, slot], live))
        base = f"{row} * {width}"
        if source_row < row:
            self.goals.append(f"{slot} < {base}")
        elif source_row > row:
            self.goals.append(f"{base} + {width} < {slot} + 1")
        elif live:
            self.goals.extend(
                (
                    f"{base} < {slot} + 1",
                    f"{slot} < {base} + {count}",
                    f"Equal ({base} + {location}) ({slot} + 1)",
                )
            )
        else:
            self.goals.extend(
                (f"{base} + {count} < {slot} + 1", f"{slot} < {base} + {width}")
            )
        seen = False
        if active.code and live and active.code != location:
            self.budget(len(active.path), len(active.path))
            for selected in active.path:
                args = [int(seen), selected + 1, location]
                seen |= selected == candidate
                self.calls.append(("path_seen", args, seen))
                self.goals.append(_compare(selected + 1, location))
        current, source = active.generation, event["source_generation"]
        issue = 0
        if not active.code:
            issue = 4 if live else 5
        elif source_row != row:
            issue = 1
        elif not live:
            issue = 2
        elif location != active.code:
            issue = 3 if seen else 4
        elif source is None:
            issue = 6
        elif source != current:
            issue = 7 if source < current else 8
        args = [
            active.code,
            location,
            int(seen),
            current,
            int(source is not None),
            source or 0,
        ]
        self.calls.append(("copy_issue", args, issue))
        if not active.code:
            return _COPY_ISSUES[issue]
        node = active.code - 1
        expected = active.base + node
        self.calls.append(("select", [row, width, active.code], expected))
        self.goals.extend(
            (
                f"Equal ({base} + {active.code}) ({expected} + 1)",
                f"Equal ({base} + {node}) {expected}",
                _compare(expected, slot),
            )
        )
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
        if issue:
            return _COPY_ISSUES[issue]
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
        issue = self.round_issue(active, event["row"], actor, tag, action)
        if allowed != (issue == 0):
            raise ValueError("round decision disagrees with identity or phase")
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
        if issue == 2:
            return "stale_generation"
        if issue == 3:
            return "incomplete"
        if issue == 4:
            return "wrong_request"
        if action == 0:
            return self.resolve(active, event["accepted"])
        return self.copy(active, event, target)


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
    pool = events[0]["capacity"]
    for index, event in enumerate(events):
        proof.budget()
        row, tag = event["row"], event["generation"]
        actor = aliases.setdefault(event["request"], len(aliases))
        active = rows.get(row)
        if event["op"] == "verify":
            base = proof.open(active, event, pool, index, actor)
            proof.chain(active, event, actor, index + 1, base is not None)
            if base is None:
                kind = "stale_generation"
                break
            parents, width = event["parents"], event["capacity"]
            rows[row] = _Round(actor, tag, parents, width, base, index)
        else:
            if active is None:
                raise ValueError("event has no matching verify round")
            blocked = (
                tag != active.generation
                or actor != active.owner
                or active.phase != int(event["op"] == "copy")
            )
            if blocked:
                proof.chain(active, event, actor, index + 1, False)
            kind = proof.observe(active, actor, index, event)
            if kind:
                break
            if blocked:
                raise ValueError("unexpected speculative phase advance")
            proof.chain(active, event, actor, index + 1, True)
    if kind is None:
        for row, active in rows.items():
            issue = proof.round_issue(active, row, active.owner, active.generation, 2)
            if issue or not proof.finish(active):
                raise ValueError("unfinished speculative round")
        kind = "ok"
    proof.budget()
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
