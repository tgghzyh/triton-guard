"""Extract ownership, retirement and copy obligations for one KV pool."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .lifetime import _advance, _Page, _validate

_Record = dict[str, Any]
_VECTORS = ("before", "retained", "copied")
_SNAPSHOT = {"words", *_VECTORS}
_ALLOC, _SHARE, _DROP, _READ, _WRITE = range(5)
_ACTION = {
    "alloc": _ALLOC,
    "share": _SHARE,
    "release": _DROP,
    "detach": _DROP,
    "read": _READ,
    "write": _WRITE,
}
_INVALID = 1 << 32


def _word(value: Any) -> bool:
    return type(value) is int and 0 <= value < 2**32


def _check_events(events: list[_Record]) -> None:
    """Validate the whole input, including events after the first violation."""
    if not events:
        raise ValueError("expected at least one ownership event")
    previous = -1
    for index, e in enumerate(events, 1):
        if not isinstance(e, dict):
            raise ValueError(f"event {index} must be an object")
        metadata = e
        if e.get("op") == "detach":
            metadata = {k: v for k, v in e.items() if k not in _SNAPSHOT}
            for name in _VECTORS:
                if name in e and (
                    not isinstance(e[name], list) or not all(map(_word, e[name]))
                ):
                    raise ValueError(f"event {index} needs u32 words in {name}")
            if "words" in e and (not _word(e["words"]) or e["words"] == 0):
                raise ValueError(f"event {index} needs a positive u32 word count")
        for key in ("step", "block", "generation", "target", "target_generation"):
            if key in metadata and not _word(metadata[key]):
                raise ValueError(f"event {index} needs a u32 {key}")
        previous = _validate(metadata, previous)


def _compare(left: int, right: int, expression: str | None = None) -> str:
    """Prove the observed numeric relation, even when equality failed."""
    lhs = expression or str(left)
    if left == right:
        return f"Equal {lhs} {right}"
    return f"{lhs} < {right}" if left < right else f"{right} < {lhs}"


@dataclass
class _State:
    """Last admitted scalar outputs and a sparse map of live alias bits."""

    generation: int
    refs: int
    frozen: int
    live: set[int] = field(default_factory=set)


@dataclass
class _Update:
    block: int
    actor: int
    member: int
    state: _State

    def commit(self, states: dict[int, _State], expected: _Page, request: str) -> None:
        # owner_member preserves every other alias for a non-allocation.
        # A fresh generation has its own empty set. Only the actor changes.
        state = self.state
        if self.member:
            state.live.add(self.actor)
        else:
            state.live.discard(self.actor)
        if (
            state.generation != expected.generation
            or state.refs != len(state.live)
            or state.refs != len(expected.holders)
            or state.frozen != int(expected.readonly)
            or self.member != int(request in expected.holders)
        ):
            raise ValueError("ownership transition disagrees with the lifetime checker")
        states[self.block] = state


@dataclass
class _Evidence:
    calls: list[tuple[str, list[int], bool | int]] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)

    def result(self, kind: str, step: int | None, detail: str) -> _Record:
        if kind == "incomplete":
            return dict(kind=kind, step=step, detail=detail, calls=[], goals=[])
        return dict(
            kind=kind, step=step, detail=detail, calls=self.calls, goals=self.goals
        )

    def transition(
        self, block: int, actor: int, action: int, tag: int, page: _State | None
    ) -> _Update | None:
        """Predict the scalar returns checked by the compiled Rattle driver."""
        old = page or _State(0, 0, 0)
        current, refs, frozen = old.generation, old.refs, old.frozen
        member = int(actor in old.live)
        if action == _ALLOC:
            known = int(page is not None)
            valid = refs == 0 and (not known or current + 1 == tag)
            stamp = tag if valid else _INVALID
            self.calls.append(("owner_stamp", [known, refs, current, tag], stamp))
            self.goals.append(_compare(refs, 0))
            if known:
                self.goals.append(_compare(current + 1, tag, f"({current} + 1)"))
                self.calls.append(("reusable", [refs, current, tag], valid))
            if not valid:
                return None
            current = stamp
            self.goals.append(_compare(stamp, tag))
        elif action == _WRITE:
            valid = tag == current and refs == member == 1 and frozen == 0
            self.goals.extend(
                [
                    _compare(tag, current),
                    _compare(refs, 1),
                    _compare(member, 1),
                    _compare(frozen, 0),
                ]
            )
        else:
            joining = int(action == _SHARE)
            valid = tag == current and refs > 0 and member + joining == 1
            self.goals.extend(
                [
                    _compare(tag, current),
                    _compare(refs, 0),
                    _compare(member + joining, 1, f"({member} + {joining})"),
                ]
            )

        count = refs + int(action in (_ALLOC, _SHARE)) - int(action == _DROP)
        args = [tag, current, refs, member, frozen]
        self.calls.append(("owner_refs", [action, *args], count if valid else _INVALID))
        if action == _WRITE:
            self.calls.append(("writable", args, valid))
        elif action != _ALLOC:
            self.calls.append(("reference", [*args[:4], int(action == _SHARE)], valid))
        if not valid:
            return None

        held = int(action != _DROP)
        locked = action if action in (_ALLOC, _SHARE) else frozen
        self.calls.extend(
            [
                ("owner_member", [action, actor, actor, member], held),
                ("owner_frozen", [action, frozen], locked),
            ]
        )
        # Conservation across a single alias update. Addition avoids signed
        # subtraction in the generated natural-number obligations.
        self.goals.append(f"Equal ({refs} + {held}) ({count} + {member})")
        if action != _ALLOC:
            self.goals.append(f"{locked} < 2")
            if frozen:
                self.goals.append(f"Equal {locked} 1")
        live = set() if action == _ALLOC else old.live
        return _Update(block, actor, held, _State(current, count, locked, live))

    def detach(self, e: _Record, snapshots: dict[int, list[int]]) -> _Record | None:
        step, block, target = e["step"], e["block"], e["target"]
        if not _SNAPSHOT.issubset(e) or any(
            len(e[name]) != e["words"] for name in _VECTORS
        ):
            return self.result("incomplete", step, "need a complete detach snapshot")
        earlier = snapshots.get(block)
        if earlier is not None and len(earlier) != e["words"]:
            return self.result("incomplete", step, "observed copy extent changed")
        self.goals.extend([_compare(block, target), f"0 < {e['words']}"])
        for i, (before, retained, copied) in enumerate(
            zip(e["before"], e["retained"], e["copied"], strict=True)
        ):
            # Check the synchronized copy first. Then check that an earlier
            # snapshot still agrees if no write or reuse intervened.
            values = [before] if earlier is None else [before, earlier[i]]
            for expected in values:
                args = [block, target, expected, retained, copied]
                valid = expected == retained == copied
                self.calls.append(("cow", args, valid))
                self.goals.extend(
                    [_compare(expected, retained), _compare(expected, copied)]
                )
                if not valid:
                    source = expected != retained
                    return self.result(
                        "source_changed" if source else "copy_mismatch",
                        step,
                        f"block {block if source else target} word {i} expected {expected}, "
                        f"observed {retained if source else copied}",
                    )
        snapshots[block] = e["retained"]
        snapshots[target] = e["copied"]
        return None


def analyze(events: list[_Record]) -> _Record:
    """Replay ownership metadata and check all supplied copy observations."""
    _check_events(events)
    pages: dict[int, _Page] = {}
    states: dict[int, _State] = {}
    aliases: dict[str, int] = {}
    snapshots: dict[int, list[int]] = {}
    evidence = _Evidence()
    for e in events:
        op, step = e["op"], e["step"]
        if op == "gap":
            return evidence.result("incomplete", step, "missing page history")
        block, request = e["block"], e["request"]
        if op != "alloc" and block not in states:
            return evidence.result("incomplete", step, "missing source allocation")
        # Intern strings by exact identity. In particular, r01 and r1 differ.
        actor = aliases.setdefault(request, len(aliases))
        source = evidence.transition(
            block, actor, _ACTION[op], e["generation"], states.get(block)
        )
        dest = None
        if source is not None and op == "detach":
            dst = e["target"]
            dest = evidence.transition(
                dst, actor, _ALLOC, e["target_generation"], states.get(dst)
            )
        allowed = source is not None and (op != "detach" or dest is not None)
        # Cross-check the existing lifetime implementation on its own map.
        # Stage both sides of a detach before changing either alias set.
        failure = _advance(pages, e, step)
        if allowed != (failure is None):
            raise ValueError("ownership decision disagrees with the lifetime checker")
        if failure is not None:
            return evidence.result(failure.kind, step, str(failure))
        if op == "detach":
            mismatch = evidence.detach(e, snapshots)
            if mismatch is not None:
                return mismatch
        elif op in ("alloc", "write"):
            snapshots.pop(block, None)
        for update in (source, dest):
            if update is not None:
                update.commit(states, pages[update.block], request)

    if all(e["op"] == "alloc" for e in events):
        return evidence.result(
            "incomplete", events[-1]["step"], "only initial allocations observed"
        )
    return evidence.result("ok", None, "observed ownership and copy decisions agree")
