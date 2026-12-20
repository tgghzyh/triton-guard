"""Extract ownership, retirement and copy obligations for one KV pool."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .lifetime import _advance, _Page, _validate

_Record = dict[str, Any]
_VECTORS = ("before", "retained", "copied")
_SNAPSHOT = {"words", *_VECTORS}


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
class _Evidence:
    calls: list[tuple[str, list[int], bool]] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)

    def result(self, kind: str, step: int | None, detail: str) -> _Record:
        if kind == "incomplete":
            return dict(kind=kind, step=step, detail=detail, calls=[], goals=[])
        return dict(
            kind=kind, step=step, detail=detail, calls=self.calls, goals=self.goals
        )

    def access(self, e: _Record, page: _Page) -> bool:
        tag, current = e["generation"], page.generation
        refs, member = len(page.holders), int(e["request"] in page.holders)
        self.goals.append(_compare(tag, current))
        if e["op"] == "write":
            frozen = int(page.readonly)
            args = [tag, current, refs, member, frozen]
            valid = tag == current and refs == 1 and member == 1 and not frozen
            self.calls.append(("writable", args, valid))
            self.goals.extend(
                [_compare(refs, 1), _compare(member, 1), _compare(frozen, 0)]
            )
        else:
            joining = int(e["op"] == "share")
            args = [tag, current, refs, member, joining]
            valid = tag == current and refs > 0 and member + joining == 1
            self.calls.append(("reference", args, valid))
            self.goals.extend(
                [
                    _compare(refs, 0),
                    _compare(member + joining, 1, f"({member} + {joining})"),
                ]
            )
        return valid

    def reuse(self, page: _Page, proposed: int) -> bool:
        refs, previous = len(page.holders), page.generation
        valid = not refs and previous + 1 == proposed
        self.calls.append(("reusable", [refs, previous, proposed], valid))
        self.goals.extend(
            [
                _compare(refs, 0),
                _compare(previous + 1, proposed, f"({previous} + 1)"),
            ]
        )
        return valid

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
    snapshots: dict[int, list[int]] = {}
    evidence = _Evidence()
    for e in events:
        op, step = e["op"], e["step"]
        if op == "gap":
            return evidence.result("incomplete", step, "missing page history")
        block = e["block"]
        allowed = True
        if op != "alloc":
            if block not in pages:
                return evidence.result("incomplete", step, "missing source allocation")
            allowed = evidence.access(e, pages[block])
        if allowed and op in ("alloc", "detach"):
            dst = e["target"] if op == "detach" else block
            if dst in pages:
                tag = e["target_generation"] if op == "detach" else e["generation"]
                allowed = evidence.reuse(pages[dst], tag)

        # _advance updates the reference set. All arguments above describe
        # the state before the operation, including the old target count.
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

    if not evidence.calls:
        return evidence.result(
            "incomplete", events[-1]["step"], "only initial allocations observed"
        )
    return evidence.result("ok", None, "observed ownership and copy decisions agree")
