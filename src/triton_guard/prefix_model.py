"""Check every observed resume against the intervening recorded slot ranges."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from operator import attrgetter
from typing import Any

from .continuity import ContinuityCheck, check_continuity
from .trace import _checked_batches

_Event = dict[str, Any]
_Call = tuple[str, list[int], bool | int]


@dataclass(frozen=True, slots=True)
class _Row:
    step: int
    alias: str
    prefix: int
    length: int
    pages: list[int]


@dataclass(frozen=True, slots=True)
class _Span:
    step: int
    index: int
    writer: str
    start: int
    stop: int
    slot: int


def _index_writes(event: _Event, index: dict[int, list[_Span]]) -> None:
    """Keep the first recorded slot of each row's contiguous in-page write.

    The batch checker has already validated every slot, including the tail
    of each span. No cached tokens need to be materialized.
    """
    size = event["block_size"]
    slots = event["slot_mapping"]
    cursor = 0
    for alias, begin, end in zip(
        event["requests"], event["prefix_lengths"], event["lengths"], strict=True
    ):
        limit = cursor + end - begin
        while cursor < limit:
            slot = slots[cursor]
            page, offset = divmod(slot, size)
            count = min(limit - cursor, size - offset)
            index.setdefault(page, []).append(
                _Span(event["step"], cursor, alias, offset, offset + count, slot)
            )
            cursor += count


def _incomplete(step: int | None, detail: str) -> _Event:
    return dict(kind="incomplete", step=step, detail=detail, calls=[], goals=[])


def _coverage(events: list[_Event]) -> _Event | None:
    """A recorded per-batch failure cannot stand in for a transition proof."""
    first = events[0]
    for n, (event, batch) in enumerate(_checked_batches(events)):
        step = event["step"]
        if step != first["step"] + n:
            return _incomplete(step, "missing batch in the prefix history")
        if any(event[k] != first[k] for k in ("num_blocks", "block_size")):
            return _incomplete(step, "changed prefix pool geometry")
        if not batch.ok:
            return _incomplete(step, f"check the individual batch first ({batch.kind})")
        for value in (
            step,
            event["num_blocks"],
            event["block_size"],
            *event["lengths"],
        ):
            if value >= 1 << 32:
                raise ValueError("prefix model requires u32 coordinates")
    return None


@dataclass
class _Proof:
    size: int
    aliases: dict[str, int]
    writes: dict[int, list[_Span]] = field(default_factory=dict)
    calls: list[_Call] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)
    resumes: int = 0

    def _bound(self) -> None:
        if max(len(self.calls), len(self.goals)) > 65536:
            raise ValueError("too many prefix obligations for one proof")

    def _overlaps(
        self, old: _Row, new: _Row, page: int, cached: int
    ) -> tuple[int, _Span | None]:
        writes = self.writes.get(page, [])
        count = 0
        earliest = None
        # The current batch is indexed only after all its resumes are checked.
        begin = bisect_right(writes, old.step, key=attrgetter("step"))
        for i in range(begin, len(writes)):
            span = writes[i]
            if span.writer == old.alias or not old.step < span.step < new.step:
                raise ValueError("intervening write outside its witness window")
            hit = span.start < cached
            args = [
                self.size,
                span.start,
                span.stop,
                cached,
                page,
                page,
                page,
                self.aliases[old.alias],
                self.aliases[span.writer],
                old.step,
                span.step,
                new.step,
            ]
            self.calls.append(("conflict", args, hit))
            self.calls.append(("slot", [page, self.size, span.start], span.slot))
            self.goals.extend(
                [
                    f"{old.step} < {span.step}",
                    f"{span.step} < {new.step}",
                    f"{span.start} < {span.stop}",
                    f"{span.stop} < {self.size} + 1",
                    f"Equal ({page} * {self.size} + {span.start}) {span.slot}",
                    f"{span.start} < {cached}"
                    if hit
                    else f"{cached} < {span.start} + 1",
                ]
            )
            if hit:
                end = min(span.stop, cached)
                count += end - span.start
                self.goals.append(f"Equal ({span.start} + {end - span.start}) {end}")
                if earliest is None:
                    earliest = span
            self._bound()
        return count, earliest

    def resume(self, old: _Row, new: _Row) -> ContinuityCheck | None:
        """Compare retained pages, then search indexed writes by slot and time."""
        self.resumes += int(old.length > 0)
        lo, hi = sorted((old.length, new.prefix))
        self.goals.extend(
            [
                f"{old.step} < {new.step}",
                f"Equal ({old.length} + {new.length - new.prefix}) {new.length}"
                if lo == hi
                else f"{lo} < {hi}",
                f"{new.prefix} < {new.length} + 1",
            ]
        )
        changed = hits = 0
        first = None
        remap = None
        seen: set[int] = set()
        for logical, page in enumerate(old.pages):
            if logical >= len(new.pages):
                # Shortened tables are possible only with a prefix-length error.
                changed += 1
                continue
            current = new.pages[logical]
            cached = min(self.size, old.length - logical * self.size)
            last = cached - 1
            self.calls.append(
                ("page", [page, current, self.size, last], page == current)
            )
            self.goals.append(f"{logical} * {self.size} + {last} < {old.length}")
            self._bound()
            if page != current:
                lo, hi = sorted((page, current))
                self.goals.append(
                    f"{lo} * {self.size} + {last} < {hi} * {self.size} + {last}"
                )
                if remap is None:
                    remap = (logical, page, current)
                changed += 1
                continue
            self.goals.append(
                f"Equal ({current} * {self.size} + {last}) {page * self.size + last}"
            )
            # Repeated physical pages cover nested [0, cached) intervals.
            # The first retained occurrence has the largest live extent.
            if page in seen:
                continue
            seen.add(page)
            overlap, span = self._overlaps(old, new, page, cached)
            hits += overlap
            if span is not None and (
                first is None or (span.step, span.index) < (first.step, first.index)
            ):
                first = span
        valid = old.length == new.prefix and changed == hits == 0
        if max(changed, hits) >= 1 << 32:
            raise ValueError("prefix transition counts exceed u32")
        self.calls.append(
            (
                "transition",
                [old.step, new.step, old.length, new.prefix, new.length, changed, hits],
                valid,
            )
        )
        self._bound()
        if old.length != new.prefix:
            return ContinuityCheck(
                "prefix_length",
                {},
                new.step,
                new.alias,
                old.step,
                expected=old.length,
                actual=new.prefix,
                field="prefix_lengths",
            )
        if remap is not None:
            logical, prior, actual = remap
            return ContinuityCheck(
                "page_changed",
                {},
                new.step,
                new.alias,
                old.step,
                logical_block=logical,
                expected=prior,
                actual=actual,
                field="block_table",
            )
        if first is not None:
            return ContinuityCheck(
                "prefix_overwrite",
                {},
                new.step,
                new.alias,
                old.step,
                other_request=first.writer,
                write_step=first.step,
                slot=first.slot,
            )
        return None


def analyze(events: list[_Event]) -> _Event:
    """Prove prefix transitions up to the first disagreement in recording order."""
    reference = check_continuity(events)
    missing = _coverage(events)
    if missing is not None:
        return missing
    aliases = dict.fromkeys(alias for e in events for alias in e["requests"])
    proof = _Proof(events[0]["block_size"], {a: i for i, a in enumerate(aliases)})
    last: dict[str, _Row] = {}
    for event in events:
        for name, start, end, table in zip(
            event["requests"],
            event["prefix_lengths"],
            event["lengths"],
            event["block_table"],
            strict=True,
        ):
            row = _Row(event["step"], name, start, end, table)
            if name in last:
                finding = proof.resume(last[name], row)
                if finding is not None:
                    if finding.diagnostic() != reference.diagnostic():
                        raise ValueError("prefix witness disagrees with continuity")
                    return dict(
                        kind=finding.kind,
                        step=finding.step,
                        detail=str(finding),
                        calls=proof.calls,
                        goals=proof.goals,
                    )
            last[name] = row
        _index_writes(event, proof.writes)
    if not reference.ok:
        raise ValueError("prefix model missed a continuity failure")
    if not proof.resumes:
        return _incomplete(None, "no request resumed with a nonempty historical prefix")
    return dict(
        kind="ok",
        step=None,
        detail=f"{proof.resumes} nonempty prefix resumes checked",
        calls=proof.calls,
        goals=proof.goals,
    )
