"""Check every observed resume against the intervening recorded slot ranges."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import pairwise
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
    words: dict[str, int] = field(default_factory=dict)

    def _bound(self) -> None:
        if max(len(self.calls), len(self.goals)) > 65536:
            raise ValueError("too many prefix obligations for one proof")

    def batch(self, event: _Event) -> None:
        """Certify the writes of one individually validated batch.

        Every prefix contributes before the first write. In particular a
        later row in the same batch can already own a longer prefix.
        """
        tables, starts = event["block_table"], event["prefix_lengths"]
        protected: dict[int, int] = {}
        for table, start in zip(tables, starts, strict=True):
            for logical, page in enumerate(table):
                prior = protected.get(page, 0)
                width = max(prior, min(self.size, start - logical * self.size))
                self.calls.append(
                    ("protect", [prior, start, logical, self.size], width)
                )
                protected[page] = width
                self._bound()

        slots = event["slot_mapping"]
        cursor = 0
        for table, start, end in zip(tables, starts, event["lengths"], strict=True):
            for position in range(start, end):
                logical, offset = divmod(position, self.size)
                page, slot = table[logical], slots[cursor]
                args = [
                    position,
                    start,
                    end,
                    logical,
                    self.size,
                    offset,
                    page,
                    event["num_blocks"],
                    protected[page],
                    slot,
                ]
                self.calls.append(("mapped", args, True))
                self.goals.extend(
                    (
                        f"Equal ({logical} * {self.size} + {offset}) {position}",
                        f"Equal ({page} * {self.size} + {offset}) {slot}",
                    )
                )
                cursor += 1
                self._bound()
        # Preserve multiplicity when sorting. Equal destinations must
        # produce a failing adjacent pair, even across separate rows.
        for prior, current in pairwise(sorted(slots)):
            self.calls.append(("ordered", [prior, current], True))
            self._bound()

    def _earliest(
        self, resume_step: int, prior: _Span | None, candidate: _Span
    ) -> _Span:
        # (resume_step, 0) is a strict upper bound even on the first hit.
        step, index = (resume_step, 0) if prior is None else (prior.step, prior.index)
        earlier = (candidate.step, candidate.index) < (step, index)
        self.calls.append(
            ("earlier", [step, index, candidate.step, candidate.index], earlier)
        )
        if step == candidate.step:
            self.goals.append(f"Equal {step} {candidate.step}")
            a, b = candidate.index, index
        else:
            a, b = candidate.step, step
        self.goals.append(f"{a} < {b}" if earlier else f"{b} < {a} + 1")
        return candidate if earlier or prior is None else prior

    def _overlaps(
        self,
        old: _Row,
        new: _Row,
        page: int,
        cached: int,
        count: int,
        earliest: _Span | None,
    ) -> tuple[int, _Span | None]:
        writes = self.writes.get(page, [])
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
            prior = count
            end = min(span.stop, cached)
            count += max(0, end - span.start)
            if count >= 1 << 32:
                raise ValueError("prefix transition counts exceed u32")
            self.calls.append(("hits", [prior, span.start, span.stop, cached], count))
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
                    f"Equal ({prior} + {end}) ({count} + {span.start})"
                    if hit
                    else f"Equal {prior} {count}",
                ]
            )
            if hit:
                self.goals.append(
                    f"{span.stop} < {cached} + 1"
                    if span.stop <= cached
                    else f"{cached} < {span.stop}"
                )
                earliest = self._earliest(new.step, earliest, span)
            self._bound()
        return count, earliest

    def _mapping(
        self, old: _Row, new: _Row, logical: int, page: int, prior: int
    ) -> tuple[int | None, int, int]:
        """Check the old extent and add one changed or missing entry at most."""
        base = logical * self.size
        cached = min(self.size, old.length - base)
        self.calls.append(("extent", [old.length, base, self.size], cached))
        self.goals.extend(
            [
                f"Equal ({logical} * {self.size}) {base}",
                f"0 < {cached}",
                f"{cached} < {self.size} + 1",
                f"{base} + {cached} < {old.length} + 1",
                f"Equal ({base} + {cached}) {old.length}"
                if cached < self.size
                else f"Equal {cached} {self.size}",
            ]
        )
        present = logical < len(new.pages)
        current = new.pages[logical] if present else None
        changed = prior + int(page != current)
        self.calls.append(
            ("remaps", [prior, page, current or 0, int(present)], changed)
        )
        self.goals.extend(
            [
                f"{logical} < {len(new.pages)}"
                if present
                else f"{len(new.pages)} < {logical} + 1",
                f"Equal ({prior} + 1) {changed}"
                if changed != prior
                else f"Equal {prior} {changed}",
            ]
        )
        self._bound()
        return current, cached, changed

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
        changed = hits = covered = 0
        first = None
        remap = None
        seen: set[int] = set()
        for logical, page in enumerate(old.pages):
            current, cached, changed = self._mapping(old, new, logical, page, changed)
            covered += cached
            if current is None:
                # Shortened tables are possible only with a prefix-length error.
                continue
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
                continue
            self.goals.append(
                f"Equal ({current} * {self.size} + {last}) {page * self.size + last}"
            )
            # Repeated physical pages cover nested [0, cached) intervals.
            # The first retained occurrence has the largest live extent.
            if page in seen:
                continue
            seen.add(page)
            hits, first = self._overlaps(old, new, page, cached, hits, first)
        if max(changed, hits) >= 1 << 32:
            raise ValueError("prefix transition counts exceed u32")
        code = 1 if old.length != new.prefix else 2 if changed else 3 if hits else 0
        prior = self.words[old.alias]
        word = prior if code else (new.step << 32) + new.length
        self.calls.append(
            (
                "prefix_chain",
                [
                    prior,
                    self.aliases[old.alias],
                    self.aliases[new.alias],
                    old.step,
                    new.step,
                    old.length,
                    covered,
                    new.prefix,
                    new.length,
                    changed,
                    hits,
                ],
                word,
            )
        )
        self.goals.extend(
            (
                f"Equal ({old.step} * 4294967296 + {old.length}) {prior}",
                f"Equal {old.length} {covered}",
                f"Equal {prior} {word}" if code else f"{prior} < {word}",
            )
        )
        if not code:
            self.goals.append(f"Equal ({new.step} * 4294967296 + {new.length}) {word}")
            self.words[new.alias] = word
        self.calls.append(("diagnosis", [old.length, new.prefix, changed, hits], code))
        self.calls.append(
            (
                "transition",
                [old.step, new.step, old.length, new.prefix, new.length, changed, hits],
                code == 0,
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
    # Include the entire valid batch stream, even after a history fault.
    # Only the transition proof stops at the first failed resume.
    for event in events:
        proof.batch(event)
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
            else:
                word = (row.step << 32) + row.length
                proof.words[name] = word
                proof.calls.append(("prefix_entry", [row.step, row.length], word))
                proof.goals.append(
                    f"Equal ({row.step} * 4294967296 + {row.length}) {word}"
                )
                proof._bound()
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
