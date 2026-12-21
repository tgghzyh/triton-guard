"""Bind the ordered prefix replay to validated worker slots and prior results."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from itertools import pairwise
from operator import attrgetter
from typing import Any, NamedTuple


class _Write(NamedTuple):
    step: int
    position: int
    writer: int
    first: int
    last: int


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("inconsistent prefix transition evidence")


def _record(
    event: dict[str, Any], ids: dict[str, int], writes: dict[int, list[_Write]]
) -> None:
    """Read runs from actual slot adjacency, splitting at page and row boundaries."""
    slots = event["slot_mapping"]
    size = event["block_size"]
    cursor = 0
    for row, name in enumerate(event["requests"]):
        limit = cursor + event["lengths"][row] - event["prefix_lengths"][row]
        while cursor < limit:
            start = cursor
            cursor += 1
            while (
                cursor < limit
                and slots[cursor] == slots[cursor - 1] + 1
                and slots[cursor] % size != 0
            ):
                cursor += 1
            write = _Write(
                event["step"], start, ids[name], slots[start], slots[cursor - 1]
            )
            writes.setdefault(write.first // size, []).append(write)
    if cursor != len(slots):
        raise ValueError("unaccounted prefix writes")


def _batch(event: dict[str, Any], take: Callable[..., int | bool]) -> None:
    """Reconstruct each destination by walking page ranges, not tokens in a prefix."""
    size = event["block_size"]
    limits: dict[int, int] = {}
    for row, pages in enumerate(event["block_table"]):
        prefix = event["prefix_lengths"][row]
        full, partial = divmod(prefix, size)
        for logical, page in enumerate(pages):
            prior = limits.get(page, 0)
            width = take("protect", prior, prefix, logical, size)
            cached = size if logical < full else partial if logical == full else 0
            _require(width == max(prior, cached))
            limits[page] = width

    slots = event["slot_mapping"]
    cursor = 0
    for row, pages in enumerate(event["block_table"]):
        start, end = event["prefix_lengths"][row], event["lengths"][row]
        position = start
        for logical, page in enumerate(pages):
            base = logical * size
            for offset in range(max(0, start - base), min(size, end - base)):
                _require(position == base + offset and cursor < len(slots))
                slot = slots[cursor]
                _require(divmod(slot, size) == (page, offset))
                _require(limits[page] <= offset and page < event["num_blocks"])
                admitted = take(
                    "mapped",
                    position,
                    start,
                    end,
                    logical,
                    size,
                    offset,
                    page,
                    event["num_blocks"],
                    limits[page],
                    slot,
                )
                _require(admitted is True)
                cursor += 1
                position += 1
        _require(position == end)

    unique = set(slots)
    _require(cursor == len(slots) == len(unique))
    for lower, upper in pairwise(sorted(unique)):
        _require(take("ordered", lower, upper) is True)


def bind(
    events: list[dict[str, Any]], take: Callable[..., int | bool]
) -> tuple[str, int | None]:
    """Consume each occurrence and propagate its result to dependent calls."""
    for event in events:
        _batch(event, take)
    ids: dict[str, int] = {}
    previous: dict[str, tuple[int, int, list[int]]] = {}
    packed: dict[int, int] = {}
    writes: dict[int, list[_Write]] = {}
    for event in events:
        step, size = event["step"], event["block_size"]
        for row, name in enumerate(event["requests"]):
            owner = ids.setdefault(name, len(ids))
            length, table = event["lengths"][row], event["block_table"][row]
            prior = previous.get(name)
            previous[name] = (step, length, table)
            if prior is None:
                word = take("prefix_entry", step, length)
                _require(type(word) is int and divmod(word, 2**32) == (step, length))
                packed[owner] = word
                continue
            old_step, old_length, pages = prior
            covered = changes = hits = 0
            earliest = (step, 0)
            visited: set[int] = set()
            for logical, page in enumerate(pages):
                # Consume returned extents instead of reconstructing each page base.
                cached = take("extent", old_length, covered, size)
                _require(0 < cached <= size)
                covered += cached
                present = logical < len(table)
                current = table[logical] if present else 0
                previous_changes = changes
                changes = take("remaps", changes, page, current, int(present))
                same = present and take("page", page, current, size, cached - 1)
                _require(changes == previous_changes + int(not same))
                if not same:
                    continue
                if page in visited:
                    continue
                visited.add(page)
                runs = writes.get(page, [])
                begin = bisect_right(runs, old_step, key=attrgetter("step"))
                for i in range(begin, len(runs)):
                    write = runs[i]
                    physical, start = divmod(write.first, size)
                    stop = write.last % size + 1
                    conflict = take(
                        "conflict",
                        size,
                        start,
                        stop,
                        cached,
                        page,
                        physical,
                        current,
                        owner,
                        write.writer,
                        old_step,
                        write.step,
                        step,
                    )
                    if take("slot", physical, size, start) != write.first:
                        raise ValueError("prefix slot disagrees with recorded write")
                    previous_hits = hits
                    hits = take("hits", hits, start, stop, cached)
                    _require(0 <= hits - previous_hits <= stop - start)
                    _require(conflict is (hits > previous_hits))
                    if conflict:
                        candidate = (write.step, write.position)
                        first = take("earlier", *earliest, *candidate)
                        selected = candidate if first else earliest
                        _require(selected <= candidate and selected <= earliest)
                        earliest = selected
            _require(covered == old_length)
            _require(bool(hits) == (earliest[0] < step))
            prefix = event["prefix_lengths"][row]
            prior_word = packed[owner]
            _require(divmod(prior_word, 2**32) == (old_step, old_length))
            next_word = take(
                "prefix_chain",
                prior_word,
                owner,
                owner,
                old_step,
                step,
                old_length,
                covered,
                prefix,
                length,
                changes,
                hits,
            )
            _require(type(next_word) is int)
            diagnosis = take("diagnosis", old_length, prefix, changes, hits)
            if prefix != covered:
                _require(diagnosis == 1)
            elif changes:
                _require(diagnosis == 2)
            else:
                _require(diagnosis == (3 if earliest[0] < step else 0))
            valid = take(
                "transition",
                old_step,
                step,
                old_length,
                prefix,
                length,
                changes,
                hits,
            )
            _require(valid is (diagnosis == 0))
            if not valid:
                _require(next_word == prior_word)
                kind = {1: "prefix_length", 2: "page_changed", 3: "prefix_overwrite"}
                return kind[diagnosis], int(step)
            _require(
                next_word > prior_word and divmod(next_word, 2**32) == (step, length)
            )
            packed[owner] = next_word
        # No write in this batch belongs to an intervening step.
        _record(event, ids, writes)
    return "ok", None
