"""Independently consume the decisions appended after a model's replay."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from .proof import _json
from .trace import read_events

_Record = dict[str, Any]
_Call = tuple[str, tuple[int, ...], int | bool]
_SNAPSHOTS = ("before", "retained", "copied")
_OBSERVED = {
    "scatter": ("source", "before", "after", "addresses"),
    "prefix": ("version", "block_table", "slot_mapping"),
    "ownership": _SNAPSHOTS,
    "tickets": _SNAPSHOTS,
    "speculation": ("slot", "source_generation"),
}


@dataclass
class _Cursor:
    calls: list[_Call]
    index: int = 0

    def take(self, name: str, *args: int, answer: int | bool) -> int | bool:
        # A numeric cursor of 1 is a different response from Boolean true.
        if self.index >= len(self.calls):
            raise ValueError(f"missing coverage decision {self.index} ({name})")
        command, values, result = self.calls[self.index]
        if (
            command != name
            or values != args
            or any(type(x) is not int for x in values)
            or type(result) is not type(answer)
            or result != answer
        ):
            raise ValueError(f"coverage decision mismatch at {self.index} ({name})")
        self.index += 1
        return result


def _writes(event: _Record, cursor: _Cursor) -> None:
    """Invert each recorded slot and bind it to the row's table and position."""
    size = event["block_size"]
    slots = iter(event["slot_mapping"])
    missing = object()
    for table, start, end in zip(
        event["block_table"], event["prefix_lengths"], event["lengths"], strict=True
    ):
        for position in range(start, end):
            slot = next(slots, missing)
            if type(slot) is not int:
                raise ValueError("missing recorded prefix slot")
            page, offset = divmod(slot, size)
            logical = position // size
            if (
                logical >= len(table)
                or table[logical] != page
                or logical * size + offset != position
            ):
                raise ValueError("prefix slot disagrees with the recorded table")
            cursor.take("slot", page, size, offset, answer=slot)
    if next(slots, missing) is not missing:
        raise ValueError("extra recorded prefix slot")


def _width(model: str, event: _Record, aliases: dict[str, int], cursor: _Cursor) -> int:
    """Bind the width after exact agreement on every scheduler field."""
    if model == "scatter":
        lanes = len(event["source"])
        if (
            lanes != len(event["addresses"])
            or lanes != len(event["slot_mapping"]) * event["width"]
        ):
            raise ValueError("scatter coverage needs every source and address lane")
        return lanes
    if model == "prefix":
        offset = 0
        for alias, start, stop in zip(
            event["requests"], event["prefix_lengths"], event["lengths"], strict=True
        ):
            owner = aliases.setdefault(alias, len(aliases))
            offset = cursor.take(
                "planned_row",
                offset,
                owner,
                owner,
                start,
                stop,
                start,
                stop,
                answer=offset + stop - start,
            )
        if offset != len(event["slot_mapping"]):
            raise ValueError("coverage row slices do not exhaust the writes")
        return offset
    op = event["op"]
    if op == "gap":
        raise ValueError("coverage cannot span a gap")
    if model == "speculation":
        if op == "copy":
            if event.get("source_generation") is None or event.get("slot") is None:
                raise ValueError("coverage needs a recorded copy slot and source")
            return 1
        return len(event["parents" if op == "verify" else "accepted"])
    if op != "detach":
        return 0
    words = event.get("words", 0)
    sizes = tuple(len(event.get(k, [])) for k in _SNAPSHOTS)
    if not words or sizes != (words, words, words):
        raise ValueError("coverage requires three complete detach snapshots")
    cursor.take("snapshot_extent", words, words, *sizes, answer=True)
    return int(words)


def bind_coverage(
    model: str,
    events: list[_Record],
    calls: list[_Call],
    coverage: str | Path | None,
    plan_sha: str | None,
) -> None:
    """Account for the complete suffix, including events after a finding."""
    if model not in _OBSERVED or not events or max(len(events), len(calls)) > 65536:
        raise ValueError("invalid coverage model or length")
    cursor = _Cursor(calls)
    consecutive = int(model in ("prefix", "scatter"))
    for previous, current in pairwise(events):
        start, stop = previous["step"], current["step"]
        if stop < start or (consecutive and stop - start != 1):
            raise ValueError("invalid coverage event order")
        cursor.take("event_order", start, stop, consecutive, answer=True)
    if model == "prefix":
        for event in events:
            _writes(event, cursor)

    if coverage is None:
        if plan_sha is not None:
            raise ValueError("unexpected coverage digest")
    else:
        path = Path(coverage)
        if not path.is_file() or path.stat().st_size > 16 * 1024**2:
            raise ValueError("expected a coverage file of at most 16 MiB")
        digest = hashlib.sha256()
        aliases: dict[str, int] = {}
        consumed = 0
        # Reconstruct the plan from observations independently of check_plan,
        # including identity, event order, nested arrays and exact JSON types.
        for index, scheduled in enumerate(read_events(path.absolute())):
            if index >= len(events):
                raise ValueError("extra scheduler event in coverage")
            actual = events[index]
            row = _json({k: v for k, v in actual.items() if k not in _OBSERVED[model]})
            if row != _json(scheduled):
                raise ValueError(f"coverage identity mismatch at event {index}")
            digest.update(row)
            width = _width(model, actual, aliases, cursor)
            consumed = cursor.take(
                "consume",
                consumed,
                len(events),
                index,
                scheduled["step"],
                actual["step"],
                width,
                width,
                answer=index + 1,
            )
        if consumed != len(events) or digest.hexdigest() != plan_sha:
            raise ValueError("coverage cursor or digest mismatch")
    if cursor.index != len(calls):
        raise ValueError(f"unexpected trailing coverage decision {cursor.index}")
