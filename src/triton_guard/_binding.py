"""Reconstruct ordered Rattle inputs independently of the proof producers."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import (
    _ownership_binding,
    _prefix_binding,
    _scatter_binding,
    _speculation_binding,
    _ticket_binding,
)
from .proof import _json
from .trace import read_events

_Record = dict[str, Any]
_Call = tuple[str, tuple[int, ...], int | bool]
_BINDERS = {
    "prefix": _prefix_binding.bind,
    "ownership": _ownership_binding.bind,
    "speculation": _speculation_binding.bind,
    "tickets": _ticket_binding.bind,
    "scatter": _scatter_binding.bind,
}


def bind_calls(
    model: str, events: list[_Record], calls: list[_Call]
) -> tuple[str, int | None]:
    """Reconstruct arguments from raw events and earlier scalar returns.

    Results are predictions until the external driver checks them. The
    consumer cannot look ahead, skip a repeated call, or append extra ones.
    """
    cursor = 0

    def take(command: str, *args: int) -> int | bool:
        nonlocal cursor
        if cursor == len(calls) or calls[cursor][:2] != (command, args):
            raise ValueError(f"Rattle input mismatch at decision {cursor} ({command})")
        result = calls[cursor][2]
        cursor += 1
        return result

    outcome = _BINDERS[model](events, take)
    if cursor != len(calls):
        raise ValueError(f"unconsumed Rattle decision {cursor}")
    return outcome


def write_slots(events: list[_Record]) -> Iterator[tuple[list[int], int]]:
    """Join every physical slot to its logical position, including first writes.

    Derive the arguments only from the table and the logical range. The
    recorded mapping supplies the expected return, never a page or offset.
    """
    for event in events:
        size = event["block_size"]
        cursor = 0
        for table, start, end in zip(
            event["block_table"], event["prefix_lengths"], event["lengths"], strict=True
        ):
            for position in range(start, end):
                logical, offset = divmod(position, size)
                page, recorded = table[logical], event["slot_mapping"][cursor]
                if recorded != page * size + offset:
                    raise ValueError("write disagrees with the logical prefix position")
                yield [page, size, offset], recorded
                cursor += 1
        if cursor != len(event["slot_mapping"]):
            raise ValueError("unused prefix writes")


def _projection(model: str, event: _Record) -> tuple[_Record, int]:
    """Keep scheduler facts separate from the observations under test."""
    if model == "scatter":
        fields = ("step", "num_blocks", "block_size", "width", "slot_mapping")
        return {k: event[k] for k in fields}, len(event["addresses"])
    if model == "prefix":
        keys = (
            "step",
            "requests",
            "lengths",
            "prefix_lengths",
            "block_size",
            "num_blocks",
        )
        return {k: event[k] for k in keys}, len(event["slot_mapping"])
    if model in ("ownership", "tickets"):
        if event["op"] == "gap":
            raise ValueError("coverage cannot include a gap")
        observed = {"before", "retained", "copied"}
        width = 0
        if event["op"] == "detach":
            width = event.get("words", 0)
            if not width or any(len(event.get(name, [])) != width for name in observed):
                raise ValueError("coverage requires all detach snapshots")
    else:
        observed = {"slot", "source_generation"}
        if event["op"] == "copy" and event.get("source_generation") is None:
            raise ValueError("coverage requires a recorded source generation")
        width = {
            "verify": len(event.get("parents", [])),
            "resolve": len(event.get("accepted", [])),
            "copy": 1,
        }[event["op"]]
    return {k: v for k, v in event.items() if k not in observed}, width


def _planned_width(model: str, row: _Record) -> int:
    if model == "scatter":
        return len(row["slot_mapping"]) * int(row["width"])
    if model == "prefix":
        return sum(row["lengths"]) - sum(row["prefix_lengths"])
    if model in ("ownership", "tickets"):
        return int(row.get("words", 0))
    if row["op"] == "copy":
        return 1
    return len(row["parents"] if row["op"] == "verify" else row["accepted"])


def check_plan(
    path: Path, model: str, events: list[_Record]
) -> tuple[str, list[tuple[str, list[int], int | bool]]]:
    """Check the whole schedule, including the tail after an early finding."""
    if not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError("expected a coverage JSONL file of at most 16 MiB")
    plan = list(read_events(path))
    if len(plan) > 65536:
        raise ValueError("too many coverage events")
    if len(plan) != len(events):
        raise ValueError(f"coverage expected {len(plan)} events, got {len(events)}")
    digest = hashlib.sha256()
    commands: list[tuple[str, list[int], int | bool]] = []
    aliases: dict[str, int] = {}
    cursor = 0
    for index, (planned, actual) in enumerate(zip(plan, events, strict=True)):
        projection, width = _projection(model, actual)
        # Canonical JSON distinguishes true, 1 and 1.0, unlike dict equality.
        if not isinstance(planned, dict) or _json(planned) != _json(projection):
            raise ValueError(f"coverage mismatch at event {index}")
        digest.update(_json(planned))
        expected = _planned_width(model, planned)
        if expected != width:
            raise ValueError(f"coverage width mismatch at event {index}")
        if model == "prefix":
            # Bind every logical range even when two different batches
            # have identical total write counts or physical slot sequences.
            offset = 0
            for row, name in enumerate(planned["requests"]):
                owner = aliases.setdefault(name, len(aliases))
                observed = aliases.setdefault(actual["requests"][row], len(aliases))
                start = planned["prefix_lengths"][row]
                end = planned["lengths"][row]
                row_args = [
                    offset,
                    owner,
                    observed,
                    start,
                    end,
                    actual["prefix_lengths"][row],
                    actual["lengths"][row],
                ]
                offset += end - start
                if not 0 <= offset < 2**32 or len(commands) >= 65536:
                    raise ValueError("invalid or oversized coverage schedule")
                commands.append(("planned_row", row_args, offset))
            if offset != width:
                raise ValueError(f"coverage rows disagree at event {index}")
        elif actual.get("op") == "detach":
            extents = [
                planned["words"],
                actual["words"],
                *(len(actual[k]) for k in ("before", "retained", "copied")),
            ]
            commands.append(("snapshot_extent", extents, True))
        args = [
            cursor,
            len(plan),
            index,
            planned["step"],
            actual["step"],
            expected,
            width,
        ]
        cursor += 1
        commands.append(("consume", args, cursor))
        if len(commands) > 65536:
            raise ValueError("too many coverage decisions")
    return digest.hexdigest(), commands
