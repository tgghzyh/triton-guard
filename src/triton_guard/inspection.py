"""Identify an ordered cache trace and summarize the validated stream."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

from .lifetime import LifetimeCheck, check_lifetime
from .rollback import RollbackCheck, check_rollback
from .trace import TraceCheck, read_events, replay

_Event = Mapping[str, Any]
_Result = TraceCheck | LifetimeCheck | RollbackCheck

TRACE_CHECKERS: dict[str, Callable[[Iterable[_Event]], _Result]] = {
    "replay": replay,
    "lifetime": check_lifetime,
    "rollback": check_rollback,
}


def trace_command(first: _Event) -> str:
    """Select one checker for the entire file. It validates every record."""
    if "version" in first:
        return "replay"
    if first.get("op") in ("verify", "resolve", "copy"):
        return "rollback"
    if "op" in first:
        return "lifetime"
    for field, command in (
        ("block_table", "paged"),
        ("parents", "speculative"),
        ("stride", "batch"),
    ):
        if field in first:
            raise ValueError(
                f"line 1 looks like an independent record. Try 'triton-guard {command}'"
            )
    raise ValueError(
        "line 1 must be a captured batch, KV page event or speculative round"
    )


_HINTS = {
    "replay": {
        "ok": "The planned writes agree with the supplied tables. Check page ownership separately.",
        "missing_block": "Check whether the gathered table covers the full sequence including the prefix.",
        "invalid_block": "Compare the physical block ID with the size of the captured KV pool.",
        "bounds": "Check the pool size and exclude padding from the active slot mapping.",
        "prefix": "Check cached lengths and give an extending request a private writable page.",
        "duplicate": "Check whether two appends share a destination slot in this batch.",
        "slot": "Compare the table and slot mapping in the same request order at this step.",
    },
    "lifetime": {
        "ok": "The recorded page operations agree. Check token slots with a batch trace.",
        "incomplete": "Capture the initial allocation and every reuse of this block without gaps.",
        "busy": "Check all holders released the page before its next allocation.",
        "released": "Check for duplicate releases or queued work that outlived the last holder.",
        "not_holder": "Check the request's allocation, share and release events for this block.",
        "duplicate_share": "Check whether the same holder registered a second reference.",
        "shared_write": "Detach the writing request to a private page before modifying a shared prefix.",
        "stale_write": "Check whether the page was recycled before a queued write completed.",
        "stale_generation": "Compare the event's generation with the latest allocation for this block.",
    },
    "rollback": {
        "ok": "The recorded paths and copies agree. Confirm tags came from the selected snapshots.",
        "stale_generation": "Check round ordering and advance the generation on each reuse of a row.",
        "wrong_request": "Match the request to the owner that opened this row and generation.",
        "duplicate_resolve": "Record one resolution per verify round.",
        "duplicate_copy": "Check for a second copy of the same resolved state.",
        "node": "Check accepted node IDs against the live candidates in the verify call.",
        "path": "Follow parent links from a root to the final accepted node.",
        "unexpected_copy": "Skip the copy when the entire draft was rejected.",
        "wrong_row": "Check the physical cache row after request reordering.",
        "padding": "Check that the selected node was produced in this round.",
        "slot": "Select the last accepted node using the full physical row capacity.",
        "rolled_back": "Check that the final copy excludes discarded candidates.",
        "stale_source": "Check for an old snapshot retained after this row was reused.",
        "future_source": "Check whether a newer round overwrote the snapshot before the copy.",
    },
}


def _hint(command: str, result: _Result) -> str:
    if isinstance(result, LifetimeCheck) and result.op == "gap":
        return (
            "Repeat the capture from the initial allocations without dropping events."
        )
    if isinstance(result, RollbackCheck) and result.kind == "incomplete":
        if result.expected == "source_generation":
            return "Record the actual producer tag stored with the selected snapshot."
        return (
            f"Record the missing {result.expected} event for this row and generation."
        )
    hint = _HINTS[command][result.kind]
    if isinstance(result, TraceCheck) and result.other_request:
        return f"Request {result.other_request} also references this slot. {hint}"
    return hint


def _observe(events: Iterable[_Event], summary: dict[str, Any]) -> Iterator[_Event]:
    aliases: set[str] = set()
    operations: dict[str, int] = {}
    for event in events:
        # The checker validates each event before resuming this generator.
        # Never interpret untrusted fields before they pass its schema.
        yield event
        summary.setdefault("first_step", event["step"])
        summary["last_step"] = event["step"]
        summary["records"] += 1
        if "requests" in event:
            aliases.update(event["requests"])
            summary["rows"] = summary.get("rows", 0) + len(event["requests"])
            summary["slots"] = summary.get("slots", 0) + len(event["slot_mapping"])
            for key in ("num_blocks", "block_size"):
                if summary.setdefault(key, event[key]) != event[key]:
                    summary[key] = None
        else:
            if "request" in event:
                aliases.add(event["request"])
            op = event["op"]
            operations[op] = operations.get(op, 0) + 1
            if op == "verify":
                summary["capacity"] = event["capacity"]
    summary["requests"] = len(aliases)
    if operations:
        summary["operations"] = operations


@dataclass(frozen=True, slots=True)
class Inspection:
    command: str
    result: _Result
    summary: dict[str, Any]
    hint: str

    def as_dict(self) -> dict[str, Any]:
        return dict(
            self.result.as_dict(),
            command=self.command,
            summary=self.summary,
            hint=self.hint,
        )

    def __str__(self) -> str:
        s = self.summary
        lines = [
            f"{self.command}  records {s['records']}  requests {s['requests']}  "
            f"steps {s['first_step']}..{s['last_step']}"
        ]
        if self.command == "replay":
            geometry = "varying pool geometry"
            if s["num_blocks"] and s["block_size"]:
                geometry = f"{s['num_blocks']} blocks x {s['block_size']} slots"
            lines.append(f"rows {s['rows']}  write slots {s['slots']}  {geometry}")
        else:
            counts = [f"{op} {n}" for op, n in s["operations"].items()]
            if "capacity" in s:
                counts.append(f"slots per row {s['capacity']}")
            lines.append("  ".join(counts))
        lines.extend((str(self.result), self.hint))
        return "\n".join(lines)


def inspect_trace(path: str | Path) -> Inspection:
    """Read a recording once, including the tail after a diagnostic."""
    events = read_events(path)
    first = next(events)
    command = trace_command(first)
    summary: dict[str, Any] = {"records": 0}
    stream = _observe(chain((first,), events), summary)
    try:
        result = TRACE_CHECKERS[command](stream)
    except (TypeError, ValueError) as exc:
        if command == "rollback" and not str(exc).startswith("line "):
            raise ValueError(f"line {summary['records'] + 1}: {exc}") from exc
        raise
    return Inspection(command, result, summary, _hint(command, result))
