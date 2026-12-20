"""Reduce a failing trace and export an offline standard-library test."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .lifetime import LifetimeTrace, check_lifetime
from .rollback import check_rollback
from .trace import read_events, replay

_Record = dict[str, Any]
_Trace = list[_Record]
_Check = Callable[[_Trace], _Record]

# Static entry points. No fields from a trace are interpolated into Python.
_CHECKS: dict[str, _Check] = {
    "replay": lambda events: replay(events).as_dict(),
    "lifetime": lambda events: check_lifetime(events).as_dict(),
    "rollback": lambda events: check_rollback(events).as_dict(),
}
_IMPORTS = {
    "replay": ("trace", "replay"),
    "lifetime": ("lifetime", "check_lifetime"),
    "rollback": ("rollback", "check_rollback"),
}
_EXTRA = {
    "replay": (),
    "lifetime": ("lifetime",),
    "rollback": ("speculative", "rollback"),
}


def _demo() -> _Trace:
    trace = LifetimeTrace()
    trace.allocate(0, "A", 5)
    delayed = trace.plan_write("A", 5)
    trace.allocate(0, "B", 2)
    trace.release(1, "A", 5)
    trace.allocate(2, "B", 5)
    trace.complete(2, trace.plan_write("B", 5))
    trace.complete(3, delayed)
    return trace.events


def _batch(events: _Trace, first: _Record) -> _Trace:
    # A batch has no dependencies on the preceding steps. Retain the
    # conflicting writer or cached prefix owner as well as the offending row.
    batch = next(e for e in events if e["step"] == first["step"])
    names = {first["request"], first["other_request"]}
    keep = []
    slots = []
    start = 0
    for i, name in enumerate(batch["requests"]):
        stop = start + batch["lengths"][i] - batch["prefix_lengths"][i]
        if name in names:
            keep.append(i)
            slots.extend(batch["slot_mapping"][start:stop])
        start = stop
    reduced = dict(batch, slot_mapping=slots)
    for field in ("requests", "lengths", "prefix_lengths", "block_table"):
        reduced[field] = [batch[field][i] for i in keep]
    return [reduced]


def _producer(e: _Record, first: _Record) -> bool:
    # A stale tag alone may reproduce a diagnostic. Keep its observed
    # producer so that the reuse is still visible to the reader.
    if first["kind"] == "stale_source":
        return (e["op"], e["row"], e["generation"]) == (
            "verify",
            first["row"],
            first["actual"],
        )
    if first["kind"] == "stale_write":
        page = (first["block"], first["actual"])
        if e["op"] == "alloc":
            return (e["block"], e["generation"]) == page
        if e["op"] == "detach":
            return (e["target"], e["target_generation"]) == page
    return False


def _related(events: _Trace, first: _Record) -> _Trace:
    """Keep a whole row or trace page dependencies back through detach."""
    if "row" in first:
        return [e for e in events if e["row"] == first["row"]]
    needed = {first["block"]}
    selected = []
    for e in reversed(events):
        if e["block"] in needed or e.get("target") in needed:
            selected.append(e)
            needed.add(e["block"])
    return selected[::-1]


def _history(
    events: _Trace, check: _Check, first: _Record, budget: int
) -> tuple[_Trace, int, bool]:
    # The first failure cannot change when structurally valid events are
    # appended. Locate the failing event before trying smaller histories.
    trials = 0
    lo, hi = 1, len(events)
    while lo < hi and trials < budget:
        mid = (lo + hi) // 2
        trials += 1
        if check(events[:mid]) == first:
            hi = mid
        else:
            lo = mid + 1
    events = events[:hi]
    if lo < hi:
        return events, trials, True
    last = events[-1]
    # Deleting a chunk can split an unrelated alloc/release or verify/resolve
    # pair, which then masks the original finding. Drop unrelated histories
    # together before trying smaller chunks. Recheck each proposed shortcut.
    related = _related(events, first)
    start = next((i for i, e in enumerate(related) if _producer(e, first)), 0)
    for subset in (related[start:], related) if start else (related,):
        if len(subset) < len(events) and trials < budget:
            trials += 1
            if check(subset) == first:
                events = subset
                break
    chunks = 2
    while True:
        removable = [
            i for i, e in enumerate(events) if e is not last and not _producer(e, first)
        ]
        if not removable:
            return events, trials, False
        width = (len(removable) + chunks - 1) // chunks
        for i in range(0, len(removable), width):
            if trials >= budget:
                return events, trials, True
            remove = set(removable[i : i + width])
            trial = [e for j, e in enumerate(events) if j not in remove]
            trials += 1
            if check(trial) == first:
                events = trial
                chunks = max(2, chunks - 1)
                break
        else:
            if width == 1:
                return events, trials, False
            chunks *= 2


_TEST = '''"""Replay the recorded diagnostic with Python 3.10 or newer."""

import json
import unittest
from pathlib import Path

from guard_snapshot.trace import read_events
from guard_snapshot.{module} import {function}


class TestTrace(unittest.TestCase):
    def test_first_failure(self):
        folder = Path(__file__).resolve().parent
        expected = json.loads((folder / "report.json").read_text("utf-8"))["reduced"]
        observed = {function}(read_events(folder / "trace.jsonl"))
        self.assertFalse(observed.ok)
        self.assertNotEqual(observed.kind, "incomplete")
        self.assertEqual(observed.as_dict(), expected)
        print(observed)


if __name__ == "__main__":
    unittest.main()
'''


def _write(out: Path, events: _Trace, report: _Record) -> None:
    command = report["command"]
    module, function = _IMPORTS[command]
    src = Path(__file__).resolve().parent
    license_file = src / "_license.txt"
    if not license_file.is_file():
        license_file = src.parent.parent / "LICENSE"  # source checkout
    files = {
        "trace.jsonl": "".join(
            json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n"
            for event in events
        ),
        "report.json": json.dumps(report, indent=2, sort_keys=True) + "\n",
        "test_repro.py": _TEST.format(module=module, function=function),
        "guard_snapshot/__init__.py": "",
        "LICENSE": license_file.read_text("utf-8"),
        "README.md": (
            "# Reproduce a cache trace failure\n\n"
            f"Triton Guard {report['version']} detected **{report['reduced']['kind']}** "
            f"at step {report['reduced']['step']}. "
            f"Reduction kept {len(events)} of {report['events_before']} records.\n\n"
            "Run `python -B -S test_repro.py` with Python 3.10 or newer. "
            "A passing test confirms the recorded diagnostic. "
            "This runs the bundled checkers against metadata only. "
            "It does not execute a model, a scheduler or a GPU kernel.\n\n"
            f"With your own Triton Guard installation, run `triton-guard {command} trace.jsonl`. "
            "Expect exit code 1. Compare original and reduced coordinates in `report.json`. "
            "Review aliases, lengths and resource IDs before sharing.\n"
        ),
    }
    for name in ("layout", "paged", "trace", *_EXTRA[command]):
        files[f"guard_snapshot/{name}.py"] = (src / f"{name}.py").read_text("utf-8")
    out.mkdir(mode=0o700)
    (out / "guard_snapshot").mkdir()
    for filename, content in files.items():
        with (out / filename).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)


def minimize(path: str | Path | None, out: str | Path, *, budget: int = 256) -> _Record:
    """Write one reproducible failure to a new folder. None runs a synthetic example.

    The budget bounds trial replays of ordered histories. A final replay
    always verifies the reduced witness before any files are written.
    """
    from . import __version__

    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    events = _demo() if path is None else list(read_events(path))
    if "version" in events[0]:
        command = "replay"
    elif events[0].get("op") in ("verify", "resolve", "copy"):
        command = "rollback"
    else:
        command = "lifetime"
    check = _CHECKS[command]
    first = check(events)
    if first["ok"] or first["kind"] == "incomplete":
        raise ValueError(f"no reproducible failure ({first['kind']})")

    relative: set[str] = set()
    if command == "replay":
        reduced, trials, limited = _batch(events, first), 0, False
        relative = {"row", "other_row", "slot_index"}
    else:
        reduced, trials, limited = _history(events, check, first, budget)
    result = check(reduced)
    if any(result[k] != v for k, v in first.items() if k not in relative):
        raise ValueError("reduction changed the first diagnostic")
    report: _Record = dict(
        version=__version__,
        command=command,
        demo=path is None,
        original=first,
        reduced=result,
        events_before=len(events),
        events_after=len(reduced),
        trials=trials,
        limit_reached=limited,
    )
    if command == "replay":
        report["rows_before"] = sum(len(e["requests"]) for e in events)
        report["rows_after"] = len(reduced[0]["requests"])
    _write(Path(out), reduced, report)
    return report
