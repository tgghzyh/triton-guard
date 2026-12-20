"""Reduce a failing trace and export an offline standard-library test."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .continuity import check_continuity
from .inspection import TRACE_CHECKERS, trace_command
from .lifetime import LifetimeTrace
from .trace import read_events

_Record = dict[str, Any]
_Trace = list[_Record]
_Check = Callable[[_Trace], _Record]

# Static entry points. No fields from a trace are interpolated into Python.
_IMPORTS = {
    "continuity": ("continuity", "check_continuity"),
    "replay": ("trace", "replay"),
    "lifetime": ("lifetime", "check_lifetime"),
    "rollback": ("rollback", "check_rollback"),
}
_EXTRA = {
    "continuity": ("continuity",),
    "replay": (),
    "lifetime": ("lifetime",),
    "rollback": ("speculative", "rollback"),
}


def _demo(continuity: bool) -> _Trace:
    if continuity:
        package = Path(__file__).resolve().parent
        path = package / "_prefix-overwrite.jsonl"
        if package.parent.name == "src" and not path.exists():
            path = package.parent.parent / "examples" / "prefix-overwrite.jsonl"
        return list(read_events(path))
    trace = LifetimeTrace()
    trace.allocate(0, "A", 5)
    delayed = trace.plan_write("A", 5)
    trace.allocate(0, "B", 2)
    trace.release(1, "A", 5)
    trace.allocate(2, "B", 5)
    trace.complete(2, trace.plan_write("B", 5))
    trace.complete(3, delayed)
    return trace.events


def _rows(batch: _Record, names: set[str | None]) -> _Record:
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
    return reduced


def _window(events: _Trace, first: _Record) -> _Trace:
    # Keep the original coordinates. An observed pause must not turn into
    # a gap in the capture. If a witness appears again, keep every one of
    # its appends so reduction cannot introduce a new prefix discontinuity.
    reduced = []
    request = first["request"]
    selected = {request, first.get("other_request")}
    for batch in events:
        step = batch["step"]
        if step in (first["previous_step"], first["step"]):
            reduced.append(_rows(batch, {request}))
        elif first["previous_step"] < step < first["step"]:
            if selected.isdisjoint(batch["requests"]):
                selected.add(batch["requests"][0])
            reduced.append(_rows(batch, selected))
    return reduced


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
        self.assertEqual(observed.{serialize}(), expected)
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
        "test_repro.py": _TEST.format(
            module=module,
            function=function,
            serialize="diagnostic" if command == "continuity" else "as_dict",
        ),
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


def minimize(
    path: str | Path | None,
    out: str | Path,
    *,
    budget: int = 256,
    continuity: bool = False,
) -> _Record:
    """Write one reproducible failure to a new folder. None runs a synthetic example.

    The budget bounds trial replays of ordered histories. A final replay
    always verifies the reduced witness before any files are written.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    events = _demo(continuity) if path is None else list(read_events(path))
    reduced, report = _reduce(events, budget, continuity, path is None)
    _write(Path(out), reduced, report)
    return report


def _recording_digest(events: _Trace) -> str:
    """Cover even the events that reduction removes, independent of JSON spacing."""
    digest = hashlib.sha256()
    for event in events:
        line = json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest.update(line.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _reduce(
    events: _Trace, budget: int, continuity: bool, demo: bool
) -> tuple[_Trace, _Record]:
    from . import __version__

    command = trace_command(events[0])
    if continuity:
        if command != "replay":
            raise ValueError("continuity requires a recorded batch trace")
        # A per-batch finding still uses the original one-batch reproducer.
        if check_continuity(events).batch is None:
            command = "continuity"

    def check(records: _Trace) -> _Record:
        if command == "continuity":
            return check_continuity(records).diagnostic()
        return TRACE_CHECKERS[command](records).as_dict()

    first = check(events)
    if first["ok"] or first["kind"] == "incomplete":
        raise ValueError(f"no reproducible failure ({first['kind']})")

    relative: set[str] = set()
    if command == "continuity":
        reduced, trials, limited = _window(events, first), 0, False
    elif command == "replay":
        batch = next(e for e in events if e["step"] == first["step"])
        names = {first["request"], first["other_request"]}
        reduced, trials, limited = [_rows(batch, names)], 0, False
        relative = {"row", "other_row", "slot_index"}
    else:
        reduced, trials, limited = _history(events, check, first, budget)
    result = check(reduced)
    if any(result[k] != v for k, v in first.items() if k not in relative):
        raise ValueError("reduction changed the first diagnostic")
    report: _Record = dict(
        version=__version__,
        recording_sha256=_recording_digest(events),
        command=command,
        demo=demo,
        original=first,
        reduced=result,
        events_before=len(events),
        events_after=len(reduced),
        trials=trials,
        limit_reached=limited,
    )
    if command in ("replay", "continuity"):
        report["rows_before"] = sum(len(e["requests"]) for e in events)
        report["rows_after"] = sum(len(e["requests"]) for e in reduced)
    return reduced, report
