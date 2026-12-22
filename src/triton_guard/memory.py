"""Check conflicting ranges and tagged readbacks in explicit happens-before traces."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .proof_suite import TraceProof, _Call, _decision, _replay, _write_projects
from .trace import unique_fields
from .verification import formal_tools

_Row = dict[str, Any]
_BASE = {"seq", "stream", "op"}
_ACCESS = _BASE | {"space", "start", "end", "values"}
_FIELDS = {
    "record": _BASE | {"event"},
    "wait": _BASE | {"event"},
    "write": _ACCESS,
    "read": _ACCESS | {"sources"},
}
_KINDS = ("ok", "race", "uninitialized", "stale_read", "value_mismatch")


def _example() -> bytes:
    """A synthetic counterpart of examples/capture_memory.py, with no GPU imports."""
    rows = [
        dict(
            seq=0,
            stream=1,
            op="write",
            space=7,
            start=0,
            end=4,
            values=[10, 11, 12, 13],
        ),
        dict(
            seq=1,
            stream=2,
            op="write",
            space=7,
            start=4,
            end=8,
            values=[20, 21, 22, 23],
        ),
        dict(seq=2, stream=1, op="record", event=1),
        dict(seq=3, stream=2, op="wait", event=1),
        dict(
            seq=4,
            stream=2,
            op="read",
            space=7,
            start=0,
            end=8,
            sources=[0, 0, 0, 0, 1, 1, 1, 1],
            values=[10, 11, 12, 13, 20, 21, 22, 23],
        ),
        dict(
            seq=5,
            stream=2,
            op="write",
            space=7,
            start=2,
            end=6,
            values=[30, 31, 32, 33],
        ),
        dict(seq=6, stream=2, op="record", event=2),
        dict(seq=7, stream=1, op="wait", event=2),
        dict(
            seq=8,
            stream=1,
            op="read",
            space=7,
            start=0,
            end=8,
            sources=[0, 0, 5, 5, 5, 5, 1, 1],
            values=[10, 11, 30, 31, 32, 33, 22, 23],
        ),
    ]
    return b"".join(
        (json.dumps(row, separators=(",", ":")) + "\n").encode() for row in rows
    )


def _snapshot(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular memory trace file")
    with path.open("rb") as stream:
        data = stream.read(2**21 + 1)
    if len(data) > 2**21:
        raise ValueError("memory trace exceeds 2 MiB")
    return data


def _word(x: Any) -> bool:
    return type(x) is int and 0 <= x < 2**32


def _parse(data: bytes) -> list[_Row]:
    lines = data.decode("utf-8").splitlines()
    if not 1 <= len(lines) <= 128:
        raise ValueError("memory trace requires 1 to 128 events")
    words = 0
    rows = []
    for i, line in enumerate(lines):
        try:
            row = json.loads(line, object_pairs_hook=unique_fields)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"invalid JSON at event {i}") from exc
        op = row.get("op") if isinstance(row, dict) else None
        if not isinstance(op, str) or op not in _FIELDS or set(row) != _FIELDS[op]:
            raise ValueError(f"invalid operation or fields at event {i}")
        for key in _FIELDS[op] - {"op", "values", "sources"}:
            x = row[key]
            if not _word(x) or (x == 0 and key in ("space", "stream", "event")):
                raise ValueError(f"invalid unsigned {key} at event {i}")
        if row["seq"] != i:
            raise ValueError(f"gap, duplicate or reordered sequence at event {i}")
        if op in ("write", "read"):
            size = row["end"] - row["start"]
            words += size
            if size <= 0 or words > 8192:
                raise ValueError(
                    f"expected nonempty ranges and at most 8192 total words at event {i}"
                )
            for field_name in ("values", "sources") if op == "read" else ("values",):
                vector = row[field_name]
                if (
                    not isinstance(vector, list)
                    or len(vector) != size
                    or not all(map(_word, vector))
                ):
                    raise ValueError(f"expected {size} u32 {field_name} at event {i}")
        rows.append(row)
    if not words:
        raise ValueError("memory trace needs at least one data access")
    return rows


@dataclass
class _Evidence:
    calls: list[_Call] = field(default_factory=list)
    claims: list[str] = field(default_factory=list)
    clocks: list[dict[int, int]] = field(default_factory=list)
    ancestors: list[int] = field(default_factory=list)
    spans: list[_Row] = field(default_factory=list)
    pairs: int = 0
    ordered_pairs: int = 0

    def equal(self, expected: int, seen: int) -> bool:
        same = expected == seen
        self.calls.append(_decision("capture_field", [expected, seen, expected], same))
        self.claims.append(
            f"Equal {expected} {seen}"
            if same
            else f"{min(expected, seen)} < {max(expected, seen)}"
        )
        return same

    def graph(self, events: list[_Row]) -> None:
        """Independent descriptions of order: predecessor sets and vector clocks."""
        previous: dict[int, int] = {}
        records: dict[int, int] = {}
        for i, e in enumerate(events):
            stream, op = e["stream"], e["op"]
            parent = previous.get(stream)
            clock = {} if parent is None else self.clocks[parent].copy()
            mask = 0 if parent is None else self.ancestors[parent] | (1 << parent)
            if op == "record":
                if e["event"] in records:
                    raise ValueError(
                        f"duplicate record at event {i}. Use a fresh event ID"
                    )
                records[e["event"]] = i
            elif op == "wait":
                if e["event"] not in records:
                    raise ValueError(f"wait requires an earlier record at event {i}")
                record = records[e["event"]]
                self.equal(events[record]["event"], e["event"])
                self.claims.append(f"{record} < {i}")
                mask |= self.ancestors[record] | (1 << record)
                for key, tick in self.clocks[record].items():
                    clock[key] = max(clock.get(key, 0), tick)
            tick = clock.get(stream, 0)
            clock[stream] = tick + 1
            previous[stream] = i
            self.clocks.append(clock)
            self.ancestors.append(mask)
            self.claims.append(f"Equal {tick + 1} ({tick} + 1)")
            if op in ("write", "read"):
                self.calls.append(_decision("ordered", [e["start"], e["end"]], True))
                self.claims.append(f"{e['start']} < {e['end']}")

    def before(self, left: _Row, right: _Row) -> bool:
        i, j, s = left["seq"], right["seq"], left["stream"]
        reaches = bool(self.ancestors[j] & (1 << i))
        tick, observed = self.clocks[i][s], self.clocks[j].get(s, 0)
        if reaches != (tick <= observed):
            raise ValueError("vector clock disagrees with event reachability")
        self.calls.append(_decision("ordered", [tick - 1, observed], reaches))
        self.claims.append(
            f"{tick - 1} < {observed}" if reaches else f"{observed} < {tick}"
        )
        return reaches

    def conflicts(self, accesses: list[_Row]) -> _Row | None:
        first = None
        for a, b in combinations(accesses, 2):
            if a["space"] != b["space"]:
                continue
            ab, ba = self.before(a, b), self.before(b, a)
            self.pairs += 1
            self.ordered_pairs += int(ab or ba)
            start, end = max(a["start"], b["start"]), min(a["end"], b["end"])
            wa, wb = a["op"] == "write", b["op"] == "write"
            race = start < end and (wa or wb) and not (ab or ba)
            args = [
                a["start"],
                a["end"],
                b["start"],
                b["end"],
                int(wa),
                int(wb),
                int(ab),
                int(ba),
            ]
            self.calls.append(_decision("memory_race", args, race))
            for x, y in ((a["start"], b["end"]), (b["start"], a["end"])):
                self.claims.append(f"{x} < {y}" if x < y else f"{y} < {x} + 1")
            if race and (first is None or b["seq"] < first["seq"]):
                first = dict(
                    kind="race",
                    seq=b["seq"],
                    other=a["seq"],
                    space=a["space"],
                    start=start,
                    end=end,
                    streams=[a["stream"], b["stream"]],
                )
        return first

    def reads(self, accesses: list[_Row]) -> _Row | None:
        # With every conflicting pair ordered, each word has a unique
        # greatest preceding writer if one exists. Reconstruct it from
        # ranges and graph reachability, never from the supplied tags.
        first = None
        latest: dict[tuple[int, int], tuple[int, int]] = {}
        writes: list[_Row] = []
        for e in accesses:
            seq, space = e["seq"], e["space"]
            if e["op"] == "write":
                writes.append(e)
                for k, value in enumerate(e["values"], e["start"]):
                    latest[space, k] = seq, value
                continue
            for offset, seen in enumerate(e["values"]):
                address = e["start"] + offset
                producer = next(
                    (
                        w
                        for w in reversed(writes)
                        if w["space"] == space
                        and w["start"] <= address < w["end"]
                        and self.ancestors[seq] & (1 << w["seq"])
                    ),
                    None,
                )
                expected = latest.get((space, address))
                if (producer is None) != (expected is None):
                    raise ValueError("visibility disagrees with source map")
                # Zero means no producer. Sequence zero is a real event.
                graph_id = 0 if producer is None else producer["seq"] + 1
                map_id = 0 if expected is None else expected[0] + 1
                self.calls.append(
                    _decision("joined", [graph_id, map_id], graph_id != 0)
                )
                self.claims.append(f"Equal {graph_id} {map_id}")
                tag = e["sources"][offset]
                if producer is None or expected is None:
                    if first is None:
                        # Account for every earlier range that could have
                        # supplied this word, even if a neighbor was written.
                        for write in writes:
                            if write["space"] == space:
                                self.claims.append(
                                    f"{address} < {write['start']}"
                                    if address < write["start"]
                                    else f"{write['end']} < {address} + 1"
                                )
                        first = dict(
                            kind="uninitialized", seq=seq, space=space, address=address
                        )
                    continue
                origin, value = expected
                if (
                    origin != producer["seq"]
                    or value != producer["values"][address - producer["start"]]
                ):
                    raise ValueError("wrong latest write in source map")
                self.claims.extend(
                    [
                        f"{origin} < {seq}",
                        f"{producer['start']} < {address} + 1",
                        f"{address} < {producer['end']}",
                    ]
                )
                same_source = self.equal(origin, tag)
                same_value = self.equal(value, seen)
                if not (same_source and same_value):
                    first = first or dict(
                        kind="value_mismatch" if same_source else "stale_read",
                        seq=seq,
                        space=space,
                        address=address,
                        producer=origin,
                        observed_source=tag,
                    )
                if (
                    self.spans
                    and self.spans[-1]["read"] == seq
                    and self.spans[-1]["producer"] == origin
                    and self.spans[-1]["end"] == address
                ):
                    self.spans[-1]["end"] = address + 1
                else:
                    self.spans.append(
                        dict(
                            read=seq,
                            space=space,
                            start=address,
                            end=address + 1,
                            producer=origin,
                        )
                    )
        return first


def check_memory(
    recording: str | Path | None = None,
    *,
    expect: str = "ok",
    sha256: str | None = None,
    require_formal: bool = False,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
) -> _Row:
    """Check one immutable file, or the built-in example when recording is omitted."""
    if expect not in _KINDS:
        raise ValueError("unknown memory diagnosis")
    path = Path(recording) if recording is not None else None
    data = _example() if path is None else _snapshot(path)
    digest = hashlib.sha256(data).hexdigest()
    if sha256 is not None and digest != sha256:
        raise ValueError("memory trace digest mismatch")
    events = _parse(data)
    evidence = _Evidence()
    evidence.graph(events)
    accesses = [row for row in events if row["op"] in ("read", "write")]
    finding = evidence.conflicts(accesses) or evidence.reads(accesses)
    kind = "ok" if finding is None else finding["kind"]
    claims = list(dict.fromkeys(evidence.claims))
    report = TraceProof(
        "memory",
        kind,
        None if finding is None else finding["seq"],
        "Ordered writes and tagged readbacks agree"
        if finding is None
        else kind.replace("_", " "),
        digest,
        len(events),
        len(evidence.calls),
        len(claims),
    )
    strict = require_formal or antt is not None or rattle is not None
    with (
        TemporaryDirectory() as tmp,
        formal_tools(antt, rattle) if strict else nullcontext(None) as tools,
    ):
        work = Path(tmp)
        _write_projects(work, claims)
        verdict = _replay(
            work,
            report,
            expect,
            evidence.calls,
            None if tools is None else tools.antt,
            None if tools is None else tools.rattle,
        )
    if strict and not verdict.full_check:
        raise ValueError(f"memory verification failed: {verdict.error}")
    if path is not None and data != _snapshot(path):
        raise ValueError("memory trace changed during replay")
    return dict(
        **verdict.as_dict(),
        finding=finding,
        streams=len({e["stream"] for e in events}),
        sync_edges=sum(e["op"] == "wait" for e in events),
        pairs=evidence.pairs,
        ordered_pairs=evidence.ordered_pairs,
        sources=evidence.spans,
        reads_checked=kind != "race",
    )


def register_memory(commands: Any) -> None:
    parser = commands.add_parser(
        "memory",
        help="Check ordered accesses and tagged readbacks across streams or threads",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("recording", nargs="?", type=Path, help="Original access JSONL")
    inputs.add_argument(
        "--example", action="store_true", help="Replay the built-in two-stream example"
    )
    parser.add_argument("--sha256", help="Pin the SHA-256 of the original file")
    parser.add_argument("--expect", choices=_KINDS, default="ok")
    parser.add_argument(
        "--require-formal", action="store_true", help="Run AnTT and Rattle"
    )
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--json", action="store_true")


def run_memory(args: argparse.Namespace) -> int:
    result = check_memory(
        args.recording,
        expect=args.expect,
        sha256=args.sha256,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        mode = "AnTT + Rattle" if result["full_check"] else "Python replay only"
        status = "PASS" if result["ok"] else "FAIL"
        print(
            f"{status}  {result['kind']}  {result['events']} events, {result['pairs']} same-space pairs  {mode}"
        )
        if result["finding"]:
            print(json.dumps(result["finding"], sort_keys=True))
    return int(not result["ok"])
