"""Cross-rank agreement and asynchronous buffer ownership for in-place SUM."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ._collective_binding import bind_group
from .proof_suite import (
    TraceProof,
    TraceVerification,
    _Call,
    _decision,
    _replay,
    _write_projects,
)
from .repro import _recording_digest
from .trace import read_events
from .verification import formal_tools

_DTYPES = ("float32", "float16", "bfloat16", "int32", "int64", "float64")
_BASE = 1 << 32
_REJECT = (1 << 64) - 1
_HEADER = {"schema", "rank", "group", "world_size"}
_DONE = {"op", "seq", "buffer", "epoch"}
_ISSUE = _DONE | {"key", "words", "dtype"}
_Event = dict[str, Any]


def _uint(value: object) -> bool:
    return type(value) is int and 0 <= value < _BASE


def _read_group(directory: Path, size: int) -> list[list[_Event]]:
    if type(size) is not int or not 2 <= size <= 128:
        raise ValueError("expected a world size from 2 to 128")
    if not directory.is_dir():
        raise ValueError("expected a directory of rank recordings")
    expected = {f"rank-{i}.jsonl" for i in range(size)}
    if {p.name for p in directory.glob("rank-*.jsonl")} != expected:
        raise ValueError(f"expected exactly rank-0.jsonl through rank-{size - 1}.jsonl")
    traces: list[list[_Event]] = []
    total = events = 0
    for rank in range(size):
        path = directory / f"rank-{rank}.jsonl"
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"expected a regular file for rank {rank}")
        total += path.stat().st_size
        if total > 16 * 1024 * 1024:
            raise ValueError("rank recordings exceed 16 MiB")
        records = []
        keys: set[int] = set()
        for index, row in enumerate(read_events(path)):
            if index == 0:
                if (
                    row.keys() != _HEADER
                    or row["schema"] != "all_reduce_sum/v1"
                    or not all(_uint(row[x]) for x in ("rank", "group", "world_size"))
                    or row["rank"] != rank
                    or row["world_size"] != size
                    or (rank and row["group"] != traces[0][0]["group"])
                ):
                    raise ValueError(f"rank {rank} has an inconsistent group header")
            else:
                events += 1
                if events > 8192:
                    raise ValueError("expected at most 8192 collective events")
                issue = row.get("op") == "enqueue"
                if (
                    row.get("op") not in ("enqueue", "complete")
                    or row.keys() != (_ISSUE if issue else _DONE)
                    or not all(
                        _uint(v) for k, v in row.items() if k not in ("op", "dtype")
                    )
                    or row["seq"] == _BASE - 1
                    or row["epoch"] == _BASE - 1
                    or (issue and row["dtype"] not in _DTYPES)
                ):
                    raise ValueError(
                        f"rank {rank}, line {index + 1}: invalid SUM event"
                    )
                if issue:
                    if row["key"] in keys:
                        raise ValueError(
                            f"rank {rank}, line {index + 1}: duplicate schedule key"
                        )
                    keys.add(row["key"])
            records.append(row)
        traces.append(records)
    return traces


def _compare(a: int, b: int) -> str:
    if a == b:
        return f"Equal {a} {b}"
    return f"{min(a, b)} < {max(a, b)}"


def _derive_group(
    traces: list[list[_Event]],
) -> tuple[TraceProof, list[_Call], list[str]]:
    """One local order per rank. No assumptions about inter-rank wall clocks."""
    digest = _recording_digest([row for trace in traces for row in trace])
    calls: list[_Call] = []
    facts: dict[str, None] = {}
    events = sum(len(trace) - 1 for trace in traces)
    plan = [row for row in traces[0][1:] if row["op"] == "enqueue"]

    def done(
        kind: str, step: int | None, detail: str
    ) -> tuple[TraceProof, list[_Call], list[str]]:
        report = TraceProof(
            "collectives", kind, step, detail, digest, events, len(calls), len(facts)
        )
        return report, calls, list(facts)

    def claim(fact: str) -> None:
        facts[fact] = None

    for rank, trace in enumerate(traces):
        issued = sum(row["op"] == "enqueue" for row in trace[1:])
        matches = issued == len(plan) and issued > 0
        calls.append(_decision("joined", [len(plan), issued], matches))
        claim(_compare(len(plan), issued))
        claim(_compare(0, len(plan)))
        if not matches:
            return done(
                "collective_count",
                None,
                f"rank {rank} enqueued {issued} SUM operations, rank 0 enqueued {len(plan)}. A nonempty sequence is required",
            )
        # state = epoch * 2^32 + (one-based outstanding sequence, or 0).
        # Never overwrite the state of another live buffer.
        states: dict[int, int] = {}
        cursor = 0
        for step, row in enumerate(trace[1:]):
            seq, buffer, epoch = row["seq"], row["buffer"], row["epoch"]
            token = seq + 1
            issue = row["op"] == "enqueue"
            where = f"rank {rank}, event {step}, seq {seq}, buffer {buffer}"
            if issue:
                ref = plan[cursor]
                params = [
                    cursor,
                    seq,
                    row["key"],
                    ref["key"],
                    row["words"],
                    ref["words"],
                    _DTYPES.index(row["dtype"]),
                    _DTYPES.index(ref["dtype"]),
                ]
                names = ("sequence", "schedule key", "element count", "dtype")
                pairs = list(zip(params[::2], params[1::2], strict=True))
                wrong = [
                    name for name, (a, b) in zip(names, pairs, strict=True) if a != b
                ]
                if not row["words"]:
                    wrong.append("empty payload")
                after = 0 if wrong else cursor + 1
                calls.append(_decision("collective", params, after))
                for a, b in pairs:
                    claim(_compare(a, b))
                claim(_compare(0, row["words"]))
                if wrong:
                    return done(
                        "collective_mismatch",
                        step,
                        f"{where}: {', '.join(wrong)} differs from the nonempty SUM schedule at ordinal {cursor}",
                    )
                claim(f"Equal {after} ({cursor} + 1)")
                cursor = after
            state = states.get(buffer, 0)
            idle = epoch * _BASE
            live = idle + token
            required = idle if issue else live
            after = (live if issue else idle + _BASE) if state == required else _REJECT
            calls.append(
                _decision("flight", [state, epoch, 1 if issue else 2, token], after)
            )
            claim(f"Equal {live} ({epoch} * {_BASE} + {token})")
            claim(_compare(state, required))
            if state != required:
                cause = (
                    ("buffer_busy" if state % _BASE else "stale_epoch")
                    if issue
                    else "unmatched_completion"
                )
                return done(
                    cause,
                    step,
                    f"{where}: {row['op']} at epoch {epoch}, stored epoch {state // _BASE}, outstanding token {state % _BASE}",
                )
            if not issue:
                claim(f"Equal {after} (({epoch} + 1) * {_BASE})")
            states[buffer] = after
        for buffer, state in sorted(states.items()):
            epoch, pending = divmod(state, _BASE)
            calls.append(
                _decision("flight", [state, epoch, 3, 1], _REJECT if pending else state)
            )
            claim(_compare(state, epoch * _BASE))
            if pending:
                return done(
                    "pending_collective",
                    len(trace) - 1,
                    f"rank {rank} ended with seq {pending - 1} pending on buffer {buffer}",
                )
    return done(
        "ok",
        None,
        f"{len(traces)} ranks agree on {len(plan)} SUM operations and all recorded buffers drained",
    )


def check_collectives(
    directory: str | Path,
    *,
    world_size: int,
    expect: str = "ok",
    require_formal: bool = False,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
) -> TraceVerification:
    """Compare a complete process group, checking only locally observed completions."""
    path = Path(directory)
    traces = _read_group(path, world_size)
    report, calls, claims = _derive_group(traces)
    bind_group(traces, report, calls, claims)
    with ExitStack() as stack:
        strict = require_formal or antt is not None or rattle is not None
        if strict:
            pair = stack.enter_context(formal_tools(antt, rattle))
            antt, rattle = pair.antt, pair.rattle
        work = Path(stack.enter_context(TemporaryDirectory()))
        _write_projects(work, claims)
        result = _replay(work, report, expect, calls, antt, rattle)
        if _read_group(path, world_size) != traces:
            raise ValueError("rank recording changed during verification")
        if strict and result.ok and not result.full_check:
            raise ValueError("incomplete collective verification")
        return result


def register_collectives(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    cmd = commands.add_parser(
        "collectives", help="Check per-rank asynchronous all-reduce SUM recordings"
    )
    cmd.add_argument("directory", type=Path)
    cmd.add_argument("--world-size", type=int, required=True)
    cmd.add_argument("--expect", default="ok")
    cmd.add_argument("--require-formal", action="store_true")
    cmd.add_argument("--antt", type=Path)
    cmd.add_argument("--rattle", type=Path)
    cmd.add_argument("--json", action="store_true")


def run_collectives(args: argparse.Namespace) -> int:
    result = check_collectives(
        args.directory,
        world_size=args.world_size,
        expect=args.expect,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    print(json.dumps(result.as_dict()) if args.json else result)
    return int(not result.ok)
