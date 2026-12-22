"""Replay a finite FIFO service window with a bounded nonempty idle streak."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .proof_suite import TraceProof, _Call, _decision, _replay, _write_projects
from .trace import unique_fields
from .verification import formal_tools

_Row = dict[str, Any]
_LIMIT = 4096


def _example() -> bytes:
    ticks = [
        ([], 0),
        ([21, 8], 0),
        ([34], 0),
        ([], 21),
        ([55], 8),
        ([], 0),
        ([], 34),
        ([], 55),
        ([], 0),
        ([99], 99),
    ]
    events = [dict(arrivals=ids, selected=selected) for ids, selected in ticks]
    return (
        json.dumps(dict(period=3, events=events), separators=(",", ":")) + "\n"
    ).encode()


def _snapshot(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular progress JSON file")
    with path.open("rb") as stream:
        data = stream.read(2**20 + 1)
    if len(data) > 2**20:
        raise ValueError("progress recording exceeds 1 MiB")
    return data


def _uint(value: Any, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value < 2**32


def _parse(data: bytes) -> tuple[int, list[_Row]]:
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
    except RecursionError as exc:
        raise ValueError("invalid nesting in progress recording") from exc
    if (
        not isinstance(raw, dict)
        or set(raw) != {"period", "events"}
        or not _uint(raw["period"], 1)
    ):
        raise ValueError("expected period (positive u32) and events")
    events = raw["events"]
    if not isinstance(events, list) or not 1 <= len(events) <= _LIMIT:
        raise ValueError(f"expected 1 to {_LIMIT} progress ticks")
    for t, event in enumerate(events):
        if (
            not isinstance(event, dict)
            or set(event) != {"arrivals", "selected"}
            or not _uint(event["selected"])
            or not isinstance(event["arrivals"], list)
            or not all(_uint(x, 1) for x in event["arrivals"])
        ):
            raise ValueError(
                f"tick {t} requires positive u32 arrivals and a u32 selection"
            )
    return raw["period"], events


@dataclass(frozen=True)
class _Arrival:
    request: int
    tick: int
    ahead: int
    age: int
    deadline: int


def _reconstruct(
    period: int, events: list[_Row]
) -> tuple[_Row, list[_Call], list[str]]:
    queue: deque[_Arrival] = deque()
    seen: set[int] = set()
    calls: list[_Call] = []
    claims: list[str] = []
    services = []
    age = peak = idle = max_age = 0
    for tick, event in enumerate(events):
        for request in event["arrivals"]:
            if request in seen:
                raise ValueError(f"tick {tick} repeats service ID {request}")
            if len(seen) >= _LIMIT:
                raise ValueError(f"at most {_LIMIT} services per window")
            seen.add(request)
            ahead = len(queue)
            budget = (ahead + 1) * period - age
            deadline = tick + budget
            calls.append(_decision("queue_budget", [ahead, period, age], budget))
            claims.extend(
                [
                    f"Equal ({budget} + {age}) (({ahead} + 1) * {period})",
                    f"Equal {deadline} ({tick} + {budget})",
                    f"{tick} < {deadline}",
                ]
            )
            queue.append(_Arrival(request, tick, ahead, age, deadline))

        selected = event["selected"]
        if not queue:
            if selected:
                raise ValueError(f"tick {tick} selects from an empty queue")
            age = 0
            continue

        size = len(queue)
        peak = max(peak, size)
        oldest = queue[0].request
        if selected and selected != oldest:
            raise ValueError(
                f"tick {tick} breaks FIFO order. Expected {oldest}, got {selected}"
            )
        if not selected and age + 1 >= period:
            raise ValueError(f"tick {tick} reaches the nonempty idle limit of {period}")
        calls.append(_decision("queue_head", [oldest, selected, period, age], True))
        # The tail has size-1 predecessors. Its remaining budget decreases
        # by the same amount as every surviving entry's, independent of rank.
        before = size * period - age
        claims.append(f"Equal ({before} + {age}) ({size} * {period})")
        if selected:
            item = queue.popleft()
            if tick >= item.deadline:
                raise ValueError(f"tick {tick} misses the deadline for {selected}")
            elapsed = tick + 1 - item.tick
            calls.append(_decision("ordered", [tick, item.deadline], True))
            claims.extend(
                [
                    f"Equal {selected} {item.request}",
                    f"{tick} < {item.deadline}",
                    f"Equal ({item.tick} + {elapsed}) ({tick} + 1)",
                    f"{elapsed + item.age} < ({item.ahead} + 1) * {period} + 1",
                ]
            )
            services.append(
                dict(
                    id=selected,
                    arrival=item.tick,
                    selected=tick,
                    ahead=item.ahead,
                    age=item.age,
                    deadline=item.deadline,
                    elapsed=elapsed,
                )
            )
            age = 0
        else:
            idle += 1
            age += 1
            max_age = max(age, max_age)
            claims.append(f"{age} < {period}")
        if queue:
            after = len(queue) * period - age
            if after >= before:
                raise ValueError("remaining service budget did not decrease")
            calls.append(_decision("ordered", [after, before], True))
            claims.extend(
                [
                    f"Equal ({after} + {age}) ({len(queue)} * {period})",
                    f"{after} < {before}",
                ]
            )
    if queue:
        raise ValueError(f"progress window ended with {len(queue)} unserved requests")
    if not services:
        raise ValueError("progress window has no service requests")
    return (
        dict(
            period=period,
            served=len(services),
            peak_queue=peak,
            nonempty_idle_ticks=idle,
            max_idle_streak=max_age,
            max_elapsed=max(s["elapsed"] for s in services),
            services=services,
        ),
        calls,
        list(dict.fromkeys(claims)),
    )


def check_progress(
    recording: str | Path | None = None,
    *,
    expected_sha256: str | None = None,
    require_formal: bool = False,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
) -> _Row:
    """Verify one sealed window. Omit recording to replay the packaged example."""
    path = Path(recording) if recording is not None else None
    data = _snapshot(path) if path is not None else _example()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and expected_sha256 != digest:
        raise ValueError("progress recording digest mismatch")
    period, events = _parse(data)
    summary, calls, claims = _reconstruct(period, events)
    report = TraceProof(
        "progress",
        "ok",
        None,
        "FIFO service met every recorded deadline",
        digest,
        len(events),
        len(calls),
        len(claims),
    )
    strict = require_formal or antt is not None or rattle is not None
    with (
        TemporaryDirectory() as tmp,
        formal_tools(antt, rattle) if strict else nullcontext(None) as tools,
    ):
        work = Path(tmp)
        _write_projects(work, claims)
        verified = _replay(
            work,
            report,
            "ok",
            calls,
            None if tools is None else tools.antt,
            None if tools is None else tools.rattle,
        )
    if not verified.ok or (strict and not verified.full_check):
        raise ValueError(f"progress verification failed: {verified.error}")
    if path is not None and _snapshot(path) != data:
        raise ValueError("progress recording changed during replay")
    return dict(**verified.as_dict(), **summary)


def register_progress(commands: Any) -> None:
    parser = commands.add_parser(
        "progress", help="Check per-request FIFO service deadlines"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "recording", nargs="?", type=Path, help="Original JSON service window"
    )
    inputs.add_argument(
        "--example", action="store_true", help="Replay the built-in service window"
    )
    parser.add_argument(
        "--expected-sha256", help="Pin the SHA-256 of the original bytes"
    )
    parser.add_argument(
        "--require-formal", action="store_true", help="Run both AnTT and Rattle"
    )
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--json", action="store_true")


def run_progress(args: argparse.Namespace) -> int:
    result = check_progress(
        args.recording,
        expected_sha256=args.expected_sha256,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        mode = "AnTT + Rattle" if result["full_check"] else "Python replay only"
        print(
            f"PASS  {result['served']} services in {result['events']} ticks, "
            f"maximum arrival-to-service time {result['max_elapsed']} ticks  {mode}"
        )
    return 0
