"""Reduce an observed failure without editing events or scheduler decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ._diagnose_view import render
from ._diagnosis import explain, timeline
from .counterexample import (
    _MODELS,
    _check,
    _compare,
    _copy_input,
    _export_tree,
    _locate,
)
from .proof_suite import MODELS, TraceVerification
from .repro import _recording_digest
from .trace import read_events

_Row = dict[str, Any]


def _reduce(
    model: str, events: list[_Row], finding: _Row, anchors: set[int], budget: int
) -> _Row:
    """Minimize whole rows under a fixed failure and an explicit set of anchors."""
    last = finding["line"]
    if model in ("prefix", "scatter"):
        # Both schemas require consecutive steps. Never stitch a gap by
        # renumbering retained steps or fabricating intermediate launches.
        anchors = set(range(min(anchors), last + 1))
    free = [line for line in range(1, last) if line not in anchors]
    trials = 0
    kept = list(range(1, last + 1))  # _locate already replayed this prefix.

    def report(guarantee: str) -> _Row:
        return dict(
            lines=kept,
            required_lines=sorted(anchors),
            trials=trials,
            budget=budget,
            guarantee=guarantee,
            removed=len(events) - len(kept),
        )

    def accept(optional: list[int] | tuple[int, ...]) -> bool:
        nonlocal trials, kept
        trials += 1
        lines = sorted(anchors.union(optional))
        rows = [events[n - 1] for n in lines]
        try:
            result = MODELS[model](rows)
            if any(result[k] != finding[k] for k in ("kind", "step", "detail")):
                return False
            # Several callbacks can have indistinguishable messages at the
            # same scheduler step. The first violation must be the last row.
            if len(rows) > 1 and rows[-2]["step"] == rows[-1]["step"]:
                if MODELS[model](rows[:-1])["kind"] not in ("incomplete", "ok"):
                    return False
        except ValueError:
            return False
        kept = lines
        return True

    if len(free) <= 10:
        # Cardinality order gives an exact minimum if we finish. Equal-size
        # witnesses are tried lexicographically in original source order.
        for size in range(len(free)):
            for indices in combinations(free, size):
                if trials >= budget:
                    return report("budget")
                if accept(indices):
                    return report("minimum")
        return report("minimum")

    if accept([]):
        return report("minimum")
    # Remove chunks first. Restart after each successful singleton deletion
    # so every failed singleton test refers to the final retained subsequence.
    width = (len(free) + 1) // 2
    while width:
        start = 0
        while start < len(free):
            if trials >= budget:
                return report("budget")
            candidate = free[:start] + free[start + width :]
            if candidate and accept(candidate):
                free = candidate
                if width == 1:
                    start = 0
            else:
                start += width
        width //= 2
    return report("one_minimal")


def _project(original: Path, output: Path, lines: list[int]) -> None:
    """Select original rows including whitespace, CRLF and missing final LF."""
    wanted = set(lines)
    with original.open("rb") as source, output.open("xb") as target:
        for number, raw in enumerate(source, 1):
            if number in wanted:
                target.write(raw)


def _status(check: TraceVerification) -> _Row:
    # A raw detail can contain a request name or the value of a cache word.
    status = check.as_dict()
    del status["detail"], status["error"]
    return status


def _build(
    source: Path,
    plan: Path | None,
    model: str,
    budget: int,
    formal: bool,
    antt: str | Path | None,
    rattle: str | Path | None,
) -> _Row:
    work = source.parent
    events = list(read_events(source))
    initial = MODELS[model](events)
    kind, step = initial["kind"], initial["step"]
    if kind == "ok":
        raise ValueError(
            "diagnose needs an observed failure. For a clean trace use counterexample"
        )
    if kind == "incomplete" or step is None:
        raise ValueError("cannot diagnose an incomplete recording")
    baseline = _check(
        source, work / "source-proof", model, kind, plan, formal, antt, rattle
    )
    if baseline.report.recording_sha256 != _recording_digest(events):
        raise ValueError("source digest mismatch")
    line = _locate(model, events, kind, step)
    finding = dict(kind=kind, step=step, line=line, detail=baseline.report.detail)
    cause, links = explain(model, events, finding)
    search = _reduce(model, events, finding, {line, *links}, budget)
    lines = search["lines"]
    trace = work / "trace.jsonl"
    _project(source, trace, lines)
    projection = None
    if plan is not None:
        projection = work / "projection.jsonl"
        _project(plan, projection, lines)
    witness = _check(
        trace, work / "proof", model, kind, projection, formal, antt, rattle
    )
    reduced = [events[i - 1] for i in lines]
    if (
        witness.report.recording_sha256 != _recording_digest(reduced)
        or witness.report.detail != finding["detail"]
        or witness.report.step != step
        or _locate(model, reduced, kind, step) != len(lines)
    ):
        raise ValueError("reduction changed the first failure")
    del finding["detail"]
    report = dict(
        schema=1,
        model=model,
        finding=dict(finding, **cause, related_lines=sorted(links)),
        search=search,
        coverage="original_and_projection" if plan else "not_supplied",
        full_check=baseline.full_check and witness.full_check,
        original=_status(baseline),
        witness=_status(witness),
        files={
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (source, trace, plan, projection)
            if path is not None
        },
        timeline=timeline(events, line, links, lines),
    )
    (work / "report.json").write_bytes(
        (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    )
    (work / "index.html").write_bytes(render(report).encode())
    return report


def diagnose(
    recording: str | Path,
    *,
    model: str,
    out: str | Path | None = None,
    check: str | Path | None = None,
    coverage: str | Path | None = None,
    require_coverage: bool = False,
    budget: int = 128,
    require_formal: bool = False,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
) -> _Row:
    """Export or independently reconstruct an observed failure and its reduction."""
    if model not in _MODELS or type(budget) is not int or not 1 <= budget <= 512:
        raise ValueError(
            "expected a supported model and a trial budget between 1 and 512"
        )
    if (out is None) == (check is None):
        raise ValueError("choose exactly one of --out and --check")
    if (antt is None) != (rattle is None):
        raise ValueError("supply both --antt and --rattle")
    if require_coverage and coverage is None:
        raise ValueError("--require-coverage needs --coverage")
    if out is not None and (Path(out).exists() or Path(out).is_symlink()):
        raise ValueError("diagnose requires a new output directory")
    if coverage is not None and Path(recording).samefile(coverage):
        raise ValueError("coverage needs a separate scheduler plan")
    with TemporaryDirectory() as directory:
        work = Path(directory)
        source = work / "source.jsonl"
        plan = work / "coverage.jsonl" if coverage is not None else None
        inputs = [(Path(recording), source)]
        if coverage is not None and plan is not None:
            inputs.append((Path(coverage), plan))
        for original, copy in inputs:
            if check is not None and original.resolve().is_relative_to(
                Path(check).resolve()
            ):
                raise ValueError("recheck needs independent inputs outside the bundle")
            _copy_input(original, copy)
        report = _build(
            source,
            plan,
            model,
            budget,
            require_formal or antt is not None,
            antt,
            rattle,
        )
        for original, copy in inputs:
            if (
                original.stat().st_size != copy.stat().st_size
                or original.read_bytes() != copy.read_bytes()
            ):
                raise ValueError("input changed during diagnosis")
        if check is not None:
            _compare(work, Path(check))
        elif out is not None:
            _export_tree(work, Path(out))
    return report


def register_diagnose(commands: Any) -> None:
    parser = commands.add_parser(
        "diagnose", help="Reduce a recorded failure and explain its evidence offline"
    )
    parser.add_argument("recording", type=Path)
    parser.add_argument("--model", required=True, choices=_MODELS)
    parser.add_argument("--coverage", type=Path, help="Independent full scheduler plan")
    parser.add_argument("--require-coverage", action="store_true")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument(
        "--out", type=Path, help="New directory for the report, recordings and proofs"
    )
    output.add_argument(
        "--check",
        type=Path,
        help="Rebuild and compare every file in an existing bundle",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=128,
        help="Candidate subsequences to evaluate, 1–512 (default 128)",
    )
    parser.add_argument(
        "--require-formal",
        action="store_true",
        help="Check both traces with AnTT and Rattle",
    )
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--json", action="store_true")


def run_diagnose(args: argparse.Namespace) -> int:
    report = diagnose(
        args.recording,
        model=args.model,
        out=args.out,
        check=args.check,
        budget=args.budget,
        coverage=args.coverage,
        require_coverage=args.require_coverage,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        finding, search = report["finding"], report["search"]
        mode = "AnTT + Rattle" if report["full_check"] else "Python replay only"
        print(
            f"{finding['kind']} at line {finding['line']}, step {finding['step']} · {mode}"
        )
        print(finding["summary"])
        print(
            f"Kept {len(search['lines'])} of {len(report['timeline'])} events · {search['guarantee']} with fixed anchors"
        )
        print((args.out or args.check) / "index.html")
    return 0
