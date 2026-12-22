"""Build a reviewable certificate and check it against an independent trace."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import (
    ownership_model,
    prefix_model,
    scatter_model,
    speculation_model,
    ticket_model,
)
from ._binding import bind_calls, check_plan, write_slots
from ._claim_binding import bind_claims
from ._coverage_binding import bind_coverage
from ._decisions import DECISIONS, WIDE_ARGS, WIDE_RESULTS
from .certificates import _HEADER
from .proof import _check_antt, _invoke, _json, _read
from .repro import _recording_digest
from .trace import read_events, unique_fields

MODELS = {
    "prefix": prefix_model.analyze,
    "ownership": ownership_model.analyze,
    "speculation": speculation_model.analyze,
    "tickets": ticket_model.analyze,
    "scatter": scatter_model.analyze,
}

_Call = tuple[str, tuple[int, ...], bool | int]
# A known true and false control for every Boolean contract. A successful
# trace alone cannot distinguish the correct driver from a constant answer.
_CONTROLS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "attention_visible": ((4, 3, 2, 1), (4, 3, 1, 1)),
    "memory_race": ((0, 4, 2, 6, 1, 0, 0, 0), (0, 4, 2, 6, 1, 0, 1, 0)),
    "quorum": ((3, 2), (4, 2)),
    "replica_ack": ((1, 1, 0, 1, 1, 1), (3, 2, 0, 1, 1, 1)),
    "recover_tip": ((1, 1, 2, 2, 2), (1, 1, 2, 2, 1)),
    "queue_head": ((1, 1, 2, 1), (1, 0, 2, 1)),
    "kv_consume": ((6, 2, 2, 0), (6, 2, 1, 0)),
    "kv_origin": ((5, 3, 2, 2), (5, 3, 2, 1)),
    "kv_completion": ((9, 77, 77, 1, 1, 2, 2, 3, 3), (9, 77, 77, 1, 1, 2, 2, 3, 4)),
    "sched_commit": ((1, 1, 5, 0, 2), (1, 1, 5, 1, 2)),
    "kv_commit": ((1, 9, 1, 1, 0, 1, 1, 1, 0), (1, 9, 1, 1, 0, 0, 1, 1, 2)),
    "sched_fence": ((1, 3, 0), (3, 3, 0)),
    "capture_field": ((2, 2, 2), (2, 2, 1)),
    "joined": ((3, 3), (2, 1)),
    "lease_guard": ((1, 7, 8, 0, 0, 0), (1, 7, 8, 0, 1, 0)),
    "layout_inside": ((3, 2, 5, 12), (3, 2, 5, 11)),
    "layout_boundary": ((4, 32, 536870912), (4, 32, 536870911)),
    "transition": ((0, 1, 2, 2, 3, 0, 0), (0, 1, 2, 2, 3, 0, 1)),
    "conflict": (
        (4, 0, 1, 2, 2, 2, 2, 0, 1, 0, 1, 2),
        (4, 0, 1, 2, 2, 2, 2, 0, 1, 0, 0, 2),
    ),
    "page": ((3, 3, 4, 1), (3, 2, 4, 1)),
    "generation": ((8, 8), (7, 8)),
    "overlap": ((8, 2, 5, 3), (8, 3, 4, 3)),
    "copy": ((1, 8, 2, 8, 8, 10), (1, 8, 2, 8, 7, 10)),
    "reference": ((1, 1, 1, 0, 1), (1, 1, 1, 1, 1)),
    "writable": ((2, 2, 1, 1, 0), (2, 2, 1, 1, 1)),
    "cow": ((1, 2, 3, 3, 3), (1, 2, 3, 3, 0)),
    "reusable": ((0, 1, 2), (1, 1, 2)),
    "edge": ((4, 2, 1, 1), (4, 2, 1, 0)),
    "resolution": ((2, 1), (2, 0)),
    "round": ((5, 5, 7, 7, 1, 1), (5, 5, 8, 7, 1, 1)),
    "newer": ((7, 8), (8, 7)),
    "earlier": ((9, 1, 9, 0), (9, 1, 9, 1)),
    "live_slot": ((1, 8, 4, 11), (1, 8, 4, 12)),
    "draft_parent": ((4, 2, 1), (4, 2, 3)),
    "finish_round": ((2, 3, 2, 1), (2, 3, 2, 0)),
    "path_seen": ((0, 2, 2), (0, 3, 2)),
    "mapped": ((6, 6, 7, 1, 4, 2, 1, 8, 2, 6), (6, 6, 7, 1, 4, 2, 1, 8, 3, 6)),
    "ordered": ((0, 1), (0, 0)),
    "event_order": ((4, 4, 0), (4, 4, 1)),
    "snapshot_extent": ((2, 2, 2, 2, 2), (2, 1, 1, 1, 1)),
    "owner_post": ((2, 2, 1, 1, 1, 0, 1), (2, 2, 1, 1, 1, 0, 0)),
    "detach_commit": (
        (5, 2, 7, 7, 2, 1, 0, 1, 1, 0, 2, 2),
        (5, 2, 7, 7, 2, 1, 0, 1, 1, 0, 2, 1),
    ),
}
_NUMERIC: dict[str, tuple[tuple[tuple[int, ...], int], tuple[tuple[int, ...], int]]] = {
    "sched_phase": (((2, 2), 1), ((2, 3), 4)),
    "capture_position": (((0, 0, 0, 0, 1), 1), ((0, 0, 0, 1, 2), 0)),
    "kv_epoch": (((7, 8, 1), 8), ((7, 6, 0), 0)),
    "quant_bound": (((3, 4, 1, 2), 12), ((6, 8, 0, 0), 0)),
    "queue_budget": (((3, 5, 1), 19), ((0, 1, 0), 1)),
    "kv_visible": (((9, 7, 0, 0), 7), ((8, 7, 7, 0), 0)),
    "kv_refs": (((5, 1, 1, 0), 2), ((7, 2, 1, 0), 2**32)),
    "kv_pending": (((8, 0), 1), ((10, 1), 2)),
    "scatter_route": (((1, 2, 4, 8, 3, 19), 0), ((1, 2, 4, 8, 3, 20), 4)),
    "scatter_claim": (((0, 0, 7), 2**32 + 7), ((2**32 + 7, 1, 7), 2**64 - 1)),
    "scatter_word": (
        ((2**32 + 7, 3, 3, 0, 7, 9), 7),
        ((2**32 + 7, 3, 4, 0, 7, 9), 2**32),
    ),
    "scatter_effect": (
        ((2**32 + 7, 3, 3, 0, 7, 9, 7), 0),
        ((0, 3, 3, 0, 0, 9, 7), 2),
    ),
    "prefix_entry": (((1, 2), 2**32 + 2), ((0, 0), 0)),
    "prefix_chain": (
        ((2**32 + 2, 1, 1, 1, 3, 2, 2, 2, 4, 0, 0), 3 * 2**32 + 4),
        ((2**32 + 2, 1, 1, 1, 3, 2, 1, 2, 4, 0, 0), 2**32 + 2),
    ),
    "round_chain": (
        ((2**32 + 3, 4, 4, 2, 3, 1, 1, 2, 2, 2, 3), 2**33 - 2),
        ((2**32 + 2, 4, 4, 2, 3, 1, 1, 2, 2, 2, 3), 2**64 - 1),
    ),
    "collective": (
        ((0, 0, 1, 1, 3, 3, 2, 2), 1),
        ((0, 0, 1, 2, 3, 3, 2, 2), 0),
    ),
    "flight": (((1, 0, 2, 1), 2**32), ((1, 0, 1, 2), 2**64 - 1)),
    "page_chain": (
        ((7 * 2**32 + 1, 5, 5, 2, 4, 7, 7, 1, 1, 0, 4), 7 * 2**32),
        ((7 * 2**32 + 1, 5, 5, 2, 4, 7, 8, 0, 1, 0, 1), 2**64 - 1),
    ),
    "ticket_span": (
        ((2 * 2**32 + 4, 1, 2, 4, 4, 3, 2, 0, 0, 5, 5, 7, 7), 1),
        ((2 * 2**32 + 3, 1, 2, 4, 4, 3, 2, 0, 0, 5, 5, 7, 7), 2**64 - 1),
    ),
    "layout_first": (((1, 1, 2, 32), 0), ((3, 2**30, 2**30, 32), 2)),
    "layout_kind": (((2, 1, 2, 32, 2), 2), ((2, 1, 2**31, 32, 2), 3)),
    "layout_last_safe": (((1, 64), 2**63 - 1), ((2**31, 32), 0)),
    "slot": (((0, 4, 0), 0), ((2, 4, 1), 9)),
    "owner_stamp": (((1, 0, 7, 8), 8), ((1, 1, 7, 8), 2**32)),
    "owner_refs": (((1, 9, 9, 1, 0, 0), 2), ((1, 9, 9, 1, 1, 0), 2**32)),
    "owner_frozen": (((0, 1), 0), ((2, 1), 1)),
    "owner_member": (((2, 7, 7, 1), 0), ((2, 7, 8, 1), 1)),
    "extend": (((4, 2, 1, 1), 3), ((4, 2, 1, 2), 0)),
    "advance": (((0, 0, 3), 1), ((1, 1, 0), 3)),
    "select": (((1, 8, 3), 10), ((0, 1, 1), 0)),
    "commit": (
        ((1, 3, 1, 8, 4, 0, 0, 8, 8, 8, 10), 2),
        ((1, 3, 1, 8, 4, 0, 0, 8, 8, 7, 10), 3),
    ),
    "extent": (((8, 4, 4), 4), ((9, 8, 4), 1)),
    "remaps": (((0, 0, 0, 0), 1), ((0, 0, 0, 1), 0)),
    "hits": (((2, 1, 5, 4), 5), ((2, 3, 5, 3), 2)),
    "consume": (((0, 2, 0, 5, 5, 2, 2), 1), ((0, 2, 0, 5, 5, 2, 1), 0)),
    "owner_issue": (((4, 1, 7, 8, 1, 0, 0), 3), ((1, 1, 8, 8, 1, 1, 0), 5)),
    "cow_issue": (((42, 42, 0), 2), ((42, 0, 0), 1)),
    "open_round": (
        ((0, 0, 0, 8, 1, 8, 8, 4), 8),
        ((1, 1, 7, 13, 2, 8, 8, 8), 2**64 - 1),
    ),
    "location": (((1, 8, 4, 8), 1), ((1, 8, 4, 12), 2**32)),
    "protect": (((0, 7, 1, 4), 3), ((2, 4, 1, 4), 2)),
    "diagnosis": (((6, 6, 0, 0), 0), ((6, 6, 1, 1), 2)),
    "planned_row": (((2, 4, 4, 6, 9, 6, 9), 5), ((2, 4, 4, 6, 9, 7, 10), 2**32)),
    "ticket_step": (((1, 2, 0, 0, 5, 5, 7, 7), 2), ((2, 2, 0, 0, 5, 5, 7, 7), 9)),
    "ticket_count": (((1, 0), 1), ((2, 0), 2**32)),
    "ticket_fence": (((0, 0), 0), ((0, 1), 2)),
    "ticket_link": (((1, 2, 11, 11, 9, 3), 3), ((1, 2, 12, 11, 9, 3), 2**32)),
    "round_issue": (
        ((8, 1, 8, 2, 2, 7, 7, 0, 0, 0), 0),
        ((8, 2, 8, 2, 2, 7, 7, 0, 0, 0), 1),
    ),
    "edge_issue": (((4, 2, 1, 1), 0), ((4, 2, 1, 2), 2)),
    "copy_issue": (((3, 3, 0, 7, 1, 7), 0), ((3, 2**32, 0, 7, 1, 6), 2)),
}
_MAX_DISTINCT = 8192
_BATCH = 128


@dataclass(frozen=True, slots=True)
class TraceProof:
    """The observed verdict is separate from the checks on that verdict."""

    model: str
    kind: str
    step: int | None
    detail: str
    recording_sha256: str
    events: int
    decisions: int
    claims: int
    coverage_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class TraceVerification:
    report: TraceProof
    expected: str
    binding: str
    antt: str = "not_run"
    rattle: str = "not_run"
    error: str = ""

    @property
    def full_check(self) -> bool:
        return self.binding == "matched" and self.antt == self.rattle == "passed"

    @property
    def ok(self) -> bool:
        return (
            self.binding == "matched"
            and self.expected == self.report.kind
            and "failed" not in (self.antt, self.rattle)
        )

    def as_dict(self) -> dict[str, Any]:
        return dict(
            **asdict(self.report),
            expected=self.expected,
            binding=self.binding,
            antt=self.antt,
            rattle=self.rattle,
            error=self.error,
            full_check=self.full_check,
            ok=self.ok,
        )

    def __str__(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        coverage = "matched" if self.report.coverage_sha256 else "not_supplied"
        return (
            f"{status}  {self.report.model}  {self.report.kind}  expected {self.expected}  "
            f"evidence {self.binding}  coverage {coverage}  "
            f"AnTT {self.antt}  Rattle {self.rattle}\n"
            f"{self.error or self.report.detail}"
        )


def _decision(name: str, args: list[int], answer: int | bool) -> _Call:
    if name in _NUMERIC:
        arity = len(_NUMERIC[name][0][0])
        bits = 64 if name in WIDE_RESULTS else 32
        if type(answer) is not int or not 0 <= answer < 1 << bits:
            raise ValueError(f"invalid {name} result, expected u{bits}")
    else:
        if name not in _CONTROLS or type(answer) is not bool:
            raise ValueError("unknown Rattle decision")
        arity = len(_CONTROLS[name][0])
    if len(args) != arity:
        raise ValueError(f"wrong number of arguments for {name}")
    for i, arg in enumerate(args):
        bits = 64 if i in WIDE_ARGS.get(name, ()) else 32
        if type(arg) is not int or not 0 <= arg < 1 << bits:
            raise ValueError(f"{name} argument {i} does not fit u{bits}")
    try:
        reference = DECISIONS[name](*args)
    except ArithmeticError as exc:
        raise ValueError(f"invalid arithmetic in {name}") from exc
    if type(reference) is not type(answer) or reference != answer:
        raise ValueError(
            f"Python decision disagrees with Rattle translation for {name}"
        )
    return name, tuple(args), answer


def _source(claims: list[str]) -> bytes:
    lines = []
    for i, claim in enumerate(claims):
        if not re.fullmatch(r"(?:Equal )?[0-9 +*<()]+", claim):
            raise ValueError("expected numeric AnTT claim")
        lines.extend([f"pub fact{i} : {claim}", f"fact{i} = omega", ""])
    text = "\n".join(lines)
    header = _HEADER
    for op in "+*<":
        if op not in text:
            header = header.replace(f", ◌{op}◌", "")
    return (header + "\n" + text).encode()


def _derive_trace(
    recording: Path, model: str, work: Path, coverage: str | Path | None = None
) -> tuple[TraceProof, list[_Call], list[str]]:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    if not recording.is_file() or recording.stat().st_size > 16 * 1024**2:
        raise ValueError("expected a regular JSONL recording of at most 16 MiB")
    events = list(read_events(recording))
    digest = _recording_digest(events)
    result = MODELS[model](events)
    if result["kind"] == "incomplete":
        raise ValueError(f"incomplete {model} recording: {result['detail']}")
    if not result["calls"] or not result["goals"]:
        raise ValueError("no checkable obligations for this recording")
    if max(len(result["calls"]), len(result["goals"])) > 65536:
        raise ValueError("too many obligations, use a smaller complete history")
    if _recording_digest(events) != digest:
        raise ValueError("extraction changed the recording")
    calls = [_decision(*c) for c in result["calls"]]
    outcome = bind_calls(model, events, calls)
    if outcome != (result["kind"], result["step"]):
        raise ValueError("Rattle decisions disagree with the reported outcome")
    history_end = len(calls)
    for i in range(1, len(events)):
        if len(calls) >= 65536:
            raise ValueError("too many events for one proof")
        previous, current = events[i - 1]["step"], events[i]["step"]
        consecutive = model in ("prefix", "scatter")
        if previous > current or (consecutive and previous + 1 != current):
            raise ValueError("inconsistent recorded step order")
        calls.append(
            _decision("event_order", [previous, current, int(consecutive)], True)
        )
    if model == "prefix":
        for slot_args, physical in write_slots(events):
            if len(calls) >= 65536:
                raise ValueError("too many prefix writes for one proof")
            calls.append(_decision("slot", slot_args, physical))
    plan_sha = None
    if coverage is not None:
        if Path(coverage).is_file() and Path(coverage).samefile(recording):
            raise ValueError("coverage needs a separate scheduler plan")
        plan_sha, schedule = check_plan(Path(coverage), model, events)
        calls.extend(_decision(*command) for command in schedule)
    bind_coverage(model, events, calls[history_end:], coverage, plan_sha)
    if _recording_digest(events) != digest:
        raise ValueError("coverage extraction changed the recording")
    # Preserve every occurrence, including repeated equal values. AnTT can
    # share a fact across uses. Record the ordered references to that fact.
    indexes: dict[str, int] = {}
    goals = bind_claims(calls, result["goals"])
    order = [indexes.setdefault(goal, len(indexes)) for goal in goals]
    claims = list(indexes)
    if len(calls) > 65536 or max(len(set(calls)), len(claims)) > _MAX_DISTINCT:
        raise ValueError(
            "too many distinct obligations, use a smaller complete history"
        )
    report = TraceProof(
        model,
        result["kind"],
        result["step"],
        result["detail"],
        digest,
        len(events),
        len(calls),
        len(claims),
        plan_sha,
    )
    files = ["manifest.json"]
    files.extend(_write_projects(work, claims))
    (work / "manifest.json").write_bytes(
        _json(dict(schema=3, report=asdict(report), calls=calls, claim_order=order))
    )
    return report, calls, files


def prove_trace(
    recording: str | Path,
    out: str | Path,
    *,
    model: str,
    coverage: str | Path | None = None,
) -> TraceProof:
    """Export claims for a complete trace without invoking any checker."""
    target = Path(out)
    if target.exists() or target.is_symlink():
        raise ValueError("proof output must be a new directory")
    with TemporaryDirectory(dir=target.parent) as folder:
        work = Path(folder)
        report, _, files = _derive_trace(Path(recording), model, work, coverage)
        target.mkdir(mode=0o700)
        for name in files:
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write((work / name).read_bytes())
    return report


def _batches(calls: list[_Call]) -> Iterator[tuple[list[str], list[str]]]:
    controls: list[_Call] = []
    for name in dict.fromkeys(c[0] for c in calls):
        if name in _NUMERIC:
            controls.extend((name, values, value) for values, value in _NUMERIC[name])
        else:
            pos, neg = _CONTROLS[name]
            controls.extend([(name, pos, True), (name, neg, False)])
    # Keep each command line short, including for cross-platform adapters.
    args: list[str] = []
    expected: list[str] = []
    size = 0
    for cmd, values, answer in controls + calls:
        fields = [cmd, *map(str, values)]
        extra = sum(len(x) + 1 for x in fields)
        if size + extra > 6000:
            yield args, expected
            args, expected, size = [], [], 0
        args.extend(fields)
        expected.append(str(answer).lower())
        size += extra
    if args:
        yield args, expected


def _bound(root: Path, work: Path, files: list[str]) -> str:
    for name in files:
        path = root / name
        if any(p.is_symlink() for p in path.parents if p == root or root in p.parents):
            raise ValueError(f"unexpected link in {name}")
        if _read(root, name) != (work / name).read_bytes():
            return name
    return ""


def check_proof(
    directory: str | Path,
    *,
    against: str | Path,
    model: str | None = None,
    expect: str = "ok",
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
    require_formal: bool = False,
    coverage: str | Path | None = None,
    require_coverage: bool = False,
) -> TraceVerification:
    """Reconstruct evidence and compare a caller-selected expected outcome."""
    if require_formal and not (antt and rattle):
        raise ValueError("--require-formal needs --antt and --rattle")
    if require_coverage and coverage is None:
        raise ValueError("--require-coverage needs --coverage")
    root = Path(directory)
    data = json.loads(_read(root, "manifest.json"), object_pairs_hook=unique_fields)
    if isinstance(data, dict) and data.get("schema") in (1, 2):
        raise ValueError(
            "history certificates now use schema 3. Run prove again on the original JSONL"
        )
    if model is None:
        try:
            model = data["report"]["model"]
        except (TypeError, KeyError) as error:
            raise ValueError("expected a trace proof manifest") from error
        if not isinstance(model, str):
            raise ValueError("expected a model name")
    with TemporaryDirectory() as folder:
        work = Path(folder)
        report, calls, files = _derive_trace(Path(against), model, work, coverage)
        changed = _bound(root, work, files)
        if changed:
            return TraceVerification(
                report,
                expect,
                "changed",
                error=f"{changed} differs from reconstruction",
            )
        return _replay(work, report, expect, calls, antt, rattle)


def _write_projects(work: Path, claims: list[str]) -> list[str]:
    if not claims:
        raise ValueError("empty formal project")
    files: list[str] = []
    for start in range(0, len(claims), _BATCH):
        folder = f"part-{start // _BATCH:03d}"
        project = work / folder
        (project / "src").mkdir(parents=True)
        (project / "antt-project.json").write_bytes(
            _json({"name": "history", "native-extensions": ["nat"]})
        )
        (project / "src/Lib.antt").write_bytes(_source(claims[start : start + _BATCH]))
        files.extend([f"{folder}/antt-project.json", f"{folder}/src/Lib.antt"])
    return files


def _replay(
    work: Path,
    report: TraceProof,
    expect: str,
    calls: list[_Call],
    antt: str | Path | None,
    rattle: str | Path | None,
) -> TraceVerification:
    if not calls or not any(work.glob("part-*")):
        raise ValueError("no obligations to replay")
    a = r = "not_run"
    errors = []
    if antt:
        for part in sorted(work.glob("part-*")):
            passed, code = _check_antt(antt, part)
            if not passed:
                a = "failed"
                errors.append(f"AnTT failed for {part.name} (exit {code})")
                break
        else:
            a = "passed"
    if rattle:
        for batch, (args, expected) in enumerate(_batches(calls)):
            code, output = _invoke(rattle, args, work)
            if code or output != "\n".join(expected):
                r = "failed"
                errors.append(f"Rattle disagreement in batch {batch} (exit {code})")
                break
        else:
            r = "passed"
    return TraceVerification(report, expect, "matched", a, r, ". ".join(errors))
