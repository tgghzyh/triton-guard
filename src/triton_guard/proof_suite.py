"""Build a reviewable certificate and check it against an independent trace."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import ownership_model, prefix_model, speculation_model
from .certificates import _HEADER
from .proof import _check_antt, _invoke, _json, _read
from .repro import _recording_digest
from .trace import read_events, unique_fields

MODELS = {
    "prefix": prefix_model.analyze,
    "ownership": ownership_model.analyze,
    "speculation": speculation_model.analyze,
}

_Call = tuple[str, tuple[int, ...], bool | int]
# A known true and false control for every Boolean contract. A successful
# trace alone cannot distinguish the correct driver from a constant answer.
_CONTROLS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "transition": ((0, 1, 2, 2, 3, 0, 0), (0, 1, 2, 2, 3, 0, 1)),
    "conflict": (
        (4, 0, 1, 2, 2, 2, 2, 0, 1, 0, 1, 2),
        (4, 0, 1, 2, 2, 2, 2, 0, 1, 0, 0, 2),
    ),
    "page": ((3, 3, 4, 1), (3, 2, 4, 1)),
    "generation": ((8, 8), (7, 8)),
    "copy": ((1, 8, 2, 8, 8, 10), (1, 8, 2, 8, 7, 10)),
    "reference": ((1, 1, 1, 0, 1), (1, 1, 1, 1, 1)),
    "writable": ((2, 2, 1, 1, 0), (2, 2, 1, 1, 1)),
    "cow": ((1, 2, 3, 3, 3), (1, 2, 3, 3, 0)),
    "reusable": ((0, 1, 2), (1, 1, 2)),
    "edge": ((4, 2, 1, 1), (4, 2, 1, 0)),
    "resolution": ((2, 1), (2, 0)),
    "round": ((5, 5, 7, 7, 1, 1), (5, 5, 8, 7, 1, 1)),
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
        return (
            f"{status}  {self.report.model}  {self.report.kind}  expected {self.expected}  "
            f"evidence {self.binding}  AnTT {self.antt}  Rattle {self.rattle}\n"
            f"{self.error or self.report.detail}"
        )


def _decision(name: str, args: list[int], answer: int | bool) -> _Call:
    if name == "slot":
        arity = 3
        if type(answer) is not int or not 0 <= answer < 2**64:
            raise ValueError("invalid physical slot result")
    else:
        if name not in _CONTROLS or type(answer) is not bool:
            raise ValueError("unknown Rattle decision")
        arity = len(_CONTROLS[name][0])
    if len(args) != arity:
        raise ValueError(f"wrong number of arguments for {name}")
    for i, arg in enumerate(args):
        bits = 64 if name == "copy" and i == 5 else 32
        if type(arg) is not int or not 0 <= arg < 1 << bits:
            raise ValueError(f"{name} argument {i} does not fit u{bits}")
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
    recording: Path, model: str, work: Path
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
    calls = list(dict.fromkeys(_decision(*c) for c in result["calls"]))
    claims = list(dict.fromkeys(result["goals"]))
    if max(len(calls), len(claims)) > _MAX_DISTINCT:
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
    )
    files = ["manifest.json"]
    for start in range(0, len(claims), _BATCH):
        folder = f"part-{start // _BATCH:03d}"
        project = work / folder
        (project / "src").mkdir(parents=True)
        (project / "antt-project.json").write_bytes(
            _json({"name": "history", "native-extensions": ["nat"]})
        )
        (project / "src/Lib.antt").write_bytes(_source(claims[start : start + _BATCH]))
        files.extend([f"{folder}/antt-project.json", f"{folder}/src/Lib.antt"])
    (work / "manifest.json").write_bytes(
        _json(dict(schema=1, report=asdict(report), calls=calls))
    )
    return report, calls, files


def prove_trace(recording: str | Path, out: str | Path, *, model: str) -> TraceProof:
    """Export claims for a complete trace without invoking any checker."""
    target = Path(out)
    if target.exists() or target.is_symlink():
        raise ValueError("proof output must be a new directory")
    with TemporaryDirectory(dir=target.parent) as folder:
        work = Path(folder)
        report, _, files = _derive_trace(Path(recording), model, work)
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
        if name == "slot":
            controls.extend([("slot", (0, 4, 0), 0), ("slot", (2, 4, 1), 9)])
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
) -> TraceVerification:
    """Reconstruct evidence and compare a caller-selected expected outcome."""
    if require_formal and not (antt and rattle):
        raise ValueError("--require-formal needs --antt and --rattle")
    root = Path(directory)
    if model is None:
        data = json.loads(_read(root, "manifest.json"), object_pairs_hook=unique_fields)
        try:
            model = data["report"]["model"]
        except (TypeError, KeyError) as error:
            raise ValueError("expected a trace proof manifest") from error
        if not isinstance(model, str):
            raise ValueError("expected a model name")
    with TemporaryDirectory() as folder:
        work = Path(folder)
        report, calls, files = _derive_trace(Path(against), model, work)
        changed = _bound(root, work, files)
        if changed:
            return TraceVerification(
                report,
                expect,
                "changed",
                error=f"{changed} differs from reconstruction",
            )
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
                if code or output.splitlines() != expected:
                    r = "failed"
                    errors.append(f"Rattle disagreement in batch {batch} (exit {code})")
                    break
            else:
                r = "passed"
        return TraceVerification(report, expect, "matched", a, r, ". ".join(errors))
