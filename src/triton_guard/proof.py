"""Bind reduced events to locally regenerated, independently checkable goals."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .certificates import _HEADER
from .continuity import check_continuity
from .inspection import TRACE_CHECKERS
from .kv_proof import kv_goals, kv_witness
from .repro import _demo, _reduce
from .state_proof import state_goals, state_witness
from .trace import read_events
from .verify import verify_bundle

_RECORDS = ("report.json", "trace.jsonl")
_PROJECT = "antt-project.json"
_SOURCE = "src/Lib.antt"
_INDEX = "evidence.json"


@dataclass(frozen=True, slots=True)
class ProofCheck:
    """Results for a particular recorded finding, not the whole inference engine."""

    finding: str
    binding: str
    antt: str = "not_run"
    rattle: str = "not_run"
    detail: str = ""
    original: str = "not_run"

    @property
    def full_check(self) -> bool:
        return (
            self.binding == self.original == "matched"
            and self.antt == self.rattle == "passed"
        )

    @property
    def ok(self) -> bool:
        return self.binding == "matched" and "failed" not in (self.antt, self.rattle)

    def as_dict(self) -> dict[str, Any]:
        return dict(ok=self.ok, full_check=self.full_check, **asdict(self))

    def __str__(self) -> str:
        return (
            f"{self.finding}  evidence {self.binding}  original {self.original}  "
            f"AnTT {self.antt}  Rattle {self.rattle}  {self.detail}"
        ).rstrip()


def _read(root: Path, name: str) -> bytes:
    path = root / name
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file for {name}")
    return path.read_bytes()


def _json(data: dict[str, Any]) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _derive(root: Path, work: Path) -> tuple[str, dict[str, int]]:
    # Snapshot only data. Do not search for executable code in the input directory.
    hashes = {}
    for name in _RECORDS:
        raw = _read(root, name)
        (work / name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    checked = verify_bundle(work)
    checked.require_ok()
    finding = checked.observed
    events = list(read_events(work / "trace.jsonl"))
    kind = finding["kind"]
    if checked.command == "continuity":
        witness = kv_witness(events, finding)
        goals = kv_goals(kind, witness)
    elif (checked.command, kind) in {
        ("lifetime", "stale_write"),
        ("rollback", "stale_source"),
    }:
        witness = state_witness(checked.command, events, finding)
        goals = state_goals(checked.command, witness)
    else:
        raise ValueError(f"no proof template for {kind}")
    index = dict(
        version=1,
        command=checked.command,
        finding=finding,
        witness=witness,
        sha256=hashes,
    )
    (work / _INDEX).write_bytes(_json(index))
    (work / _PROJECT).write_bytes(
        _json({"name": "kvchecks", "native-extensions": ["nat"]})
    )
    (work / "src").mkdir()
    # A generation-only proof does not use multiplication. Keep the generated
    # project warning-free so we can require one unambiguous checker summary.
    header = _HEADER.replace(", ◌*◌", "") if kind == "stale_write" else _HEADER
    (work / _SOURCE).write_bytes((header + "\n" + goals + "\n").encode())
    return kind, witness


def export_proof(bundle: str | Path, out: str | Path) -> str:
    """Create a new data-only proof directory for a supported failure."""
    target = Path(out)
    if target.exists() or target.is_symlink():
        raise ValueError("proof output must be a new directory")
    with TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        kind, _ = _derive(Path(bundle), work)
        target.mkdir(mode=0o700)
        (target / "src").mkdir()
        for name in (*_RECORDS, _INDEX, _SOURCE, _PROJECT):
            with (target / name).open("xb") as stream:
                stream.write((work / name).read_bytes())
    return kind


def _rattle_calls(kind: str, w: dict[str, int]) -> list[tuple[str, list[int], str]]:
    # Pair each Boolean observation with a control that flips its result.
    # A driver printing a constant cannot validate a finding.
    if kind in {"page_changed", "prefix_overwrite"}:
        size, offset = w["capacity"], w["offset"]
        same = kind == "prefix_overwrite"
        calls = [
            ("slot", [w["old"], size, offset], str(w["slot"])),
            ("page", [w["old"], w["new"], size, offset], str(same).lower()),
        ]
        if same:
            window = [size, offset, w["stop"], w["cached"]]
            pages = [w["old"], w["writer_page"], w["new"]]
            steps = [w["previous"], w["write"], w["resume"]]
            owner = w["owner"]
            calls.extend(
                [
                    ("page", [w["old"], w["old"] ^ 1, size, offset], "false"),
                    ("overlap", window, "true"),
                    ("overlap", [size, offset, w["stop"], offset], "false"),
                    ("conflict", [*window, *pages, owner, w["writer"], *steps], "true"),
                    ("conflict", [*window, *pages, owner, owner, *steps], "false"),
                ]
            )
        else:
            calls.append(("page", [w["old"], w["old"], size, offset], "true"))
            calls.append(("slot", [w["new"], size, offset], str(w["new_slot"])))
    else:
        current = w["expected"]
        calls = [
            ("generation", [w["actual"], current], "false"),
            ("generation", [current, current], "true"),
        ]
        if kind == "stale_source":
            addr = [w["row"], w["capacity"], w["node"]]
            calls.append(("slot", addr, str(w["slot"])))
            calls.append(("copy", [*addr, current, w["actual"], w["slot"]], "false"))
            calls.append(("copy", [*addr, current, current, w["slot"]], "true"))
    for cmd, values, _ in calls:
        for i, value in enumerate(values):
            bits = 64 if cmd == "copy" and i == 5 else 32
            if not 0 <= value < (1 << bits):
                raise ValueError(f"{cmd} argument exceeds Rattle u{bits}")
    return calls


def _invoke(tool: str | Path, args: list[str], work: Path) -> tuple[int, str]:
    path = Path(tool)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("supply an absolute path to a trusted checker")
    try:
        run = subprocess.run(
            [str(path), *args],
            cwd=work,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{path.name} timed out") from exc
    # Permit a single final line break. Extra whitespace, diagnostics or
    # empty records cannot stand in for any part of the checker protocol.
    return run.returncode, run.stdout.removesuffix("\n")


def _check_antt(antt: str | Path, work: Path) -> tuple[bool, int]:
    # Our templates declare exactly the Equal abbreviation and one
    # public declaration per goal. Count the regenerated source only.
    source = (work / _SOURCE).read_text(encoding="utf-8")
    count = len(re.findall(r"^(?:abbrev )?pub ", source, re.MULTILINE))
    code, output = _invoke(antt, ["check", "--no-cache", "src/Lib.antt"], work)
    # The pinned single-file checker emits one summary and an optional
    # note about native arithmetic. Never accept a partial success.
    return not (
        code
        or count < 2
        or not re.fullmatch(
            rf"src/Lib\.antt: {count} declaration\(s\) admitted, 0 rejected, 0 with holes"
            r'(?:; native code enabled \(nat: "native-extensions" in the project file\):'
            r" it answered in the checks of [0-9]+ of the kernel item\(s\) this session admitted)?",
            output,
        )
    ), code


def _matches_source(work: Path, against: str | Path) -> bool:
    """Compare all parsed records and the reduction, independent of JSON spacing."""
    report = json.loads((work / "report.json").read_bytes())
    if "recording_sha256" not in report:
        raise ValueError("rerun minimize on the original recording to bind all events")
    source = list(read_events(against))
    command = report["command"]
    continuity = command == "continuity"
    if report["demo"] and source != _demo(continuity):
        return False
    if continuity:
        finding = check_continuity(source).diagnostic()
    else:
        finding = TRACE_CHECKERS[command](source).as_dict()
    if finding["kind"] == "incomplete":
        raise ValueError("incomplete original recording")
    if finding != report["original"]:
        return False
    # Repeat the same trial schedule on the independently supplied file.
    trials = report["trials"]
    budget = max(1, trials + int(not report["limit_reached"]))
    records, rebuilt = _reduce(source, budget, continuity, report["demo"])
    return records == list(read_events(work / "trace.jsonl")) and all(
        rebuilt[k] == report[k] for k in report if k != "version"
    )


def verify_proof(
    directory: str | Path,
    *,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
    against: str | Path | None = None,
) -> ProofCheck:
    """Rebuild evidence from observations before invoking any requested tools.

    Only run trusted tools supplied by the caller, inside a fresh directory.
    Without tools a successful result verifies the data binding alone.
    """
    root = Path(directory)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        kind, witness = _derive(root, work)
        for name in (_INDEX, _PROJECT, _SOURCE):
            if _read(root, name) != (work / name).read_bytes():
                return ProofCheck(
                    kind, "changed", detail=f"{name} differs from reconstruction"
                )
        if against is not None and Path(against).samefile(root / "trace.jsonl"):
            raise ValueError("provide a separate original recording for --against")
        if against is not None and not _matches_source(work, against):
            return ProofCheck(
                kind,
                "changed",
                original="changed",
                detail="original recording or reduction differs",
            )
        a = r = "not_run"
        errors = []
        if antt is not None:
            passed, code = _check_antt(antt, work)
            if not passed:
                a = "failed"
                errors.append(f"AnTT did not confirm all goals (exit {code})")
            else:
                a = "passed"
        if rattle is not None:
            for cmd, values, expected in _rattle_calls(kind, witness):
                code, output = _invoke(rattle, [cmd, *map(str, values)], work)
                if code or output != expected:
                    r = "failed"
                    errors.append(
                        f"Rattle {cmd} did not confirm the witness (exit {code})"
                    )
                    break
            else:
                r = "passed"
        return ProofCheck(
            kind,
            "matched",
            a,
            r,
            ". ".join(errors),
            "matched" if against is not None else "not_run",
        )
