"""Find and recheck single-field counterexamples to recorded history models."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .continuity import check_continuity
from .proof_suite import MODELS, TraceVerification, check_proof, prove_trace
from .repro import _recording_digest
from .trace import read_events
from .verification import verify_trace

_MODELS = ("prefix", "ownership", "tickets", "speculation", "scatter")
_LIMIT = 16 * 1024**2
_Record = dict[str, Any]
_History = list[_Record]
_RULES = {
    "scatter": "Flip one readback bit, alter a store address or break a launch snapshot link.",
    "prefix": "Redirect a retained page or split one intermediate request alias, leaving every write intact.",
    "ownership": "Change the last copied or retained word, then try an older generation or another holder.",
    "tickets": "Change callback identity or a detach word, then try an older generation or another holder.",
    "speculation": "Change a producer tag or source slot, then try a mismatched resolver or broken path.",
}


@dataclass(frozen=True)
class _Edit:
    line: int
    field: str
    indices: tuple[int, ...]
    before: int | str
    after: int | str

    def apply(self, rows: _History) -> _History:
        """Copy just the modified path. An edit always replaces one scalar."""
        i = self.line - 1
        trial = rows.copy()
        trial[i] = current = rows[i].copy()
        path: tuple[str | int, ...] = (self.field, *self.indices)
        target: Any = current
        for key in path[:-1]:
            target[key] = target[key].copy()
            target = target[key]
        if target[path[-1]] != self.before or self.before == self.after:
            raise ValueError("invalid counterexample edit")
        target[path[-1]] = self.after
        return trial


def _edits(model: str, events: _History, locked: bool) -> Iterator[_Edit]:
    # A plan fixes the scheduler fields. Never synthesize a matching plan
    # from a modified recording or relax the plan to admit a mutation.
    if model == "scatter":
        # Try one representative of each fault class before moving to the
        # next launch. Preserve all planned dimensions and slot assignments.
        for line, event in enumerate(events, 1):
            addresses = event["addresses"]
            active = next((i for i, a in enumerate(addresses) if a >= 0), None)
            padding = next((i for i, a in enumerate(addresses) if a == -1), None)
            after = event["after"]
            written = set(addresses)
            if active is not None:
                addr = addresses[active]
                yield _Edit(line, "after", (addr,), after[addr], after[addr] ^ 1)
                yield _Edit(line, "addresses", (active,), addr, -1)
                if len(after) > 1:
                    yield _Edit(
                        line, "addresses", (active,), addr, (addr + 1) % len(after)
                    )
            if padding is not None:
                yield _Edit(line, "addresses", (padding,), -1, 0)
            untouched = next((a for a in range(len(after)) if a not in written), None)
            if untouched is not None:
                old = after[untouched]
                yield _Edit(line, "after", (untouched,), old, old ^ 1)
            if line > 1:
                old = event["before"][0]
                yield _Edit(line, "before", (0,), old, old ^ 1)
        return

    if model == "prefix":
        prior: dict[str, int] = {}
        for line, e in enumerate(events, 1):
            size, pages = e["block_size"], e["num_blocks"]
            for row, name in enumerate(e["requests"]):
                old = prior.get(name, 0)
                prior[name] = e["lengths"][row]
                if old and pages > 1:
                    count = (
                        old // size if old < prior[name] else (old + size - 1) // size
                    )
                    for logical in range(count):
                        page = e["block_table"][row][logical]
                        other = (page + 1) % pages
                        yield _Edit(line, "block_table", (row, logical), page, other)
        if not locked:
            # A short decode may never cross a page boundary. Relabeling
            # one intermediate append tests continuity at the next resume.
            fresh = next(f"r{i}" for i in range(len(prior) + 1) if f"r{i}" not in prior)
            seen: set[str] = set()
            for line, e in enumerate(events, 1):
                for row, name in enumerate(e["requests"]):
                    end = e["lengths"][row]
                    if name in seen and e["prefix_lengths"][row] < end < prior[name]:
                        yield _Edit(line, "requests", (row,), name, fresh)
                    seen.add(name)
        return

    if model == "speculation":
        latest: dict[int, int] = {}
        earlier: dict[int, int] = {}
        drafts: dict[int, _Record] = {}
        paths: dict[int, list[int]] = {}
        for line, e in enumerate(events, 1):
            row, tag = e["row"], e["generation"]
            if e["op"] == "verify":
                if row in latest:
                    earlier[row] = latest[row]
                latest[row] = tag
                drafts[row] = e
            elif e["op"] == "resolve":
                paths[row] = e["accepted"]
            elif e["op"] == "copy":
                source = earlier.get(row, tag - 1 if tag else 1)
                yield _Edit(line, "source_generation", (), tag, source)
                if tag < 2**32 - 1 and tag + 1 != source:
                    yield _Edit(line, "source_generation", (), tag, tag + 1)
                width = drafts[row]["capacity"]
                live = len(drafts[row]["parents"])
                path = paths[row]
                selected = set(path)
                if len(path) > 1:
                    yield _Edit(line, "slot", (), e["slot"], row * width + path[0])
                skipped = next((n for n in range(live) if n not in selected), None)
                if skipped is not None:
                    yield _Edit(line, "slot", (), e["slot"], row * width + skipped)
                if live < width:
                    yield _Edit(line, "slot", (), e["slot"], row * width + live)
                yield _Edit(line, "slot", (), e["slot"], (row ^ 1) * width + path[-1])
        if not locked:
            for line, e in enumerate(events, 1):
                if e["op"] == "resolve":
                    yield _Edit(
                        line,
                        "request",
                        (),
                        e["request"],
                        "r0" if e["request"] != "r0" else "r1",
                    )
                    path = e["accepted"]
                    if len(path) > 1:
                        yield _Edit(line, "accepted", (1,), path[1], path[0])
                    if path:
                        yield _Edit(line, "accepted", (0,), path[0], 2**32 - 1)
        return

    if model == "tickets" and not locked:
        previous: int | None = None
        for line, e in enumerate(events, 1):
            if e["op"] in {"complete", "cancel"}:
                number = e["ticket"]
                if previous is not None:
                    yield _Edit(line, "ticket", (), number, previous)
                tag = e["generation"]
                yield _Edit(line, "generation", (), tag, tag - 1 if tag else 1)
                yield _Edit(
                    line,
                    "request",
                    (),
                    e["request"],
                    "r0" if e["request"] != "r0" else "r1",
                )
                yield _Edit(line, "block", (), e["block"], e["block"] ^ 1)
                previous = number
    for line, e in enumerate(events, 1):
        if e["op"] == "detach":
            last = e["words"] - 1
            for key in ("copied", "retained"):
                word = e[key][last]
                yield _Edit(line, key, (last,), word, word ^ 1)
    if not locked:
        for line, e in enumerate(events, 1):
            if e["op"] in {"write", "read", "release", "detach"}:
                tag = e["generation"]
                if tag:
                    yield _Edit(line, "generation", (), tag, tag - 1)
                yield _Edit(
                    line,
                    "request",
                    (),
                    e["request"],
                    "r0" if e["request"] != "r0" else "r1",
                )


def _locate(model: str, events: _History, kind: str, step: int) -> int:
    """First contradictory prefix, including ties at one scheduler step."""
    lo, hi = 1, len(events)
    while lo < hi:
        middle = (lo + hi) // 2
        found = MODELS[model](events[:middle])
        if found["kind"] == kind:
            hi = middle
        else:
            lo = middle + 1
    finding = MODELS[model](events[:lo])
    if (finding["kind"], finding["step"], events[lo - 1]["step"]) != (kind, step, step):
        raise ValueError("cannot reproduce the first violating event")
    return lo


def _context(model: str, events: _History, line: int, kind: str) -> list[int]:
    """Return related earlier lines as context, without dropping trace events."""
    fault = events[line - 1]
    if model == "scatter":
        return [line - 1] if line > 1 else []
    if model == "prefix":
        diagnostic = check_continuity(events).diagnostic()
        steps = {diagnostic.get("previous_step"), diagnostic.get("write_step")}
        return [i for i, e in enumerate(events[: line - 1], 1) if e["step"] in steps]
    related: dict[str, int] = {}
    pending: dict[int, int] = {}
    for index, e in enumerate(events[: line - 1], 1):
        op = e["op"]
        if model == "speculation":
            if e["row"] == fault["row"]:
                if op == "verify":
                    related.pop("resolve", None)
                    related.pop("copy", None)
                if op in ("verify", "resolve", "copy"):
                    related[op] = index
                if op == "verify" and e["generation"] == fault.get("source_generation"):
                    related["producer"] = index
            continue
        if "ticket" in fault and e.get("ticket") == fault["ticket"]:
            related["issued" if op == "plan" else "closed"] = index
        block = fault["target"] if kind == "pending_target" else fault["block"]
        if e.get("target") == block or e.get("block") == block:
            related["prior"] = index
            if op == "alloc" or e.get("target") == block:
                related["allocation"] = index
                related.pop("share", None)
                if e.get("target_generation", e["generation"]) == fault["generation"]:
                    related["producer"] = index
            if op == "share":
                related["share"] = index
            if op == "detach":
                related["snapshot"] = index
            if op == "plan":
                pending[e["ticket"]] = index
            elif op in ("complete", "cancel"):
                pending.pop(e["ticket"], None)
        if "target" in fault and fault["target"] in (e.get("block"), e.get("target")):
            related["destination"] = index
    if pending and kind in ("pending_write", "pending_target"):
        related["pending"] = next(iter(pending.values()))
    return sorted(set(related.values()))


def _copy_input(path: Path, output: Path) -> None:
    if not path.is_file() or path.stat().st_size > _LIMIT:
        raise ValueError("expected a regular JSONL file of at most 16 MiB")
    with path.open("rb") as stream:
        data = stream.read(_LIMIT + 1)
    if len(data) > _LIMIT:
        raise ValueError("recording grew beyond 16 MiB")
    output.write_bytes(data)


def _check(
    path: Path,
    proof: Path,
    model: str,
    kind: str,
    coverage: Path | None,
    formal: bool,
    antt: str | Path | None,
    rattle: str | Path | None,
) -> TraceVerification:
    if formal:
        check = verify_trace(
            path,
            model=model,
            coverage=coverage,
            require_coverage=coverage is not None,
            expect=kind,
            out=proof,
            antt=antt,
            rattle=rattle,
        )
    else:
        original = prove_trace(path, proof, model=model, coverage=coverage)
        check = check_proof(
            proof,
            against=path,
            model=model,
            coverage=coverage,
            require_coverage=coverage is not None,
            expect=kind,
        )
        if original != check.report:
            raise ValueError("recording changed during counterexample replay")
    if not check.ok or (formal and not check.full_check):
        raise ValueError(f"counterexample check failed: {check}")
    return check


def _search(
    model: str, events: _History, locked: bool, budget: int, target: str | None
) -> tuple[_Edit | None, _History, str, int, str]:
    trials = 0
    for edit in _edits(model, events, locked):
        if trials >= budget:
            return None, events, "ok", trials, "budget"
        trials += 1
        changed = edit.apply(events)
        result = MODELS[model](changed)
        if result["kind"] not in ("ok", "incomplete") and target in (
            None,
            result["kind"],
        ):
            return edit, changed, result["kind"], trials, "found"
    return None, events, "ok", trials, "exhausted"


def _html(report: _Record, events: _History) -> str:
    """Only static markup and escaped excerpts, with no external assets."""

    def text(value: Any) -> str:
        value = str(value)
        return escape(value if len(value) <= 480 else value[:479] + "…", quote=True)

    finding = report["finding"]
    edit = report["edit"]
    header = {
        "generated": "Generated counterexample",
        "observed": "Recorded violation",
        "no_match": "No matching edit",
    }[report["mode"]]
    badge = "AnTT + Rattle verified" if report["full_check"] else "Python replay only"
    search = report["search"]
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">""",
        "<title>Triton Guard · " + header + "</title>",
        """<style>
        *{box-sizing:border-box}body{margin:0 auto;padding:2.5rem 1rem;max-width:55rem;
        font:16px/1.6 system-ui,sans-serif;background:#f6f8fb;color:#142435}
        h1,h2{line-height:1.2}h1{font-size:clamp(1.55rem,5vw,2.4rem)}h2{font-size:1.2rem}
        header,a{color:#106560}header{font-weight:700}a{margin-right:1rem}
        article,section{background:white;padding:1rem 1.25rem;border:1px solid #dce3ea;
        border-radius:.55rem;margin:1rem 0;overflow-wrap:anywhere}
        code{font-size:.93rem;white-space:pre-wrap;overflow-wrap:anywhere}
        ol{list-style:none;margin:1rem 0 1.5rem 1rem;padding:0;border-left:2px solid #93aabd}
        li{padding:0 0 0 1.2rem;position:relative}
        li:before{content:'';position:absolute;left:-.52rem;top:1.55rem;width:.9rem;height:.9rem;
        background:#226b72;border-radius:50%}.fault:before{background:#b42a35}
        .fault article{border-color:#cf7178;background:#fff7f7}
        .fault strong,del{color:#982636}ins{color:#126257}
        details{margin-top:.5rem}summary{cursor:pointer}
        </style></head><body>""",
        f"<header>TRITON GUARD &nbsp;·&nbsp; {text(report['model'])} &nbsp;·&nbsp; {badge}</header>",
        f"<h1>{header}</h1>",
    ]
    if finding is not None:
        parts.append(
            f"<h2>{text(finding['kind'])} &nbsp;·&nbsp; step {finding['step']} &nbsp;·&nbsp; line {finding['line']}</h2>"
        )
        parts.append("<section>" + text(finding["detail"]) + "</section>")
        if edit:
            name = edit["field"] + "".join(f"[{i}]" for i in edit["indices"])
            parts.append(
                f"<section>Changed on line {edit['line']} &nbsp; <code>{text(name)} &nbsp; <del>{text(edit['before'])}</del> → <ins>{text(edit['after'])}</ins></code></section>"
            )
            parts.append(
                "<p>This example changes one scalar in a copy of the input. It does not establish a fault in the original run.</p>"
            )
        parts.append("<h2>Evidence in file order</h2><ol>")
        for line in sorted(
            {
                *finding["related_lines"],
                finding["line"],
                *([edit["line"]] if edit else []),
            }
        ):
            row = events[line - 1]
            failure = line == finding["line"]
            role = (
                "First violation"
                if failure
                else "Edited event"
                if edit and line == edit["line"]
                else "Related event"
            )
            description = (
                f"KV scatter · slots {row['slot_mapping']} · {row['width']} words per slot"
                if "addresses" in row
                else f"{row.get('op', 'batch')} · {row.get('request', row.get('requests', ''))}"
            )
            parts.append(f"""<li class="{"fault" if failure else "context"}"><article>
            <strong>{role} · line {line} · step {row["step"]}</strong>
            <div>{text(description)}</div>
            <details><summary>Event excerpt</summary><code>{text(json.dumps(row, sort_keys=True))}</code></details>
            </article></li>""")
        parts.append(
            "</ol><p>Related lines are context. Replay uses every event in the file.</p>"
        )
    else:
        parts.append(
            "<p>The original recording passed. The tested edits did not produce an eligible violation.</p>"
        )
    parts.append(f"<section><h2>Search scope</h2><p>{text(search['rules'])}</p>")
    if search["target"]:
        parts.append(f"<p>Requested diagnosis · {text(search['target'])}</p>")
    parts.append(
        f"<p>Trials {search['trials']} / {search['budget']} · {text(search['stop'])} · {('plan fixed' if report['coverage'] else 'no external plan')}</p>"
    )
    parts.append(
        "<p>This bounded search checks metadata. It cannot establish safety outside the recorded history.</p></section>"
    )
    parts.append(
        "<nav><a href='source.jsonl'>Original</a><a href='report.json'>Report</a>"
    )
    if report["coverage"]:
        parts.append("<a href='coverage.jsonl'>Plan</a>")
    if finding:
        parts.append(
            "<a href='trace.jsonl'>Witness</a><a href='proof/manifest.json'>Witness evidence</a>"
        )
    if report["mode"] != "observed":
        parts.append("<a href='source-proof/manifest.json'>Original evidence</a>")
    parts.append("</nav></body></html>\n")
    return "".join(parts)


def _build(
    original: Path,
    work: Path,
    model: str,
    coverage: str | Path | None,
    budget: int,
    target: str | None,
    require_formal: bool,
    antt: str | Path | None,
    rattle: str | Path | None,
) -> _Record:
    if model not in _MODELS:
        raise ValueError("unknown counterexample model")
    if type(budget) is not int or not 1 <= budget <= 128:
        raise ValueError("expected a search budget between 1 and 128")
    if target is not None and (
        not re.fullmatch("[a-z][a-z_]{0,63}", target) or target in {"ok", "incomplete"}
    ):
        raise ValueError("expected a violation name for --kind")
    if (antt is None) != (rattle is None):
        raise ValueError("supply both --antt and --rattle")
    formal = require_formal or antt is not None
    source = work / "source.jsonl"
    _copy_input(original, source)
    plan = None
    if coverage is not None:
        if original.samefile(coverage):
            raise ValueError("coverage needs a separate scheduler plan")
        plan = work / "coverage.jsonl"
        _copy_input(Path(coverage), plan)
    rows = list(read_events(source))
    initial = MODELS[model](rows)["kind"]
    clean = initial == "ok"
    baseline = _check(
        source,
        work / ("source-proof" if clean else "proof"),
        model,
        initial,
        plan,
        formal,
        antt,
        rattle,
    )
    if baseline.report.recording_sha256 != _recording_digest(rows):
        raise ValueError("source digest mismatch")
    if not clean and target not in (None, initial):
        raise ValueError(
            f"original first violation is {initial}, not the requested {target}"
        )
    edit = None
    trials = 0
    witness = rows
    stop = "already_failing"
    kind = initial
    if clean:
        edit, witness, kind, trials, stop = _search(
            model, rows, plan is not None, budget, target
        )
    mode = "observed" if not clean else "generated" if edit is not None else "no_match"
    finding = None
    checked = None
    if mode != "no_match":
        trace = work / "trace.jsonl"
        if edit is None:
            trace.write_bytes(source.read_bytes())
            checked = baseline
        else:
            with trace.open("x", encoding="utf-8", newline="\n") as stream:
                for event in witness:
                    print(
                        json.dumps(event, separators=(",", ":"), allow_nan=False),
                        file=stream,
                    )
            checked = _check(
                trace, work / "proof", model, kind, plan, formal, antt, rattle
            )
        proof = checked.report
        if (
            proof.kind != kind
            or proof.step is None
            or proof.recording_sha256 != _recording_digest(witness)
            or proof.coverage_sha256 != baseline.report.coverage_sha256
        ):
            raise ValueError("witness does not reproduce the expected history")
        line = _locate(model, witness, kind, proof.step)
        if edit is not None and line < edit.line:
            raise ValueError("violation predates the edit")
        finding = dict(
            kind=kind,
            step=proof.step,
            line=line,
            detail=proof.detail,
            related_lines=_context(model, witness, line, kind),
        )
    report = dict(
        schema=1,
        model=model,
        mode=mode,
        found=finding is not None,
        coverage=plan is not None,
        full_check=baseline.full_check and (checked is None or checked.full_check),
        search=dict(
            rules=_RULES[model], budget=budget, trials=trials, stop=stop, target=target
        ),
        edit=None if edit is None else dict(asdict(edit), indices=list(edit.indices)),
        finding=finding,
        original=baseline.as_dict(),
        witness=checked.as_dict() if checked else None,
    )
    (work / "report.json").write_bytes(
        (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    )
    (work / "index.html").write_bytes(_html(report, witness).encode())
    return report


def _export_tree(work: Path, target: Path) -> None:
    """Create new evidence files without copying filesystem-specific metadata."""
    target.mkdir(mode=0o700)
    for source in sorted(work.rglob("*")):
        dest = target / source.relative_to(work)
        if source.is_dir():
            dest.mkdir(mode=0o700)
        else:
            with dest.open("xb") as stream:
                stream.write(source.read_bytes())


def _compare(reference: Path, submitted: Path) -> None:
    # Walk only the locally generated tree. Never run submitted scripts,
    # parse a supplied manifest for policy, or follow links into a proof.
    if submitted.is_symlink() or not submitted.is_dir():
        raise ValueError("expected a regular counterexample directory")
    if {p.name for p in reference.iterdir()} != {p.name for p in submitted.iterdir()}:
        raise ValueError("counterexample files differ from reconstruction")
    for expected in reference.iterdir():
        actual = submitted / expected.name
        if expected.is_dir():
            _compare(expected, actual)
        elif (
            actual.is_symlink()
            or not actual.is_file()
            or expected.stat().st_size != actual.stat().st_size
            or expected.read_bytes() != actual.read_bytes()
        ):
            raise ValueError(f"changed counterexample file {expected.name}")


def counterexample(
    recording: str | Path,
    *,
    model: str,
    out: str | Path | None = None,
    check: str | Path | None = None,
    coverage: str | Path | None = None,
    require_coverage: bool = False,
    budget: int = 64,
    kind: str | None = None,
    require_formal: bool = False,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
) -> _Record:
    """Export a new counterexample or check it against the independent input."""
    if (out is None) == (check is None):
        raise ValueError("provide exactly one output or check directory")
    if require_coverage and coverage is None:
        raise ValueError("--require-coverage needs --coverage")
    if out is not None and (Path(out).exists() or Path(out).is_symlink()):
        raise ValueError("counterexample requires a new output directory")
    if check is not None and Path(recording).resolve().is_relative_to(
        Path(check).resolve()
    ):
        raise ValueError("check requires an independent original recording")
    if (
        check is not None
        and coverage is not None
        and Path(coverage).resolve().is_relative_to(Path(check).resolve())
    ):
        raise ValueError("check requires an independent coverage plan")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        report = _build(
            Path(recording),
            work,
            model,
            coverage,
            budget,
            kind,
            require_formal,
            antt,
            rattle,
        )
        if check is not None:
            _compare(work, Path(check))
        elif out is not None:
            _export_tree(work, Path(out))
        return report


def register_counterexample(commands: Any) -> None:
    parser = commands.add_parser(
        "counterexample", help="Find or replay a single-field history violation"
    )
    parser.add_argument("recording", type=Path)
    parser.add_argument("--model", choices=_MODELS, required=True)
    parser.add_argument("--kind", help="Search for this exact first violation")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument(
        "--out", type=Path, help="Export a new bundle and offline HTML view"
    )
    output.add_argument(
        "--check", type=Path, help="Rebuild and compare an existing bundle"
    )
    parser.add_argument(
        "--budget", type=int, default=64, help="Maximum candidate replays, 1 to 128"
    )
    parser.add_argument(
        "--coverage", type=Path, help="Keep this independent scheduler plan fixed"
    )
    parser.add_argument("--require-coverage", action="store_true")
    parser.add_argument(
        "--require-formal", action="store_true", help="Run both trusted checkers"
    )
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--json", action="store_true")


def run_counterexample(args: argparse.Namespace) -> int:
    report = counterexample(
        args.recording,
        model=args.model,
        out=args.out,
        check=args.check,
        coverage=args.coverage,
        require_coverage=args.require_coverage,
        budget=args.budget,
        kind=args.kind,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        finding = report["finding"]
        summary = (
            f"{finding['kind']} at line {finding['line']}, step {finding['step']}"
            if finding
            else "no eligible violation found"
        )
        label = "Rechecked" if args.check is not None else "Exported"
        tools = "AnTT + Rattle" if report["full_check"] else "Python replay only"
        print(f"{label} {report['mode']} · {summary} · {tools}")
        print((args.check or args.out) / "index.html")
    return 0 if report["found"] else 1
