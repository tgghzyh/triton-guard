"""Command line checks and reproducible regression cases."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import asdict
from importlib import resources
from pathlib import Path
from typing import Any

from . import __version__
from .attention import register_attention, run_attention
from .certificates import export_certificates
from .collectives import register_collectives, run_collectives
from .compat import register_compat, run_compat
from .continuity import check_continuity
from .counterexample import register_counterexample, run_counterexample
from .diagnose import register_diagnose, run_diagnose
from .distributed_kv import register_distributed_kv, run_distributed_kv
from .gpu_examples import register_gpu_examples, run_gpu_example
from .inspection import TRACE_CHECKERS, inspect_trace
from .layout import check_layout
from .layout_proof import verify_layout
from .memory import register_memory, run_memory
from .multinode import register_multinode, run_multinode
from .numerics import register_numerics, run_numerics
from .paged import check_paged_kv
from .perf import compare_performance
from .progress import register_progress, run_progress
from .proof import export_proof, verify_proof
from .proof_suite import MODELS, check_proof, prove_trace
from .quantization import register_quantization, run_quantization
from .recovery import register_recovery, run_recovery
from .repro import minimize
from .run import audit_run
from .schedule import register_schedule, run_schedule
from .sglang_capture import register_sglang_capture, run_sglang_capture
from .sglang_service import register_service, run_service
from .spec_decode import register_spec_decode, run_spec_decode
from .speculative import check_speculative
from .tools import register_tools, run_tools, verified_tools
from .trace import read_events
from .trace import unique_fields as _unique_fields
from .verification import formal_tools, verify_trace
from .verify import verify_bundle
from .vllm_scatter import register_vllm_scatter, run_vllm_scatter

_SAMPLES = {
    "prefix": "prefix-model",
    "prefix-overwrite": "prefix-model-bad",
    "ownership": "ownership-model",
    "copy-mismatch": "ownership-model-fault",
    "speculation": "speculation-model",
    "spec-decode": "spec-decode",
    "invalid-path": "speculation-model-path",
    "stale-source": "rollback",
    "scatter": "scatter",
    "tickets": "tickets",
    "duplicate-complete": "tickets-duplicate",
    "pending-write": "tickets-reuse",
}


def _cases() -> list[dict[str, Any]]:
    path = resources.files("triton_guard").joinpath("cases.json")
    records: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return records


def _demo(args: argparse.Namespace) -> int:
    results = []
    for case in _cases():
        if args.case and args.case != case["id"]:
            continue
        before = check_layout(**case["before"])
        after = check_layout(**case["after"])
        passed = before.kind == case["expected"] and after.ok
        results.append(
            {
                **case,
                "observed_before": before.as_dict(),
                "observed_after": after.as_dict(),
                "passed": passed,
            }
        )
        if not args.json:
            print(f"{case['id']}  {case['title']}")
            print(f"  before  {before}")
            print(f"  after   {after}")
            if args.case:
                print(f"  {case['note']}\n  {case['url']}")
    if not results:
        raise ValueError("unknown case, run 'triton-guard demo' to list IDs")
    count = sum(r["passed"] for r in results)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"\n{count}/{len(results)} model pairs matched expectations.")
    return int(count != len(results))


def _check(params: dict[str, Any], as_json: bool) -> int:
    rattle = params.pop("rattle", None)
    result = (
        check_layout(**params)
        if rattle is None
        else verify_layout(**params, rattle=rattle)
    )
    if as_json:
        data = result.as_dict()
        if rattle is not None:
            data["rattle"] = "passed"
        print(json.dumps(data))
    else:
        print(result)
        if rattle is not None:
            print("Rattle replay matched the layout finding.")
        bounds = "inside" if result.all_in_bounds else "outside"
        print(f"Exact offsets: {bounds} the {result.storage}-element storage")
        if not result.product_fits:
            print(
                f"Maximum rows for this i{result.bits} product: {result.max_safe_rows}"
            )
        if result.kind in ("layout", "bounds"):
            print("Check the physical row stride in elements, including padding.")
        elif result.kind == "overflow":
            print("Check the index width before the row multiplication.")
    return int(not result.ok)


def _records(path: str) -> Iterator[dict[str, Any]]:
    source = sys.stdin if path == "-" else Path(path).open(encoding="utf-8")
    line_no = 0
    try:
        for line_no, line in enumerate(source, 1):
            try:
                record = json.loads(line, object_pairs_hook=_unique_fields)
                if not isinstance(record, dict):
                    raise ValueError("expected one JSON object per line")
                name = record.get("name", str(line_no))
                if not isinstance(name, str):
                    raise ValueError("name must be a string")
                record["name"] = name
            except (TypeError, ValueError) as exc:
                raise ValueError(f"line {line_no}: {exc}") from exc
            yield record
    finally:
        if source is not sys.stdin:
            source.close()
    if not line_no:
        raise ValueError("no checks supplied")


def _batch(path: str, checker: Callable[..., Any]) -> int:
    status = 0
    for line_no, record in enumerate(_records(path), 1):
        name = record.pop("name")
        try:
            report = checker(**record)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line {line_no}: {exc}") from exc
        print(json.dumps({"line": line_no, "name": name, **report.as_dict()}))
        status |= int(not report.ok)
    return status


def _perf(args: argparse.Namespace) -> int:
    reports = []
    for path in (args.baseline, args.candidate):
        try:
            reports.append(
                json.loads(
                    path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
                )
            )
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
    result = compare_performance(
        reports[0], reports[1], max_regression_pct=args.max_regression_pct
    )
    print(json.dumps(result.as_dict(), allow_nan=False) if args.json else result)
    return int(not result.ok)


def _trace(args: argparse.Namespace) -> int:
    if args.command == "inspect":
        inspection = inspect_trace(args.path)
        print(json.dumps(inspection.as_dict()) if args.json else inspection)
        result = inspection.result
    else:
        result = TRACE_CHECKERS[args.command](read_events(args.path))
        print(json.dumps(result.as_dict()) if args.json else result)
    return 2 if result.kind == "incomplete" else int(not result.ok)


def _example_run(name: str) -> Path:
    package = Path(__file__).resolve().parent
    if package.parent.name == "src" and not (package / "_runs").exists():
        return package.parent.parent / "docs" / "results" / f"vllm-{name}"
    return package / "_runs" / name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="triton-guard",
        description="Check inference kernel layouts, KV writes, speculative copies and performance.",
    )
    parser.add_argument(
        "--version", action="version", version="%(prog)s " + __version__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    register_compat(commands)
    register_diagnose(commands)
    register_distributed_kv(commands)
    register_numerics(commands)
    register_spec_decode(commands)
    register_memory(commands)
    register_quantization(commands)
    register_progress(commands)
    register_recovery(commands)
    register_attention(commands)
    register_schedule(commands)
    register_tools(commands)
    register_gpu_examples(commands)
    register_vllm_scatter(commands)
    register_multinode(commands)
    register_service(commands)
    register_sglang_capture(commands)
    register_collectives(commands)
    register_counterexample(commands)
    demo = commands.add_parser("demo", help="Replay reduced SGLang and vLLM cases")
    demo.add_argument("case", nargs="?", help="One case ID, e.g. sglang-51164")
    demo.add_argument("--json", action="store_true")
    reduce = commands.add_parser(
        "minimize", help="Export a smaller, standalone CPU test for a failing trace"
    )
    reduce.add_argument(
        "path",
        nargs="?",
        help="Batch, lifetime or rollback JSON Lines, - for stdin, omit for a demo",
    )
    reduce.add_argument("--out", required=True, help="New directory for the test")
    reduce.add_argument(
        "--continuity",
        action="store_true",
        help="Check append-only batches across steps, or omit the path for a prefix overwrite demo",
    )
    reduce.add_argument(
        "--budget",
        type=int,
        default=256,
        help="Max trial replays of a history (default 256)",
    )
    reduce.add_argument("--json", action="store_true")
    verify = commands.add_parser(
        "verify", help="Recheck a reduced trace with the installed package only"
    )
    verify.add_argument(
        "directory", type=Path, help="Directory containing report.json and trace.jsonl"
    )
    verify.add_argument("--json", action="store_true")
    audit = commands.add_parser(
        "audit-run",
        help="Check a paired generation report against its captured batches",
    )
    origin = audit.add_mutually_exclusive_group(required=True)
    origin.add_argument(
        "directory",
        type=Path,
        nargs="?",
        help="Directory with results.json and capture-*.jsonl",
    )
    origin.add_argument(
        "--example",
        choices=("short", "boundary"),
        help="Check an included vLLM GPU recording on a CPU",
    )
    audit.add_argument("--json", action="store_true")
    check = commands.add_parser("check", help="Check a single view, in elements")
    for field, label in (
        ("rows", "Number of live rows"),
        ("cols", "Contiguous live elements in one row"),
        ("stride", "Elements between physical row starts"),
        ("kernel-stride", "Row pitch used in the kernel"),
    ):
        check.add_argument("--" + field, required=True, type=int, help=label)
    check.add_argument(
        "--bits",
        default=32,
        choices=(32, 64),
        type=int,
        help="Signed width of the row product only (default 32)",
    )
    check.add_argument(
        "--storage", type=int, help="Elements available from the view origin"
    )
    replay = check.add_mutually_exclusive_group()
    replay.add_argument(
        "--installed-rattle",
        action="store_true",
        help="Replay with the installed Rattle driver",
    )
    replay.add_argument(
        "--rattle",
        type=Path,
        help="Replay with a trusted Rattle driver at this absolute path",
    )
    check.add_argument("--json", action="store_true")
    checks: dict[str, tuple[Callable[..., Any], str]] = {
        "batch": (check_layout, "Check row layouts"),
        "paged": (
            check_paged_kv,
            "Check KV writes against block tables and cached prefixes",
        ),
        "speculative": (
            check_speculative,
            "Check accepted tree paths and state copy sources",
        ),
    }
    for command, (_, help_text) in checks.items():
        batch = commands.add_parser(command, help=help_text)
        batch.add_argument("path", help="JSON Lines file or - for standard input")
    cert = commands.add_parser(
        "certify", help="Generate AnTT proof obligations for offline checking"
    )
    inputs = cert.add_mutually_exclusive_group()
    inputs.add_argument(
        "path",
        nargs="?",
        help="JSON Lines path or - for stdin. Defaults to all demo pairs.",
    )
    inputs.add_argument(
        "--bundle", type=Path, help="Reduced cache failure from minimize"
    )
    cert.add_argument("--out", type=Path, required=True, help="New output directory")
    proof = commands.add_parser(
        "verify-proof", help="Rebuild evidence and optionally run trusted proof tools"
    )
    proof.add_argument("directory", type=Path)
    proof.add_argument(
        "--against", type=Path, help="Repeat reduction on the original recording"
    )
    proof.add_argument(
        "--antt", type=Path, help="Absolute path to the trusted AnTT checker"
    )
    proof.add_argument(
        "--rattle", type=Path, help="Absolute path to the compiled Rattle replay driver"
    )
    proof.add_argument("--json", action="store_true")
    proof.add_argument(
        "--require-formal",
        action="store_true",
        help="Require the original recording, AnTT proofs and compiled Rattle decisions",
    )
    sample = commands.add_parser(
        "sample", help="Copy a bundled trace to a new JSONL file"
    )
    sample.add_argument("name", choices=tuple(_SAMPLES))
    sample.add_argument("--out", type=Path, required=True)
    prove = commands.add_parser(
        "prove",
        help="Export a trace certificate for a clean run or the first violation",
    )
    prove.add_argument("recording", type=Path)
    prove.add_argument("--model", choices=tuple(MODELS), required=True)
    prove.add_argument("--out", type=Path, required=True)
    prove.add_argument("--json", action="store_true")
    gate = commands.add_parser(
        "check-proof", help="Rebuild a trace certificate and check the expected outcome"
    )
    gate.add_argument("directory", type=Path)
    gate.add_argument(
        "--against",
        type=Path,
        required=True,
        help="Independent original JSONL recording",
    )
    gate.add_argument(
        "--model", choices=tuple(MODELS), help="Pin the model used for verification"
    )
    gate.add_argument(
        "--require-formal",
        action="store_true",
        help="Require both checkers, using the installed pair if paths are omitted",
    )
    direct = commands.add_parser(
        "verify-trace", help="Check a recording with AnTT and Rattle in one step"
    )
    direct.add_argument("recording", type=Path)
    direct.add_argument("--model", choices=tuple(MODELS), required=True)
    direct.add_argument("--out", type=Path, help="Keep the proof in a new directory")
    for command_parser in (gate, direct):
        command_parser.add_argument(
            "--expect", default="ok", help="Required outcome, default ok"
        )
        command_parser.add_argument(
            "--antt", type=Path, help="Absolute path to the trusted AnTT tool"
        )
        command_parser.add_argument(
            "--rattle",
            type=Path,
            help="Absolute path to the trusted Rattle replay driver",
        )
        command_parser.add_argument("--json", action="store_true")
        command_parser.add_argument(
            "--require-coverage",
            action="store_true",
            help="Fail without a coverage plan",
        )
    for command_parser in (prove, gate, direct):
        command_parser.add_argument(
            "--coverage", type=Path, help="Independent scheduler plan in JSON Lines"
        )
    perf = commands.add_parser(
        "perf", help="Compare paired inference measurements or CPU layout reports"
    )
    perf.add_argument("baseline", type=Path)
    perf.add_argument("candidate", type=Path)
    perf.add_argument(
        "--max-regression-pct",
        type=float,
        default=5.0,
        help="Allowed regression per metric in percent (default 5)",
    )
    perf.add_argument("--json", action="store_true")
    traces = {
        "continuity": "Check consecutive batches in an append-only trace with stable pages",
        "inspect": "Identify a cache trace, summarize it and explain the first finding",
        "rollback": "Check speculative state copies across verify rounds",
        "lifetime": "Check KV page ownership and delayed writes across steps",
        "replay": "Check a pseudonymous batch trace captured with TraceWriter",
    }
    for command, help_text in traces.items():
        trace = commands.add_parser(command, help=help_text)
        trace.add_argument("path", help="JSON Lines file or - for standard input")
        trace.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        with ExitStack() as stack:
            if args.command == "compatibility":
                return run_compat(args)
            if args.command == "diagnose":
                return run_diagnose(args)
            if args.command == "distributed-kv":
                return run_distributed_kv(args)
            if args.command == "spec-decode":
                return run_spec_decode(args)
            if args.command == "numerics":
                return run_numerics(args)
            if args.command == "memory":
                return run_memory(args)
            if args.command == "quantization":
                return run_quantization(args)
            if args.command == "progress":
                return run_progress(args)
            if args.command == "recovery":
                return run_recovery(args)
            if args.command == "attention":
                return run_attention(args)
            if args.command == "schedule":
                return run_schedule(args)
            if args.command == "replay-gpu":
                return run_gpu_example(args)
            if args.command == "capture-sglang-service":
                return run_sglang_capture(args)
            if args.command == "capture-vllm-scatter":
                return run_vllm_scatter(args)
            if args.command == "check-sglang-service":
                return run_service(args)
            if args.command == "multinode":
                return run_multinode(args)
            if args.command == "counterexample":
                return run_counterexample(args)
            if args.command == "collectives":
                return run_collectives(args)
            if args.command == "tools":
                return run_tools(args)
            if args.command == "verify-trace":
                result = verify_trace(
                    args.recording,
                    model=args.model,
                    out=args.out,
                    coverage=args.coverage,
                    require_coverage=args.require_coverage,
                    expect=args.expect,
                    antt=args.antt,
                    rattle=args.rattle,
                )
                print(json.dumps(result.as_dict()) if args.json else result)
                return int(not result.ok or not result.full_check)
            if args.command in ("check-proof", "verify-proof") and args.require_formal:
                if not args.against:
                    parser.error("--require-formal needs --against")
                try:
                    pair = stack.enter_context(formal_tools(args.antt, args.rattle))
                except (OSError, ValueError) as exc:
                    parser.error(f"--require-formal failed: {exc}")
                args.antt, args.rattle = pair.antt, pair.rattle
            if args.command == "check" and vars(args).pop("installed_rattle"):
                args.rattle = stack.enter_context(verified_tools()).rattle
            return _run(args, traces, checks)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


def _run(
    args: argparse.Namespace,
    traces: dict[str, str],
    checks: dict[str, tuple[Callable[..., Any], str]],
) -> int:
    if args.command == "demo":
        return _demo(args)
    if args.command == "sample":
        package = Path(__file__).resolve().parent
        filename = _SAMPLES[args.name] + ".jsonl"
        path = package / "_examples" / filename
        if not path.exists() and package.parent.name == "src":
            path = package.parent.parent / "examples" / filename
        data = path.read_bytes()
        with args.out.open("xb") as stream:
            stream.write(data)
        print(f"Wrote {args.name} to {args.out}")
        return 0
    if args.command == "prove":
        evidence = prove_trace(
            args.recording, args.out, model=args.model, coverage=args.coverage
        )
        print(
            json.dumps(asdict(evidence))
            if args.json
            else f"{evidence.model}  {evidence.kind}  {evidence.detail}\n"
            f"{evidence.decisions} ordered decisions and {evidence.claims} claims exported to {args.out}. Checks pending."
        )
        return 0
    if args.command == "check-proof":
        verified = check_proof(
            args.directory,
            against=args.against,
            model=args.model,
            expect=args.expect,
            antt=args.antt,
            rattle=args.rattle,
            require_formal=args.require_formal,
            coverage=args.coverage,
            require_coverage=args.require_coverage,
        )
        print(json.dumps(verified.as_dict()) if args.json else verified)
        return int(not verified.ok)
    if args.command == "verify-proof":
        proof_result = verify_proof(
            args.directory, antt=args.antt, rattle=args.rattle, against=args.against
        )
        print(json.dumps(proof_result.as_dict()) if args.json else proof_result)
        return int(
            not (proof_result.full_check if args.require_formal else proof_result.ok)
        )
    if args.command in ("continuity", "audit-run"):
        report = (
            check_continuity(read_events(args.path))
            if args.command == "continuity"
            else audit_run(
                _example_run(args.example) if args.example else args.directory
            )
        )
        print(json.dumps(report.as_dict(), allow_nan=False) if args.json else report)
        return 2 if report.kind == "incomplete" else int(not report.ok)
    if args.command == "verify":
        bundle = verify_bundle(args.directory)
        print(json.dumps(bundle.as_dict()) if args.json else bundle)
        return 2 if bundle.kind == "incomplete" else int(not bundle.ok)
    if args.command == "minimize":
        info = minimize(
            args.path, args.out, budget=args.budget, continuity=args.continuity
        )
        if args.json:
            print(json.dumps(info))
        else:
            print(
                f"{info['reduced']['kind']}  {info['events_before']} -> {info['events_after']} records"
            )
            if info["limit_reached"]:
                print(
                    "Trial budget exhausted. The exported trace still reproduces the failure."
                )
            print(f'Run python -B -S "{Path(args.out) / "test_repro.py"}"')
        return 0
    if args.command == "perf":
        return _perf(args)
    if args.command in traces:
        return _trace(args)
    if args.command in checks:
        return _batch(args.path, checks[args.command][0])
    if args.command == "certify":
        if args.bundle is not None:
            finding = export_proof(args.bundle, args.out)
            print(f"Wrote {finding} evidence to {args.out}. Formal checks pending.")
            return 0
        records = (
            list(_records(args.path))
            if args.path
            else [
                {"name": f"{case['id']} {stage}", **case[stage]}
                for case in _cases()
                for stage in ("before", "after")
            ]
        )
        count = export_certificates(records, args.out)
        print(f"Wrote obligations for {count} views to {args.out}.")
        print("Verification pending. Run antt check --no-cache on the src directory.")
        return 0
    params = vars(args).copy()
    del params["command"]
    as_json = params.pop("json")
    return _check(params, as_json)


if __name__ == "__main__":
    sys.exit(main())
