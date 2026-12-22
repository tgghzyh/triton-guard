"""Rebuild and verify shipped GPU captures without CUDA, a model or a checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .proof_suite import check_proof, prove_trace
from .sglang_service import LAYERS, verify_service
from .trace import unique_fields
from .verification import formal_tools

_SERVICE = {
    "sglang": "a2b2f52032adc098ab5873415a27a5d93e38508ea5870074e803c660096db740",
    "sglang-reuse": "eef161e1177a7f3cb448173496a952b9aeade320f141c77ec1304f9ae6562f7f",
}
_SCATTER = {
    "vllm-fp16": ("ok", None, 2),
    "vllm-bf16": ("ok", None, 2),
    "triton-6-ok": ("ok", None, 3),
    "triton-6-wrong-address": ("wrong_address", 1, 3),
}


def _recordings() -> Path:
    package = Path(__file__).resolve().parent
    folder = package / "_gpu"
    if not folder.is_dir() and package.parent.name == "src":
        return package.parent.parent / "docs/results"
    return folder


def _scatter(
    name: str, work: Path, formal: bool, antt: Path | None, rattle: Path | None
) -> dict[str, Any]:
    folder = _recordings() / "scatter-gpu"
    manifest = json.loads(
        (folder / "manifest.json").read_bytes(), object_pairs_hook=unique_fields
    )
    rows = [row for row in manifest["cases"] if row["id"] == name]
    if len(rows) != 1 or manifest["model"] != "scatter":
        raise ValueError("missing or ambiguous GPU recording")
    row = rows[0]
    expected, step, launches = _SCATTER[name]
    if (row["expect"], row["step"], row["launches"]) != _SCATTER[name]:
        raise ValueError("unexpected scatter example outcome in manifest")
    for kind in ("trace", "plan"):
        filename = f"{kind}.jsonl"
        source = folder / name / filename
        data = source.read_bytes()
        if (
            row[kind] != f"{name}/{filename}"
            or hashlib.sha256(data).hexdigest() != row[f"{kind}_sha256"]
        ):
            raise ValueError(f"GPU sample digest mismatch for {name}/{filename}")
        (work / filename).write_bytes(data)
    trace, plan, proof = work / "trace.jsonl", work / "plan.jsonl", work / "proof"
    original = prove_trace(trace, proof, model="scatter", coverage=plan)
    with formal_tools(antt, rattle) if formal else nullcontext(None) as tools:
        result = check_proof(
            proof,
            against=trace,
            model="scatter",
            expect=expected,
            coverage=plan,
            require_coverage=True,
            require_formal=formal,
            antt=tools.antt if tools else None,
            rattle=tools.rattle if tools else None,
        )
    if (
        not result.ok
        or result.full_check != formal
        or original != result.report
        or original.step != step
        or original.events != launches
    ):
        raise ValueError(f"unexpected result for {name}: {result}")
    return result.as_dict()


def replay_gpu(
    name: str,
    *,
    require_formal: bool = False,
    all_layers: bool = False,
    antt: Path | None = None,
    rattle: Path | None = None,
) -> dict[str, Any]:
    """Replay a named observation with fixed plans and an independent expected result."""
    if name not in _SCATTER and name not in _SERVICE:
        raise ValueError("unknown GPU recording")
    if all_layers and name not in _SERVICE:
        raise ValueError("--all-layers applies only to SGLang service recordings")
    formal = require_formal or all_layers or antt is not None or rattle is not None
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        if name in _SCATTER:
            return {"example": name, **_scatter(name, work, formal, antt, rattle)}
        reuse = name == "sglang-reuse"
        source = _recordings() / "sglang-gpu"
        if reuse:
            source /= "reuse"
        for stem in ("requests", "baseline", "observed", "worker", "prefix-plan"):
            shutil.copyfile(source / f"{stem}.jsonl", work / f"{stem}.jsonl")
        digest = _SERVICE[name]
        verify_service(work, create=True, expected_sha256=digest, reuse=reuse)
        service = verify_service(
            work,
            reuse=reuse,
            expected_sha256=digest,
            require_formal=formal,
            all_layers=all_layers,
            antt=antt,
            rattle=rattle,
        )
        full = all(
            service["proofs"][key]["full_check"] for key in ("prefix", "ownership")
        )
        if all_layers:
            layers = service["layer_proofs"]
            full = (
                full
                and service["verified_layers"] == LAYERS
                and [row["layer"] for row in layers] == list(range(LAYERS))
                and all(row["full_check"] and row["ok"] for row in layers)
            )
        if full != formal or service["reused_allocations"] != (21 if reuse else 0):
            raise ValueError("incomplete service verification")
        return {"example": name, "full_check": full, **service}


def register_gpu_examples(commands: Any) -> None:
    p = commands.add_parser(
        "replay-gpu",
        help="Replay a bundled GPU recording on a CPU with no model or server",
    )
    p.add_argument("example", choices=(*_SERVICE, *_SCATTER))
    p.add_argument(
        "--all-layers",
        action="store_true",
        help="Require separate formal replay of each SGLang layer",
    )
    p.add_argument(
        "--require-formal", action="store_true", help="Require both Rattle and AnTT"
    )
    p.add_argument("--antt", type=Path)
    p.add_argument("--rattle", type=Path)
    p.add_argument("--json", action="store_true")


def run_gpu_example(args: argparse.Namespace) -> int:
    result = replay_gpu(
        args.example,
        require_formal=args.require_formal,
        all_layers=args.all_layers,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
        return 0
    mode = "AnTT + Rattle" if result["full_check"] else "Python only"
    if args.example in _SERVICE:
        print(
            f"PASS  {args.example}  {mode}  {result['forwards']} forwards, "
            f"{result['reused_allocations']} reused allocations"
        )
        if args.all_layers:
            print(f"Verified {result['verified_layers']} individual layers")
    elif result["kind"] == "ok":
        print(f"PASS  {args.example}  {mode}  {result['events']} launches")
    else:
        print(f"REPRODUCED  {result['kind']}  step {result['step']}  {mode}")
        print(result["detail"])
    return 0
