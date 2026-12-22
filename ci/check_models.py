"""Check bundled traces against independently declared outcomes, with real tools."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triton_guard import check_proof, prove_trace  # noqa: E402

CASES = (
    ("prefix", "prefix-model", "ok"),
    ("prefix", "prefix-model-bad", "prefix_overwrite"),
    ("prefix", "prefix-overwrite", "prefix_overwrite"),
    ("prefix", "page-changed", "page_changed"),
    ("ownership", "ownership-model", "ok"),
    ("ownership", "ownership-model-fault", "copy_mismatch"),
    ("ownership", "lifetime", "stale_write"),
    ("tickets", "tickets", "ok"),
    ("tickets", "tickets-duplicate", "duplicate_complete"),
    ("tickets", "tickets-reuse", "pending_write"),
    ("speculation", "speculation-model", "ok"),
    ("speculation", "speculation-model-path", "path"),
    ("speculation", "rollback", "stale_source"),
)

CUDA_CASES = (
    ("ownership", "cow-clean", "ok", "cow"),
    ("ownership", "cow-short", "copy_mismatch", "cow"),
    ("prefix", "vllm-clean", "ok", "prefix-clean"),
    ("prefix", "vllm-negative", "prefix_overwrite", "prefix-negative"),
    ("speculation", "sglang-source-7", "stale_source", "sglang"),
    ("speculation", "sglang-source-8", "ok", "sglang"),
)


def examples(all_captures):
    yield (
        "scatter",
        ROOT / "examples/scatter.jsonl",
        "ok",
        ROOT / "examples/plans/scatter.jsonl",
    )
    for model, label, kind in CASES:
        yield model, ROOT / "examples" / (label + ".jsonl"), kind, None
    for model, label, kind, plan in CUDA_CASES:
        yield (
            model,
            ROOT / "docs/results/cuda-history" / (label + ".jsonl"),
            kind,
            ROOT / "examples/plans" / (plan + ".jsonl"),
        )
    for workload in ("short", "boundary"):
        directory = ROOT / "docs/results" / ("vllm-" + workload)
        for i in range(10 if all_captures else 1):
            yield "prefix", directory / f"capture-{i}.jsonl", "ok", None


def check(all_captures, require_formal):
    antt = os.getenv("ANTT_BIN")
    rattle = os.getenv("RATTLE_BIN")
    if not antt or (require_formal and not rattle):
        raise SystemExit("set ANTT_BIN and, for full verification, RATTLE_BIN")
    for model, recording, expected, plan in examples(all_captures):
        with TemporaryDirectory() as tmp:
            proof = Path(tmp) / "proof"
            generated = prove_trace(recording, proof, model=model, coverage=plan)
            if generated.kind != expected:
                raise RuntimeError(f"{recording} expected {expected}, got {generated}")
            result = check_proof(
                proof,
                model=model,
                against=recording,
                expect=expected,
                antt=antt,
                rattle=rattle,
                require_formal=require_formal,
                coverage=plan,
                require_coverage=plan is not None,
            )
            if (
                not result.ok
                or result.antt != "passed"
                or result.full_check != bool(rattle)
                or bool(generated.coverage_sha256) != (plan is not None)
            ):
                raise RuntimeError(f"{recording} failed verification: {result}")
            print(
                json.dumps(
                    dict(
                        recording=recording.relative_to(ROOT).as_posix(),
                        **result.as_dict(),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-captures", action="store_true", help="Include all 20 A10 captures"
    )
    parser.add_argument(
        "--require-formal",
        action="store_true",
        help="Require both AnTT and the Rattle driver",
    )
    args = parser.parse_args()
    check(args.all_captures, args.require_formal)
