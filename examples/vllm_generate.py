"""Compare in-process vLLM generation with and without cache capture."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from triton_guard import capture_vllm_llm, inspect_trace

PROMPTS = [
    "The best way to learn linear algebra is",
    "In a forest by the sea there was a small house with",
    "If a triangle has sides of length 3, 4 and 5 then",
    "A simple Python function for reversing a list is",
]


def compare(llm, params, folder, pairs, sync):
    def generate():
        outputs = llm.generate(PROMPTS, params, use_tqdm=False)
        if len(outputs) != len(PROMPTS) or any(
            len(item.outputs) != 1 or not item.outputs[0].token_ids for item in outputs
        ):
            raise RuntimeError("expected one nonempty response per prompt")
        return [list(item.outputs[0].token_ids) for item in outputs]

    reference = generate()  # Untimed warm-up.
    samples = []
    for index in range(pairs):
        trace = folder / f"capture-{index}.jsonl"
        sample = {}
        # Alternate order to reduce systematic warm-cache bias.
        for capture in (False, True) if index % 2 == 0 else (True, False):
            sync()
            start = time.perf_counter_ns()
            if capture:
                with capture_vllm_llm(llm, trace):
                    tokens = generate()
            else:
                tokens = generate()
            sync()
            sample["capture_ms" if capture else "baseline_ms"] = (
                time.perf_counter_ns() - start
            ) / 1e6
            if tokens != reference:
                raise RuntimeError(
                    f"generated tokens differ in pair {index}, capture={capture}"
                )
        inspection = inspect_trace(trace)
        inspection.result.require_ok()
        if inspection.summary["requests"] != len(PROMPTS):
            raise RuntimeError("capture did not cover every request")
        sample["records"] = inspection.summary["records"]
        sample["slots"] = inspection.summary["slots"]
        sample["bytes"] = trace.stat().st_size
        samples.append(sample)
    return {
        "requests_per_call": len(PROMPTS),
        "generated_tokens_per_call": sum(map(len, reference)),
        "identical_tokens": True,
        "pairs": samples,
        "median_paired_overhead_pct": statistics.median(
            100 * (s["capture_ms"] / s["baseline_ms"] - 1) for s in samples
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local full-attention model")
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    if not args.model.is_dir() or args.pairs < 1:
        parser.error("supply a local model directory and a positive pair count")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import vllm

    if torch.cuda.device_count() != 1:
        parser.error("select one available GPU with CUDA_VISIBLE_DEVICES")
    args.out.mkdir(mode=0o700)
    llm = vllm.LLM(
        model=str(args.model.resolve()),
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=128,
        max_num_seqs=len(PROMPTS),
        max_num_batched_tokens=128,
        tensor_parallel_size=1,
        dtype="float16",
        seed=7,
        gpu_memory_utilization=0.15,
        kv_cache_memory_bytes=64 * 1024 * 1024,
    )
    params = vllm.SamplingParams(temperature=0.0, max_tokens=12, ignore_eos=True)
    results = compare(llm, params, args.out, args.pairs, torch.cuda.synchronize)
    results.update(
        gpu=torch.cuda.get_device_name(),
        vllm=vllm.__version__,
        torch=str(torch.__version__),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    (args.out / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"All {args.pairs} pairs matched. Median capture overhead {results['median_paired_overhead_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
