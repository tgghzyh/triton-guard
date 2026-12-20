"""Compare in-process vLLM generation with and without cache capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

from triton_guard import capture_vllm_llm, check_continuity, read_events

PROMPTS = [
    "The best way to learn linear algebra is",
    "In a forest by the sea there was a small house with",
    "If a triangle has sides of length 3, 4 and 5 then",
    "A simple Python function for reversing a list is",
]
LENGTHS = {
    "boundary": (63, 64, 65, 80),
    "mixed": (8, 31, 64, 111, 7, 63, 65, 93),
    "prefix": (72, 73, 74, 75),
}


def case_prompts(case):
    if case == "short":
        return PROMPTS
    prompts = []
    for i, length in enumerate(LENGTHS[case]):
        ids = [1000 + 100 * i + t for t in range(length)]
        if case == "prefix":
            ids[:64] = range(1000, 1064)
        prompts.append({"prompt_token_ids": ids})
    return prompts


def compare(llm, params, folder, pairs, sync, *, case="short", expected_tokens=None):
    prompts = case_prompts(case)
    metadata = {}

    def generate(*, warmup=False):
        outputs = llm.generate(prompts, params, use_tqdm=False)
        if len(outputs) != len(prompts) or any(
            len(item.outputs) != 1 or not item.outputs[0].token_ids for item in outputs
        ):
            raise RuntimeError("expected one nonempty response per prompt")
        if warmup:
            inputs = [getattr(item, "prompt_token_ids", None) for item in outputs]
            if all(ids is not None for ids in inputs):
                metadata["prompt_lengths"] = sorted(map(len, inputs))
            elif case != "short":
                metadata["prompt_lengths"] = sorted(LENGTHS[case])
        return [list(item.outputs[0].token_ids) for item in outputs]

    if case == "prefix":
        generate()  # Prime the shared prefix before the reference call.
    reference = generate(warmup=True)
    if expected_tokens is not None and any(
        len(ids) != expected_tokens for ids in reference
    ):
        raise RuntimeError(f"expected {expected_tokens} generated tokens per request")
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
        check = check_continuity(read_events(trace))
        check.require_ok()
        if check.summary["requests"] != len(prompts):
            raise RuntimeError("capture did not cover every request")
        if expected_tokens is not None:
            if check.summary["min_request_batches"] < expected_tokens:
                raise RuntimeError("capture missed one or more decoding steps")
            if "prompt_lengths" in metadata:
                ends = [n + expected_tokens - 1 for n in metadata["prompt_lengths"]]
                if check.summary["final_lengths"] != ends:
                    raise RuntimeError("capture ended at unexpected request lengths")
        if (
            case == "prefix"
            and check.summary["shared_cached_pages"] * check.summary["block_size"] < 64
        ):
            raise RuntimeError("expected a shared cached prefix of at least 64 tokens")
        for key in (
            "records",
            "slots",
            "first_prefix_lengths",
            "shared_cached_pages",
            "max_batch_rows",
        ):
            sample[key] = check.summary[key]
        sample["bytes"] = trace.stat().st_size
        sample["sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
        samples.append(sample)
    return {
        **metadata,
        "case": case,
        "requests_per_call": len(prompts),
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
    parser.add_argument("--case", choices=("short", *LENGTHS), default="short")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--block-size", type=int, choices=(16, 32, 64))
    args = parser.parse_args()
    if not args.model.is_dir() or args.pairs < 1:
        parser.error("supply a local model directory and a positive pair count")
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("--out must name a new directory under an existing parent")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import vllm

    if torch.cuda.device_count() != 1:
        parser.error("select one available GPU with CUDA_VISIBLE_DEVICES")
    args.out.mkdir(mode=0o700)
    config = dict(
        enforce_eager=True,
        enable_prefix_caching=args.case == "prefix",
        max_model_len=128,
        max_num_seqs=4,
        max_num_batched_tokens=128,
        tensor_parallel_size=1,
        dtype=args.dtype,
        seed=7,
        gpu_memory_utilization=0.15,
        kv_cache_memory_bytes=64 * 1024 * 1024,
    )
    if args.block_size is not None:
        config["block_size"] = args.block_size
    sampling = dict(temperature=0.0, max_tokens=12, ignore_eos=True)
    llm = vllm.LLM(model=str(args.model.resolve()), **config)
    params = vllm.SamplingParams(**sampling)
    results = compare(
        llm,
        params,
        args.out,
        args.pairs,
        torch.cuda.synchronize,
        case=args.case,
        expected_tokens=sampling["max_tokens"],
    )
    results.update(
        engine=config,
        sampling=sampling,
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
