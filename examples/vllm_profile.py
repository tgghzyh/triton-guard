"""Time cumulative, one-token vLLM engine outputs in three capture modes."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from statistics import median

from vllm_generate import LENGTHS, case_prompts

from triton_guard import capture_vllm, capture_vllm_llm, check_continuity, read_events
from triton_guard.vllm import _offline_runner

MODES = ("baseline", "metadata", "full")
NEW_TOKENS = 12


def stream(engine, prompts, params, clock=time.perf_counter_ns):
    """Drive the engine directly. Offline LLM.generate can force final-only output."""
    for name in ("has_unfinished_requests", "add_request", "step"):
        if not callable(getattr(engine, name, None)):
            raise RuntimeError(f"unsupported in-process engine, missing {name}")
    if engine.has_unfinished_requests():
        raise RuntimeError("profiling needs an idle engine")
    tokens = {}
    stamps = {}
    finished = set()
    for i, prompt in enumerate(prompts):
        key = f"r{i}"
        tokens[key] = []
        stamps[key] = [clock()]
        engine.add_request(key, prompt, params)

    steps = 0
    while engine.has_unfinished_requests():
        steps += 1
        if steps > 256 * len(prompts):
            raise RuntimeError("engine stalled without completing requests")
        outputs = engine.step()
        now = clock()  # One timestamp for every output delivered by this step.
        seen = set()
        for output in outputs:
            key = getattr(output, "request_id", None)
            if key not in tokens or key in finished or key in seen:
                raise RuntimeError("unexpected or repeated request in engine step")
            seen.add(key)
            items = getattr(output, "outputs", ())
            if (
                len(items) != 1
                or not hasattr(items[0], "token_ids")
                or not hasattr(output, "finished")
            ):
                raise RuntimeError("expected one completion per request output")
            ids = list(items[0].token_ids)
            if not ids and not tokens[key] and not output.finished:
                continue  # A partial prefill has not produced a first token.
            if len(ids) > NEW_TOKENS or ids[:-1] != tokens[key] or not ids:
                raise RuntimeError("expected one new token per cumulative output")
            tokens[key] = ids
            stamps[key].append(now)
            if output.finished:
                finished.add(key)
    if finished != tokens.keys() or any(
        len(ids) != NEW_TOKENS for ids in tokens.values()
    ):
        raise RuntimeError("missing or incomplete engine outputs")
    return tokens, stamps


def _require_coverage(kind, expected, captured, fewest_batches):
    # Runner IDs may differ from output IDs. Each request needs at least
    # one attention batch per generated token in this driver.
    if captured != expected or fewest_batches < NEW_TOKENS:
        raise RuntimeError(
            f"incomplete {kind} capture for {captured}/{expected} requests, "
            f"minimum batch count {fewest_batches} (expected at least {NEW_TOKENS})"
        )


def measure(llm, params, prompts, mode, path, cuda, *, prefix=False):
    snapshots = []
    scope = nullcontext()
    if mode == "metadata":

        def collect(**fields):
            snapshots.append(fields)

        scope = capture_vllm(_offline_runner(llm), collect)
    elif mode == "full":
        scope = capture_vllm_llm(llm, path)
    elif mode != "baseline":
        raise ValueError("unknown profiling mode")
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    with scope:
        tokens, stamps = stream(llm.llm_engine, prompts, params)
    cuda.synchronize()
    elapsed = time.perf_counter_ns() - start
    peak = cuda.max_memory_allocated()
    if mode == "metadata":
        batches = Counter(r for batch in snapshots for r in batch["request_ids"])
        _require_coverage(
            "in-memory", len(prompts), len(batches), min(batches.values(), default=0)
        )
    if mode == "full":
        check = check_continuity(read_events(path))
        check.require_ok()
        _require_coverage(
            "file",
            len(prompts),
            check.summary["requests"],
            check.summary["min_request_batches"],
        )
        if (
            prefix
            and check.summary["shared_cached_pages"] * check.summary["block_size"] < 64
        ):
            raise RuntimeError("expected a shared cached prefix of at least 64 tokens")
    return tokens, {
        "mode": mode,
        "elapsed_ms": elapsed / 1e6,
        "peak_allocated_bytes": peak,
        "requests": [
            {
                "ttft_ms": (ts[1] - ts[0]) / 1e6,
                "itl_ms": [
                    (b - a) / 1e6 for a, b in zip(ts[1:-1], ts[2:], strict=True)
                ],
            }
            for ts in stamps.values()
        ],
    }


def summarize(samples, count):
    requests = [req for sample in samples for req in sample["requests"]]
    elapsed_ms = sum(s["elapsed_ms"] for s in samples)
    return {
        "median_ttft_ms": median(r["ttft_ms"] for r in requests),
        "median_itl_ms": median(gap for r in requests for gap in r["itl_ms"]),
        "output_tokens_per_s": 1000 * count * len(samples) / elapsed_ms,
        "peak_allocated_bytes": max(s["peak_allocated_bytes"] for s in samples),
    }


def profile(llm, params, case, folder, rounds, cuda):
    prompts = case_prompts(case)
    if case == "prefix":
        stream(llm.llm_engine, prompts, params)  # Prime before the reference.
    reference = None
    samples = []
    for i in range(rounds + 1):
        # Round zero warms up every path. Rotate the timed order by one per round.
        offset = max(0, i - 1) % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            path = folder / f"full-{i}.jsonl"
            tokens, sample = measure(
                llm, params, prompts, mode, path, cuda, prefix=case == "prefix"
            )
            if reference is None:
                reference = tokens
            elif tokens != reference:
                raise RuntimeError(f"generated tokens differ in round {i}, mode {mode}")
            if i:
                samples.append(dict(round=i, **sample))
    count = len(prompts) * NEW_TOKENS
    return {
        "case": case,
        "rounds": rounds,
        "identical_tokens": True,
        "generated_tokens_per_call": count,
        "summary": {
            mode: summarize([s for s in samples if s["mode"] == mode], count)
            for mode in MODES
        },
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local full-attention model")
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--case", choices=("short", *LENGTHS), default="short")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    args = parser.parse_args()
    if not args.model.is_dir() or args.rounds < 1:
        parser.error("supply a local model directory and a positive round count")
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("--out must name a new directory under an existing parent")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import vllm
    from vllm.sampling_params import RequestOutputKind

    if torch.cuda.device_count() != 1:
        parser.error("select one available GPU with CUDA_VISIBLE_DEVICES")
    args.out.mkdir(mode=0o700)
    llm = vllm.LLM(
        model=str(args.model.resolve()),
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
    params = vllm.SamplingParams(
        temperature=0.0,
        max_tokens=NEW_TOKENS,
        ignore_eos=True,
        output_kind=RequestOutputKind.CUMULATIVE,
    )
    report = profile(llm, params, args.case, args.out, args.rounds, torch.cuda)
    report.update(
        dtype=args.dtype,
        gpu=torch.cuda.get_device_name(),
        vllm=vllm.__version__,
        torch=str(torch.__version__),
    )
    (args.out / "profile.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
