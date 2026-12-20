"""Round-trip real transformer KV tensors through a paged test buffer.

The model performs attention with its regular cache. This driver controls
the prefill scatter and optional corruption before one cached continuation.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers import __version__ as transformers_version

from triton_guard import TraceWriter, check_writes, read_events, replay

PROMPTS = (
    "A compiler translates program source code into instructions. The next step is to",
    "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is",
    "Write a Python function that returns the sum of its two arguments. def add(a, b):\n    return",
    "In the ocean a blue whale can travel thousands of miles. A group of whales is called a",
)
PAGE = 16


def plan(batch, length, device):
    # Interleave requests across blocks, with physical block zero reserved.
    columns = (length + PAGE - 1) // PAGE
    blocks = torch.arange(1, batch * columns + 1, dtype=torch.int32, device=device)
    table = blocks.reshape(columns, batch).T.flip(0).contiguous()
    positions = torch.arange(length, device=device)
    slots = table[:, positions // PAGE].long() * PAGE + positions % PAGE
    return table, slots


def paged_copy(cache, table, slots, blocks):
    """Scatter each layer by slot and gather it independently, page by page."""
    restored = DynamicCache()
    batch, length = slots.shape
    errors = 0
    for index, layer in enumerate(cache.layers):
        tensors = []
        for tensor in (layer.keys, layer.values):
            if tensor.ndim != 4 or tensor.shape[::2] != (batch, length):
                raise ValueError(
                    "expected full-attention [batch, heads, tokens, width] KV"
                )
            rows = tensor.transpose(1, 2).contiguous()
            tail = rows.shape[2:]
            buffer = rows.new_zeros((blocks, PAGE, *tail))
            buffer.flatten(0, 1).index_copy_(0, slots.flatten(), rows.flatten(0, 1))
            result = buffer[table.long()].flatten(1, 2)[:, :length].contiguous()
            errors += check_writes(result, rows, active=length).live_errors
            tensors.append(result.transpose(1, 2).contiguous())
        restored.update(*tensors, index)
    return restored, errors


def record(output, table, slots, blocks):
    batch, length = slots.shape
    with TraceWriter(output) as writer:
        result = writer.capture(
            step=0,
            request_ids=[str(i) for i in range(batch)],
            block_table=table.tolist(),
            lengths=[length] * batch,
            prefix_lengths=[0] * batch,
            block_size=PAGE,
            num_blocks=blocks,
            slot_mapping=slots.flatten().tolist(),
        )
    recorded = replay(read_events(output))
    if recorded.ok != result.ok or (not result.ok and recorded != result):
        raise RuntimeError("the recorded diagnostic changed on replay")
    return result


def experiment(model, tokenizer, batch, length, folder, vllm_source):
    device = model.device
    ids = [
        tokenizer.encode((s + " ") * 8, add_special_tokens=False)[-length:]
        for s in PROMPTS[:batch]
    ]
    tokens = torch.tensor(ids, device=device)
    prefill = model(input_ids=tokens, use_cache=True)
    cache_arg = (
        "cache"
        if "cache" in inspect.signature(model.forward).parameters
        else "past_key_values"
    )
    cache = getattr(prefill, cache_arg)
    next_input = prefill.logits[:, -1:].argmax(-1)
    table, slots = plan(batch, length, device)
    blocks = 2 + table.numel()  # Reserved block zero and one extra free page.
    if vllm_source is not None:
        from vllm_slots import map_slots

        observed, mapping = map_slots(table, length, PAGE, vllm_source)
        if not torch.equal(table, observed) or not torch.equal(slots, mapping):
            raise RuntimeError(
                "the vLLM table or slot mapping differs from the reference"
            )
        table, slots = observed, mapping
    if slots.unique().numel() != slots.numel():
        raise RuntimeError("unexpected duplicate slots")

    def continuation(state):
        output = model(input_ids=next_input, use_cache=True, **{cache_arg: state})
        logits = output.logits[:, -1].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits")
        return logits

    variants = []
    # Redirect one write of request 0 to a free page, leaving its intended
    # destination zeroed. All other requests are controls.
    middle = slots.clone()
    middle[0, length // 2] = (blocks - 1) * PAGE + (length // 2) % PAGE
    single = slots.clone()
    single[0, -1] = (blocks - 1) * PAGE + (length - 1) % PAGE
    for name, target in (
        ("clean", slots),
        ("middle", middle),
        ("single", single),
        ("swapped", slots.roll(1, 0)),
    ):
        injected = name != "clean"
        path = folder / f"b{batch}-n{length}-{name}.jsonl"
        verdict = record(path, table, target, blocks)
        if verdict.kind != ("slot" if injected else "ok"):
            raise RuntimeError(f"unexpected {name} verdict {verdict}")
        if injected:
            token = {"middle": length // 2, "single": length - 1, "swapped": 0}[name]
            expected = int(table[0, token // PAGE]) * PAGE + token % PAGE
            actual = int(target[0, token])
            first = verdict.result
            if (verdict.request, first.token, first.expected, first.actual) != (
                "r0",
                token,
                expected,
                actual,
            ):
                raise RuntimeError(f"first finding differs from {name} injection")
        # Deliberately execute the diagnosed plan inside this isolated buffer.
        state, errors = paged_copy(cache, table, target, blocks)
        if bool(errors) != injected:
            raise RuntimeError("unexpected KV comparison")
        variants.append((name, verdict, errors, continuation(state)))
    baseline = continuation(cache)
    results = {}
    for name, verdict, errors, logits in variants:
        delta = float((logits - baseline).abs().max())
        changed = int((logits.argmax(-1) != baseline.argmax(-1)).sum())
        if name == "clean":
            torch.testing.assert_close(logits, baseline, rtol=0, atol=0)
        elif name in ("single", "middle"):
            torch.testing.assert_close(logits[1:], baseline[1:], rtol=0, atol=0)
        if name != "clean" and delta == 0:
            raise RuntimeError("the injected error did not change continuation logits")
        results[name] = dict(
            kind=verdict.kind,
            expected=verdict.result.expected,
            actual=verdict.result.actual,
            kv_mismatches=errors,
            max_abs_logit_delta=delta,
            changed_greedy_tokens=changed,
        )
    return dict(batch=batch, tokens_per_request=length, **results)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="Local full-attention model directory")
    p.add_argument(
        "--out", type=Path, required=True, help="New directory for traces and results"
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--vllm-source", type=Path, help="Pinned vLLM v1/worker/gpu directory"
    )
    args = p.parse_args()
    if args.vllm_source is not None:
        if (os.environ.get("TRITON_INTERPRET") == "1") != (args.device == "cpu"):
            p.error("use TRITON_INTERPRET=1 only for the vLLM CPU experiment")
    args.out.mkdir(mode=0o700)
    device = args.device
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    results = [
        experiment(model, tokenizer, batch, length, args.out, args.vllm_source)
        for batch in (2, 4)
        for length in (15, 16, 17, 33)
    ]
    report = dict(
        architecture=type(model).__name__,
        layers=model.config.num_hidden_layers,
        dtype="float32",
        device=device,
        planner="vllm" if args.vllm_source else "torch",
        block_size=PAGE,
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            transformers=transformers_version,
        ),
        results=results,
        passed=True,
    )
    if args.vllm_source is not None:
        import triton

        report["versions"]["triton"] = triton.__version__
        report["versions"]["vllm_source"] = "96ffb1458167c439633d63d7b8b1f4cb39029997"
    if device == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    (args.out / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    for mode in ("clean", "middle", "single", "swapped"):
        print(
            mode,
            sum(item[mode]["changed_greedy_tokens"] for item in results),
            "changed of",
            sum(item["batch"] for item in results),
            "greedy tokens",
        )


if __name__ == "__main__":
    main()
