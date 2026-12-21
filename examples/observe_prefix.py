"""Compare planned prefix writes with PyTorch or vLLM cache readbacks.

Use --out NEWDIR and optionally --device cuda. Supply both trusted
tool paths with --antt and --rattle to require formal replay.
"""

import argparse
import json
from pathlib import Path

from triton_guard import (
    TraceWriter,
    check_continuity,
    check_proof,
    prove_trace,
    read_events,
)


class _KVCache:
    """FP16 K/V payloads with exactly representable coordinate markers."""

    def __init__(self, torch, pages, size, device, store):
        self.torch, self.store = torch, store
        self.key = torch.zeros((pages, size, 2, 64), device=device, dtype=torch.float16)
        self.value = torch.zeros_like(self.key)
        self.scale = torch.ones(1, device=device, dtype=torch.float32)

    def write(self, targets, tags):
        torch = self.torch
        lane = torch.arange(128, device=tags.device).reshape(1, 2, 64)
        keys = (tags[:, None, None] + lane).to(self.key.dtype)
        self.store(
            keys, -keys, self.key, self.value, targets, "auto", self.scale, self.scale
        )

    def read(self, expected):
        torch = self.torch
        # Construct the oracle on the host. Check both heads, all 64
        # channels and all untouched slots, including padding.
        reference = torch.tensor(
            [[tag + j if tag else 0 for j in range(128)] for tag in expected],
            dtype=torch.float16,
        )
        keys = self.key.cpu().reshape_as(reference)
        values = self.value.cpu().reshape_as(reference)
        torch.testing.assert_close(keys, reference, rtol=0, atol=0)
        torch.testing.assert_close(values, -reference, rtol=0, atol=0)
        return keys[:, 0].int().tolist()


def observe(trace, device, *, negative, backend="torch"):
    import torch

    pages, size = 8, 4
    pool = torch.zeros(pages * size, dtype=torch.int32, device=device)
    cache = None
    if backend == "vllm":
        from vllm._custom_ops import reshape_and_cache_flash

        cache = _KVCache(torch, pages, size, device, reshape_and_cache_flash)
    prefix = [20, 21, 22, 23, 8, 9, 10, 11, 24, 25]
    # The first visitor can land one slot inside the cached tail. The next
    # can overwrite an earlier logical page, testing chronological ordering.
    batches = [
        ("owner", 0, [5, 2, 6], prefix),
        ("first", 1 if negative else 2, [6], [25, 26, 27] if negative else [26, 27]),
        ("second", 0, [2], [8, 9]) if negative else ("second", 0, [4], [16, 17]),
        ("owner", len(prefix), [5, 2, 6, 1], [26, 27, 4]),
    ]
    snapshots = []
    changes = []
    expected = [0] * pool.numel()
    with TraceWriter(trace) as writer:
        for step, (request, start, table, slots) in enumerate(batches):
            targets = torch.tensor(slots, dtype=torch.int64, device=pool.device)
            batch = writer.capture(
                step=step,
                request_ids=[request],
                block_table=[table],
                prefix_lengths=[start],
                lengths=[start + len(slots)],
                block_size=size,
                num_blocks=pages,
                slot_mapping=targets.tolist(),
            )
            if not batch.ok:
                raise RuntimeError(str(batch))

            # Distinct tags make every overwrite observable. Read the entire
            # pool back so a stray write outside the prefix is also visible.
            base = 100 * (step + 1)
            tags = torch.arange(
                base, base + len(slots), dtype=pool.dtype, device=pool.device
            )
            if cache is None:
                pool.index_copy_(0, targets, tags)
            else:
                cache.write(targets, tags)
            if pool.is_cuda:
                torch.cuda.synchronize(pool.device)
            for i, slot in enumerate(slots):
                expected[slot] = base + i
            host = pool.tolist() if cache is None else cache.read(expected)
            if host != expected:
                raise RuntimeError(f"marker readback mismatch at step {step}")
            snapshot = [host[slot] for slot in prefix]
            if snapshots:
                for i, slot in enumerate(prefix):
                    if snapshot[i] != snapshots[-1][i]:
                        changes.append({"step": step, "slot": slot})
            snapshots.append(snapshot)

    finding = check_continuity(read_events(trace))
    first = {"step": finding.write_step, "slot": finding.slot}
    if changes:
        if finding.kind != "prefix_overwrite" or first != changes[0]:
            raise RuntimeError("first changed marker disagrees with the recording")
    elif not finding.ok:
        raise RuntimeError("unchanged prefix disagrees with the recording")
    return {"prefix_slots": prefix, "snapshots": snapshots, "changes": changes}


def run(out: Path, *, device="cpu", backend="torch", antt=None, rattle=None):
    if backend not in ("torch", "vllm") or (backend == "vllm" and device != "cuda"):
        raise ValueError("choose torch or use vllm with --device cuda")
    if (antt is None) != (rattle is None):
        raise ValueError("supply both --antt and --rattle for formal checks")
    out.mkdir(mode=0o700)
    cases = {}
    for name, expected in (("clean", "ok"), ("negative", "prefix_overwrite")):
        trace = out / f"{name}.jsonl"
        observation = observe(
            trace, device, negative=name == "negative", backend=backend
        )
        proof = out / name
        plan = Path(__file__).with_name("plans") / f"prefix-{name}.jsonl"
        report = prove_trace(trace, proof, model="prefix", coverage=plan)
        checked = check_proof(
            proof,
            against=trace,
            model="prefix",
            expect=expected,
            antt=antt,
            rattle=rattle,
            require_formal=antt is not None,
            coverage=plan,
            require_coverage=True,
        )
        if report != checked.report or not checked.ok:
            raise RuntimeError(str(checked))
        cases[name] = dict(checked.as_dict(), observation=observation)
    return {"device": device, "backend": backend, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--backend", choices=["torch", "vllm"], default="torch")
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))
