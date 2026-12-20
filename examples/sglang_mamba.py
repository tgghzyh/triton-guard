"""Replay two pinned SGLang kernels and consume a verified state in the next step."""

import argparse
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from _runtime import load_backend, metadata

from triton_guard import check_tensor, check_writes

SOURCES = {
    "before": (
        "a8f850a9657e8c5437fd4b1c50d837762cf18bf7",
        "096166a0c22eec6a025f20efb2451773e39f8baea7bdfd6daf7fe5ca5cf1c988",
    ),
    "after": (
        "c0bdbb306b2c60557e2516b0d419eb293544a494",
        "8b74f70b453291af61d107b99de71d7f4ee760dca0a62af6e267cc67da6be5da",
    ),
}


def load_update(directory, stage):
    path = (directory / f"{stage}.py").resolve()
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCES[stage][1]:
        raise ValueError(f"Unexpected contents of {path}. See examples/README.md.")
    # The only SGLang import queries programmatic dependent launch support.
    # Exercise the non-PDL path, including on devices that support PDL.
    utils = ModuleType("sglang.kernels.jit.utils")
    utils.is_arch_support_pdl = lambda: False
    module = ModuleType(f"mamba_{stage}")
    module.__file__ = str(path)
    with patch.dict(sys.modules, {utils.__name__: utils, module.__name__: module}):
        exec(compile(source, str(path), "exec"), module.__dict__)
    return module.selective_state_update


def experiment(torch, update, stage, capacity, tree, dtype, device):
    # Unit dt, B and C, zero A and D. Every channel accumulates its
    # parent's value plus this step's input. C sums four identical channels.
    batch, steps, heads, dim, channels = 2, 4, 1, 4, 4
    state = torch.zeros((batch, heads, dim, channels), device=device, dtype=dtype)
    cache = state.new_full((batch, capacity, heads, dim, channels), -1)
    rows = torch.arange(batch, device=device, dtype=torch.int32)
    bias = state.new_zeros((heads, dim))

    def run(inputs, **kwargs):
        x = inputs[:, :, None, None].expand(-1, -1, heads, dim).contiguous()
        projection = state.new_ones((batch, x.shape[1], 1, channels))
        out = torch.full_like(x, float("nan"))
        update(
            state,
            x,
            torch.ones_like(x),
            torch.zeros_like(state[0]),
            projection,
            projection,
            D=bias,
            dt_bias=bias,
            out=out,
            state_batch_indices=rows,
            **kwargs,
        )
        return out

    tokens = state.new_tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    parents = [-1, 0, 0, 2] if tree else [-1, 0, 1, 2]
    reference = torch.zeros_like(tokens)
    for i, parent in enumerate(parents):
        reference[:, i] = tokens[:, i]
        if parent >= 0:
            reference[:, i] += reference[:, parent]
    expected = torch.full_like(cache, -1)
    expected[:, :steps] = reference[:, :, None, None, None]
    live = cache[:, :steps]
    pitch = live[0].numel() if stage == "before" else cache.stride(0)
    guard = check_tensor(live, kernel_stride=pitch, bits=64)
    out = run(
        tokens,
        disable_state_update=True,
        intermediate_states_buffer=cache,
        cache_steps=steps,
        retrieve_parent_token=torch.tensor([parents] * batch, device=device)
        if tree
        else None,
    )
    writes = check_writes(cache, expected, active=steps)
    verify_ok = torch.equal(
        out, (reference[:, :, None, None] * channels).expand_as(out)
    )
    unchanged = torch.equal(state, torch.zeros_like(state))
    # Accept the final candidate for both requests, then process one token.
    state.copy_(cache[:, steps - 1])
    decoded = run(state.new_ones((batch, 1)))
    want = ((reference[:, -1] + 1) * channels).tolist()
    matches = decoded.eq(state.new_tensor(want)[:, None, None, None])
    decode_ok = matches.reshape(batch, -1).all(dim=1).tolist()
    broken = stage == "before" and capacity > steps
    errors = steps if broken else 0
    # A passing negative control must reproduce the specific misplaced
    # values. An unrelated kernel failure could give the same error counts.
    predicted = expected
    if broken:
        predicted = torch.full_like(cache, -1)
        predicted[0] = expected[:, :steps].reshape_as(predicted[0])
    next_values = state.new_tensor(want)
    if broken:
        next_values[1] = 0
    passed = (
        verify_ok
        and unchanged
        and torch.equal(cache, predicted)
        and torch.equal(decoded, next_values[:, None, None, None].expand_as(decoded))
        and guard.kind == ("layout" if broken else "ok")
        and guard.all_in_bounds
        and (writes.live_errors, writes.padding_errors) == (errors, errors)
        and decode_ok == [True, not broken]
    )
    return {
        "stage": stage,
        "capacity": capacity,
        "tree": tree,
        "dtype": str(dtype),
        "verify_matches": verify_ok,
        "state_unchanged": unchanged,
        "guard": guard.kind,
        "live_errors": writes.live_errors,
        "padding_errors": writes.padding_errors,
        "next_step_matches": decode_ok,
        "next_step_sample": decoded[:, 0, 0, 0].tolist(),
        "next_step_expected": want,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", type=Path, help="Directory with before.py and after.py"
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["TRITON_INTERPRET"] = "1"
    elif os.environ.get("TRITON_INTERPRET", "0") != "0":
        parser.error("Unset TRITON_INTERPRET for this CUDA experiment.")
    torch, _, _ = load_backend(args.device)
    if args.device == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("The replay requires BF16 support.")
    updates = {s: load_update(args.sources, s) for s in SOURCES}
    # The upstream wrapper enters a CUDA device context. In interpreter
    # mode CPU tensors have no device index to select.
    context = (
        patch.object(torch.cpu, "device", nullcontext, create=True)
        if args.device == "cpu"
        else nullcontext()
    )
    with context:
        results = [
            experiment(torch, update, stage, capacity, tree, dtype, args.device)
            for dtype in (torch.float32, torch.bfloat16)
            for tree in (False, True)
            for capacity in (4, 8)
            for stage, update in updates.items()
        ]
    passed = all(row["passed"] for row in results)
    if args.json:
        print(
            json.dumps(
                {
                    "passed": passed,
                    **metadata(args.device),
                    "pdl": False,
                    "revisions": {s: pair[0] for s, pair in SOURCES.items()},
                    "results": results,
                },
                allow_nan=False,
            )
        )
    else:
        for row in results:
            print(
                "{stage:6s} {dtype} capacity={capacity} tree={tree} "
                "verify={verify_matches} live_errors={live_errors} "
                "padding_errors={padding_errors} next={next_step_sample} "
                "expected={next_step_expected} passed={passed}".format(**row)
            )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
