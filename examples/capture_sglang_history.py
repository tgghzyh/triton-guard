"""Record the pinned SGLang Mamba verify kernel and two source choices."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from _runtime import load_backend, metadata
from sglang_mamba import SOURCES, load_update
from sglang_rollback import PLAN, make_run

from triton_guard.capture import capture_sglang


def run_case(torch, update, args, source):
    device = args.device
    state = torch.zeros((1, 1, 4, 4), device=device)
    cache = state.new_full((2, 8, 1, 4, 4), -1)
    state_ids = torch.tensor([0], dtype=torch.int32, device=device)
    cache_ids = torch.tensor([1], dtype=torch.int32, device=device)
    parents = torch.tensor([[-1, 0, 0, 2]], device=device)
    with capture_sglang(
        update,
        args.out / f"source-{source}",
        coverage=PLAN,
        expect="stale_source" if source == 7 else "ok",
        antt=args.antt,
        rattle=args.rattle,
        require_formal=args.require_formal,
    ) as capture:
        verify = make_run(torch, capture.verify, state, state_ids)
        for tag, values in [(7, [1, 2, 3, 4]), (8, [5, 6, 7, 8])]:
            verify(
                values,
                step=tag - 3,
                request_ids=["request-A"],
                generations=[tag],
                intermediate_states_buffer=cache,
                intermediate_state_indices=cache_ids,
                retrieve_parent_token=parents,
                cache_steps=len(values),
                disable_state_update=True,
            )
            if tag == 7:
                old = capture.snapshot(0, 2)
                capture.resolve(0, [])
            else:
                capture.resolve_eagle(
                    torch.tensor([2], device=device),
                    torch.tensor([[0, 2, -1, -1]], device=device),
                )
        if source == 8 and args.fused_scatter:
            from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
                fused_mamba_state_scatter_with_mask,
            )

            capture.scatter(
                fused_mamba_state_scatter_with_mask,
                state.unsqueeze(0),
                cache.unsqueeze(0),
                state_ids,
                torch.tensor([2], dtype=torch.int32, device=device),
                cache_ids,
                layer=0,
            )
        else:
            capture.copy_(0, old if source == 7 else 2)
        decoded = make_run(torch, update, state, state_ids)([1])
        expected = 20 if source == 7 else 52
        torch.testing.assert_close(
            decoded, torch.full_like(decoded, expected), rtol=0, atol=0
        )
    return dict(next_output=decoded.flatten()[0].item(), proof=capture.report.as_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", type=Path, help="Directory containing pinned after.py"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--fused-scatter",
        action="store_true",
        help="Use installed SGLang CUDA scatter for the fresh copy",
    )
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--require-formal", action="store_true")
    args = parser.parse_args()
    if (args.antt is None) != (args.rattle is None):
        parser.error("supply both --antt and --rattle")
    if args.device == "cpu":
        if args.fused_scatter:
            parser.error("--fused-scatter needs CUDA and an installed SGLang package")
        os.environ["TRITON_INTERPRET"] = "1"
    elif os.environ.get("TRITON_INTERPRET", "0") != "0":
        parser.error("Unset TRITON_INTERPRET for CUDA")
    torch, _, _ = load_backend(args.device)
    update = load_update(args.sources, "after")
    args.out.mkdir(mode=0o700)
    context = (
        patch.object(torch.cpu, "device", nullcontext, create=True)
        if args.device == "cpu"
        else nullcontext()
    )
    with context:
        runs = {tag: run_case(torch, update, args, tag) for tag in (7, 8)}
    result = dict(
        **metadata(args.device),
        revision=SOURCES["after"][0],
        fused_scatter=args.fused_scatter,
        runs=runs,
    )
    text = json.dumps(result, indent=2)
    (args.out / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
