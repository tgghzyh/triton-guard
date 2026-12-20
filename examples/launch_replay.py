"""Execute two pairs of pinned Triton functions in isolation."""

import argparse
import ast
import hashlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType

from _runtime import load_backend, metadata

from triton_guard import GuardedKernel, LaunchError

SOURCES = {
    "ple": (
        "_ple_conv_writeback_kernel",
        "cec929bed9c525ce1ecf362966af0da6e382645f5002d878a2f545f40b38e08e",
        "cc8994b653dd4b59d6ba35b6ec10af34017e9944482ec67cad6a32a02c5dd00a",
    ),
    "dcp": (
        "_dcp_lse_combine_kernel",
        "0abdc5520066ed930ba54535806bdf10b764648b34e261d8a029756bf4bb1a4f",
        "cd0b96662a28b78e22580d4eb9ad71e8cd28c7317284d8db96edaca5c7448f32",
    ),
}


def load_kernel(directory, name, stage, triton, tl):
    path = (directory / f"{name}-{stage}.py").resolve()
    source = path.read_bytes()
    fn, before, after = SOURCES[name]
    digest = before if stage == "before" else after
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError(f"Unexpected contents of {path}")
    tree = ast.parse(source)
    tree.body = [
        s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == fn
    ]
    if len(tree.body) != 1:
        raise ValueError(f"Expected exactly one {fn}")
    module = ModuleType(f"{name}_{stage}")
    module.__file__ = str(path)
    module.triton, module.tl = triton, tl
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return getattr(module, fn)


def run(guard, kernel, grid, args, kwargs, output, torch):
    # Test the guard path first. Replay a blocked launch only on these
    # known, fully allocated inputs to examine the historical failure.
    untouched = output.clone()
    try:
        guard[grid](*args, **kwargs)
        return "ok"
    except LaunchError as exc:
        if not torch.equal(output, untouched):
            raise RuntimeError("a blocked launch changed the output") from exc
        kernel[grid](*args, **kwargs)
        return exc.report.kind


def ple(kernel, stage, strided, device, torch):
    channels = 16
    inputs = torch.arange(6 * channels, device=device, dtype=torch.float32).reshape(
        6, channels
    )
    states = inputs.new_full((3, 2, channels), -1)
    table = torch.zeros((2, 4 if strided else 1), device=device, dtype=torch.int32)
    table[:, 0] = table.new_tensor([1, 2])
    indices = table[:, 0]
    starts = table.new_tensor([0, 3, 6])
    args = [inputs, states, indices, starts, indices, indices, indices, False]
    if stage == "after":
        args.append(indices.stride(0))
    args.extend(states.stride())
    kwargs = dict(
        C=channels,
        BLOCK_C=16,
        STATE_LEN=2,
        SPEC_QUERY_LEN=1,
        STATE_WIDTH=2,
        MODE="prefill",
        HAS_INIT=False,
        NULL_STATE_ID=0,
    )
    guard = GuardedKernel(
        kernel,
        tensor="state_idx_ptr",
        kernel_stride="state_idx_stride" if stage == "after" else 1,
    )
    verdict = run(guard, kernel, (2, 1), args, kwargs, states, torch)
    expected = torch.full_like(states, -1)
    expected[1], expected[2] = inputs[1:3], inputs[4:6]
    wrong = stage == "before" and strided
    predicted = expected.clone()
    if wrong:
        predicted[2].fill_(-1)
    return verdict, torch.equal(states, expected), torch.equal(states, predicted)


def dcp(kernel, stage, strided, device, torch):
    n, batch, heads, dim = 2, 4, 8, 64
    shape = (n, batch, heads, dim)
    partial = torch.zeros(shape, dtype=torch.float32, device=device)
    partial[1].fill_(2)
    lse = torch.arange(batch * heads, dtype=torch.float32, device=device)
    lse = lse.reshape(batch, heads).repeat(n, 1, 1)
    if strided:
        lse = lse.transpose(1, 2).contiguous().transpose(1, 2)
    out = partial.new_full(shape[1:], -1)
    result = partial.new_full((batch, heads), -1)
    args = [partial, lse, out, result, *partial.stride(), *lse.stride(), *out.stride()]
    kwargs = dict(N=n, HEAD_DIM=dim, IS_BASE_E=False, RETURN_LSE=True)
    # For the old revision check the batch term with the head held at zero.
    # The new revision uses the second grid dimension as its batch pitch.
    grid = (batch, heads)
    guard = GuardedKernel(
        kernel,
        tensor="out_lse_ptr",
        kernel_stride="recv_lse_stride_B" if stage == "before" else grid[1],
        bits=64,
    )
    verdict = run(guard, kernel, grid, args, kwargs, result, torch)
    expected = lse[0] + 1
    wrong = stage == "before" and strided
    predicted = expected.T.contiguous().reshape_as(result) if wrong else expected
    outputs_ok = torch.equal(out, torch.ones_like(out))
    return (
        verdict,
        torch.equal(result, expected),
        outputs_ok and torch.equal(result, predicted),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["TRITON_INTERPRET"] = "1"
    elif os.environ.get("TRITON_INTERPRET", "0") != "0":
        parser.error("Unset TRITON_INTERPRET for CUDA")
    torch, triton, tl = load_backend(args.device)
    results = []
    for name, test in [("ple", ple), ("dcp", dcp)]:
        for stage in ("before", "after"):
            kernel = load_kernel(args.sources, name, stage, triton, tl)
            for strided in (False, True):
                verdict, matched, exact = test(
                    kernel, stage, strided, args.device, torch
                )
                broken = stage == "before" and strided
                results.append(
                    dict(
                        kernel=name,
                        stage=stage,
                        strided=strided,
                        guard=verdict,
                        output_matches=matched,
                        passed=exact
                        and matched != broken
                        and verdict == ("layout" if broken else "ok"),
                    )
                )
    passed = all(r["passed"] for r in results)
    print(
        json.dumps(
            dict(**metadata(args.device), passed=passed, results=results), indent=2
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
