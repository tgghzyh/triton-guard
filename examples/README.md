# Triton layout examples

- [Run the SGLang Mamba kernel](#run-the-sglang-mamba-kernel) to see an error one step later.
- [Replay seven fixes](#replay-all-seven-before-and-after-pairs) with a small row-product kernel.
- [Inspect the stores](#a-wrong-row-stride-can-still-land-inside-the-buffer) in a minimal example.

## Setup

Run the commands from the repository root. To try the two reduced examples without
a GPU, use the Linux x86-64 setup from the [CPU test job](../.github/workflows/test.yml).
The Triton interpreter uses NumPy.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install . numpy triton==3.8.0
python examples/mamba_stride.py --device cpu
python examples/replay_offsets.py --device cpu
```

For compiled CUDA runs, use a separate environment with CUDA-enabled PyTorch
and a compatible Triton, then run `python -m pip install . numpy`.
All scripts default to CUDA. The [recorded interpreter runs](../docs/evidence.md)
used Python 3.13.13, PyTorch 2.14.0+cu130 and Triton 3.8.0 on CPU.

CPU mode sets `TRITON_INTERPRET=1` for this process before importing Triton.
Use it to exercise the formulas without a GPU. Use CUDA mode to test compiled
GPU code. The scripts reject CUDA mode when the interpreter is enabled in
your environment. Their JSON reports include the device, interpreter status,
package versions and GPU name for CUDA runs.

## Run the SGLang Mamba kernel

This optional test runs the actual `selective_state_update` wrapper and
Triton kernel from [the parent](https://github.com/sgl-project/sglang/blob/a8f850a9657e8c5437fd4b1c50d837762cf18bf7/python/sglang/kernels/ops/mamba/triton_ops/mamba_ssm.py)
and [the fix](https://github.com/sgl-project/sglang/blob/c0bdbb306b2c60557e2516b0d419eb293544a494/python/sglang/kernels/ops/mamba/triton_ops/mamba_ssm.py)
of SGLang #51164. The two source files stay outside this repository.
Review them before running. The [driver](sglang_mamba.py) checks their
SHA-256 digests before executing them. Use the same shell for these commands.

```sh
python -m pip install packaging
sources=$(mktemp -d)
base=https://raw.githubusercontent.com/sgl-project/sglang
path=python/sglang/kernels/ops/mamba/triton_ops/mamba_ssm.py
curl -fsSL "$base/a8f850a9657e8c5437fd4b1c50d837762cf18bf7/$path" -o "$sources/before.py"
curl -fsSL "$base/c0bdbb306b2c60557e2516b0d419eb293544a494/$path" -o "$sources/after.py"
python examples/sglang_mamba.py "$sources" --device cpu
# On a BF16-capable CUDA GPU
python examples/sglang_mamba.py "$sources" --device cuda --json
```

To run the files independently of the rest of SGLang, the harness
supplies a device capability query that disables programmatic dependent
launch (PDL). In CPU mode it also supplies a no-op device context for
the upstream wrapper. The kernel source is unchanged.

Each revision runs on two requests, four live steps, capacities 4 and 8,
with a linear chain or tree and with FP32 or BF16 values. We compare the
verification output, the untouched input state and every cache slot.
We then manually copy the last candidate's cached state into the input
for one more call. This isolates how cache reuse affects the next step.
The harness expects the historical failure and exits successfully only
when the observed results match the predictions. See the
[values and derivation](../docs/evidence.md#sglang-mamba-on-cuda).

## Replay all seven before-and-after pairs

```sh
python examples/replay_offsets.py --device cpu
python examples/replay_offsets.py --device cuda --json
```

The [packaged cases](../src/triton_guard/cases.json) describe four stride
errors and three signed-width errors. The kernel writes one 64-bit product
per row to a dense output buffer. Only the row number indexes this buffer.
Even a product above two billion stays a number in a slot. The example
allocates at most 8,192 such slots and never dereferences a computed product.

PyTorch independently calculates every product and physical row base.
The script compares the wide products to the signed limit for each case,
so testing a 32-bit limit requires no integer wraparound. It checks the
first failing row, offset values, error type and width verdict against
`check_layout`. A pass covers 17,722 row bases across the fourteen inputs.
The replay tests the extracted formulas only. It never runs the upstream
inference kernels.

## A wrong row stride can still land inside the buffer

[SGLang #51164](https://github.com/sgl-project/sglang/pull/51164) describes a Mamba2
verification buffer with more space per request than the active batch needs.
This example models the write offset with one integer per step. It skips the
model, tree reads and state update math.

For two requests with four slots each and two active steps, a row starts at
`row * buffer.stride(0)`. Using `row * active` instead places both requests in the
first row. Each step writes a unique integer. The sentinel `-1` marks unused space.

| Formula | First request's row | Second request's row |
| --- | --- | --- |
| Active steps | `0 1 2 3` | `-1 -1 -1 -1` |
| Buffer stride | `0 1 -1 -1` | `2 3 -1 -1` |

Both formulas stay inside the allocation. The Triton kernel also masks each
store against the allocated size. PyTorch builds the expected buffer by
indexing the active columns of every row. The script compares all slots,
including padding, and checks each `check_layout` verdict against the results.

```sh
python examples/mamba_stride.py
python examples/mamba_stride.py --device cuda --json
python examples/mamba_stride.py --device cpu --json
```

For each capacity from 2 through 8 the script tries every active width from 1
through capacity. The expected counts for the 35 shapes in each group are

| Requests | Active-step mismatches | Buffer-stride mismatches | Guard disagreements |
| --- | ---: | ---: | ---: |
| 2 | 28 | 0 | 0 |
| 1 | 0 | 0 | 0 |

The seven full-width shapes give both formulas the same stride. A single
request always starts at zero. These controls help detect false positives.
The JSON report counts incorrect live values and overwritten padding
separately. On unexpected results the script prints the first failing
input and exits with code 1. Neither example measures inference speed
or model accuracy.
