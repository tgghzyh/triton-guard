# Triton Guard

**Catch inference bugs that survive a bounds check.** Check Triton launches,
paged KV writes and speculative state copies. Turn a failing trace into a
[standalone CPU test](docs/reproduce.md) or replay seven historical SGLang
and vLLM regressions. Use the optional [Rattle implementation](rattle/README.md)
to verify the address arithmetic independently.

[中文](README.zh-CN.md) · [Quick start](#try-a-regression) · [Case studies](docs/cases.md) · [Experiments](docs/evidence.md) · [GitHub Actions](docs/ci.md) · [Changes](CHANGELOG.md)

![Two requests reserve eight slots each. Using four live steps as the stride writes B into the unused half of A.](docs/row-pitch.svg)

In our [CUDA replay of SGLang #51164](examples/README.md#run-the-sglang-mamba-kernel),
**every verification output matched**. The old kernel still wrote the
second request's state into the first request's spare slots. Reusing the
cache on the next step gave **0 instead of 108** in one output channel.
Both layouts above pass an allocation bounds check.

| Two requests, four live steps | Verification output | Wrong live slots | Changed spare slots | Next step for request B |
| --- | --- | ---: | ---: | ---: |
| Old kernel, capacity 4 | Matches | 0 | 0 | 108 |
| Old kernel, capacity 8 | Matches | 4 | 4 | 0 |
| Fixed kernel, capacity 8 | Matches | 0 | 0 | 108 |

This is a sequential, deterministic operator test on an NVIDIA A10.
See [all 16 runs](docs/evidence.md#sglang-mamba-on-cuda) for FP32, BF16,
sequential and tree verification. The numbers are operator values.

## Send a maintainer one failing request

With Python 3.10+ in a checkout, try the [vLLM example](docs/vllm.md).
Its test harness deliberately substitutes a stale slot.

```sh
python -m pip install .
triton-guard minimize examples/vllm-trace.jsonl --out repro
python -B -S repro/test_repro.py
```

Two batches with four request rows shrink to one row. At step 1, request
`r1` should write to slot **12** but points to **16**. Send the reviewed
directory to a maintainer. They can run the last command with Python alone.
A passing test confirms that the diagnostic was reproduced.

For your own workload, [capture a supported worker](docs/vllm.md) or supply
[page events](docs/lifetime.md) or [speculative rounds](docs/rollback.md).
The recording step requires access to the worker or scheduler.

## What runs where

| When | Tool | What you get |
| --- | --- | --- |
| Before a kernel launch | Python [`GuardedKernel`](docs/launch.md) | Check the actual tensor and scalar arguments. Stop the call on a wrong row pitch. |
| After scheduling | [`check_paged_kv`](docs/paged.md) | Find stale KV slots, duplicate writes and writes into cached prefixes. |
| In a vLLM worker test | [`capture_vllm`](docs/vllm.md) | Record one runner's slot plans, replace request IDs and replay the batches on a CPU. |
| Across scheduling steps | [`check_lifetime`](docs/lifetime.md) | Distinguish a delayed write from a legal reuse of the same KV page. |
| After speculative verification | [`check_speculative`](docs/speculative.md) | Check the accepted branch and the source of the final state copy. |
| After a draft is rejected | [`check_rollback`](docs/rollback.md) | Detect an old snapshot even if the next round reuses the correct slot. |
| After a kernel launch | PyTorch and Triton | Compare intermediate states, including padding, against an independent reference. |
| Before merging an optimization | [Performance comparison](docs/performance.md) and [GitHub Actions](docs/ci.md) | Compare paired runs. Flag a latency regression even if throughput improves. |
| When reviewing index arithmetic | [Rattle](rattle/src/lib.rt) and [AnTT](rattle/README.md) | Check contracts for row offsets and signed products. Replay the same cases with a compiled implementation. |

The [seven functions written in Anthropic's Rattle](rattle/src/lib.rt) passed their
contracts. Four deliberate mistakes in stride, i32 range, slot offset and
snapshot generation failed verification. The [compiled replay](docs/results/rattle.txt)
compares against Python on case variants, width controls, physical slots
and speculative copies. Rattle is optional.
Its proofs apply to these arithmetic functions. They do not certify an
entire Python program or a GPU kernel.

## Try a regression

From a checkout with Python 3.10 or newer, install into your preferred virtual
environment. The package has no runtime dependencies.

```sh
python -m pip install .
triton-guard --version
triton-guard demo sglang-51164
```

```text
sglang-51164  Mamba verification state
  before  LAYOUT  row 1, col 0  expected element 128, got 64
  after   OK  offsets agree, row products fit signed i64
```

Each slot in the figure represents 16 elements in this case. Run
`triton-guard demo` for all seven pairs. The examples use formulas extracted
from merged changes. They run without loading models or either framework.

## Replay your scheduler or benchmark data

Each JSON Lines record represents one batch. The example files deliberately
include failures. Replace them with your own records, or pipe JSON Lines
to `-` for the first two commands.

```sh
triton-guard paged examples/paged.jsonl
triton-guard speculative examples/speculative.jsonl
triton-guard perf examples/perf-before.json examples/perf-after.json --max-regression-pct 5
```

All three commands return 0 on success, 1 for a failed check or 2 for
invalid input. The [performance samples](docs/performance.md) are synthetic.
The [CI guide](docs/ci.md) shows how to fail a pull request check using
your own traces.

## Check a kernel argument

Already have a Triton kernel? Wrap the launch in a regression test.
Here `states` and `pitch` are parameter names in the kernel signature.

```python
from triton_guard import GuardedKernel

checked = GuardedKernel(kernel, tensor="states", kernel_stride="pitch")
checked[grid](live, live.stride(0))
```

See [two pinned launch replays](docs/launch.md) for vLLM convolution
writeback and SGLang distributed attention. The caller identifies the
relevant pitch expression once. The guard checks each subsequent call.

When a batch uses part of a preallocated buffer, derive the reference
stride from the view. Pass the pitch that the **kernel actually computes**
as a separate argument. This lets a regression test catch the difference.

```python
import torch
from triton_guard import check_tensor

buffer = torch.empty(2, 8, 1, 4, 4)
live = buffer[:, :4]
packed_pitch = live[0].numel()  # 64
result = check_tensor(live, kernel_stride=packed_pitch)
print(result)  # LAYOUT  row 1, col 0  expected element 128, got 64
assert result.all_in_bounds

# Pass this same pitch to the kernel at launch.
pitch = buffer.stride(0)  # 128
check_tensor(live, kernel_stride=pitch).require_ok()
```

`check_tensor` reads only the metadata of a regular, non-quantized strided
tensor. Plain integer tensors work too. The first axis selects a row. All other
axes must flatten to contiguous elements. A one-dimensional strided view
can represent one scalar per request. Pointers must start at the view's
first element. For a raw shape, use `check_layout` or the CLI.

```sh
triton-guard check --rows 2 --cols 4 --stride 8 --kernel-stride 4 --storage 16
triton-guard check --rows 821 --cols 1 --stride 2621440 --kernel-stride 2621440 --bits 32 --json
triton-guard batch examples/views.jsonl
```

These commands include intentional failures. `check` and `batch` exit 0 on
agreement, 1 on a disagreement and 2 for invalid input. `demo` exits 0 when
all the selected before/after pairs match their expected outcomes. Batch
mode consumes one object per line and emits JSON Lines. Use `-` for stdin.

## Verify the first reported error

Turn a report into arithmetic statements for **AnTT**, the proof checker
used by Rattle. The first command emits the statements into a fresh
directory. The second checks them independently.

```sh
triton-guard certify --out views
antt check --no-cache views/src
# Or use your own JSON Lines inputs
triton-guard certify examples/views.jsonl --out my-views
antt check --no-cache my-views/src
```

For each reported error the generated file checks that every earlier live
coordinate agrees, that the witness exists and that the failure has the
reported cause. Passing cases cover **all** live coordinates. Review the
inputs in `views/views.json`. See the [proof guide](rattle/README.md) for
installation, assumptions and a theorem for arbitrary dimensions.

## Test a kernel without modeling its indexing

Already have a reference implementation? Include the reserved slots in the
comparison. Initialize both buffers with the same padding, then run each
implementation on its own buffer. Here the active slices match exactly.

```python
import torch
from triton_guard import check_writes

expected = torch.tensor([[1, 2, -1, -1], [3, 4, -1, -1]])
actual = torch.tensor([[1, 2, 3, 4], [3, 4, -1, -1]])
assert torch.equal(actual[:, :2], expected[:, :2])
diff = check_writes(actual, expected, active=2)
assert diff.live_errors == 0 and diff.padding_errors == 2
assert diff.first_padding == (0, 2)
```

For a regression assertion use `diff.require_ok()`. A slot is one position in
`[row, step, ...]`, even when it holds many state elements. Optional `atol`
and `rtol` apply only to live floating-point values, with at least FP32
precision for comparisons. Padding uses exact value
comparison, with matching floating-point NaNs treated as equal. Identical
final values cannot reveal a write that stored the original value. This test
reads both tensors and can synchronize the GPU. Keep it off the serving path.

## What the result covers

The reference address is `r * stride + c`. The candidate address is
`r * kernel_stride + c`. All units are **elements**, starting at zero.
Rows and live widths must be positive, with `stride >= cols` and
`kernel_stride > 0`. The default storage length ends at the last live
element. Use `storage` to include trailing padding.

| Result | First witness in row-major order |
| --- | --- |
| `layout` | The computed address is inside storage but belongs to another position. |
| `bounds` | The first mismatched address is beyond the provided storage. |
| `overflow` | The row product exceeds the declared signed width before adding the column. This takes priority at a tie. |
| `ok` | Both formulas agree and the row products fit. |

Row zero always agrees. For at least two rows, any pitch difference appears
at row 1, column 0. Positive pitches make row bases monotone, so division
gives the first unrepresentable row. The check takes a fixed number of
integer operations per view. `all_in_bounds` and `product_fits` describe
the entire view, including rows beyond the first failure.

The caller supplies the pitch and the product width (32 or 64 bits).
The checker does not inspect Triton source, compiler type promotion, a
separate narrow column addition, masks, indirect page tables or races.
A pass applies only to this address model. The optional Rattle code has
its own assumptions and proof scope.

## Reproduce the experiments

```sh
python -m unittest discover -s tests -v
python benchmarks/check.py
# Optional, with compatible PyTorch and Triton on Linux
python examples/mamba_stride.py --device cpu
python examples/replay_offsets.py --device cpu
```

For compiled GPU execution, use `--device cuda`. See the
[experiment notes](docs/evidence.md) for tested environments, results and
limitations. The [Rattle checks](rattle/README.md) are optional, independent
of the Python wheel and intended for research.

## Contribute a case

A useful regression has a link to the merged fix, a small input, an
independent expected address, and a passing control. See the
[case format](docs/cases.md) and [contribution guide](CONTRIBUTING.md).

[Apache License 2.0](LICENSE)
