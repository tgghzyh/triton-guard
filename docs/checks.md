# Checks for launches, layouts and writes

[Home](../README.md) · [中文](checks.zh-CN.md) · [Architecture](architecture.md)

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
invalid input. The [performance samples](performance.md) are synthetic.
The [CI guide](ci.md) shows how to fail a pull request check using
your own traces.

## Check a kernel argument

Already have a Triton kernel? Wrap the launch in a regression test.
Here `states` and `pitch` are parameter names in the kernel signature.

```python
from triton_guard import GuardedKernel

checked = GuardedKernel(kernel, tensor="states", kernel_stride="pitch")
checked[grid](live, live.stride(0))
```

See [two pinned launch replays](launch.md) for vLLM convolution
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
inputs in `views/views.json`. See the [proof guide](../rattle/README.md) for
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
