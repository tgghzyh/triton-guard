# Verify where a tensor layout first diverges

Use this check for kernels that address a contiguous run of columns in
each row. A physical row may contain padding. The kernel can land in
another row or in padding while still accessing allocated memory.

For a two-row view with two live columns, let the reference row stride
be 2 elements and the kernel pitch be 4. With 5 accessible elements,
row 1 starts at element 4 instead of 2. That address fits, so the first
failure is `layout`. Column 1 would access element 5, so
`all_in_bounds` is false. Reducing storage to 4 elements changes the
first failure to `bounds` at the same coordinate.

## Check a view from Python or the CLI

Install the project and [build the trusted replay driver](trace-proofs.md#build-and-check-the-tools).
Set `RATTLE_BIN` to its absolute path. The command and API below pass only
integer metadata. Neither allocates a tensor or needs a GPU.

```sh
triton-guard check --rows 2 --cols 2 --stride 2 --kernel-stride 4 \
  --storage 5 --rattle "$RATTLE_BIN" --json
```

This example exits with status 1. The JSON includes `"kind": "layout"`,
`"ok": false` and `"rattle": "passed"`. The two implementations agree on
the bad address. Change `--kernel-stride` to 2 for a clean result.

| Exit | Meaning |
| --- | --- |
| 0 | The layout passed, including the requested replay. |
| 1 | Replay agreed with a layout, bounds or overflow finding. |
| 2 | Invalid metadata, driver failure or disagreement. No result is accepted. |

The Python API returns the same [`LayoutCheck`](checks.md) as
`check_layout` after replay. Call `require_ok()` to stop on a finding.

```python
import os
from triton_guard import verify_layout

view = dict(rows=2, cols=2, stride=2, storage=5)
result = verify_layout(**view, kernel_stride=4, rattle=os.environ["RATTLE_BIN"])
print(result.kind, result.row, result.col)  # layout 1 0
verify_layout(**view, kernel_stride=2, rattle=os.environ["RATTLE_BIN"]).require_ok()
```

The verifier checks two known responses per command and compares each
answer for the supplied view. It raises an exception for a missing
driver, timeout, nonzero exit, unexpected output or disagreement.
Use `check_layout` or omit `--rattle` for a Python-only check. The
environment variable in these examples is read by the caller.

## Compare a file of views

After [building Rattle](../rattle/README.md), run these commands from the
repository root. They operate on metadata and need no tensor allocation.

```sh
views=$(mktemp)
cat > "$views" <<'EOF'
{"name":"partial","rows":2,"cols":2,"stride":2,"kernel_stride":4,"storage":5}
{"name":"bounds","rows":2,"cols":2,"stride":2,"kernel_stride":4,"storage":4}
{"name":"single","rows":1,"cols":1,"stride":1,"kernel_stride":2147483648}
{"name":"overflow","rows":2,"cols":1,"stride":1,"kernel_stride":2147483648}
EOF
bash rattle/replay.sh ../anthropics-rattle "$views"
```

The four results should be `layout`, `bounds`, `ok` and `overflow`.
This comparison script exits successfully when the implementations agree,
including on invalid layouts. Use `verify_layout(...).require_ok()` to
gate a launch on the actual layout result.

## What the contracts establish

Row and column indices start at zero. Both addresses are relative to the
same view origin. The signed width applies to the row product before the
column is added. For a positive pitch, products increase with the row.
Row zero always agrees. Any difference between pitches first appears in
column zero of row one, provided that row is live.

| Rattle function | Result |
| --- | --- |
| `layout_inside` | Tests whether the final exclusive end `(rows - 1) * pitch + cols` fits in storage. Replay checks the reference and kernel separately. |
| `layout_last_safe` | Returns the signed maximum divided by the pitch, rounded down. Python's `max_safe_rows` is one greater than this row index. |
| `layout_first` | Returns zero for a clean view, one for different pitches on a multiple-row view, or the first overflowing row for equal pitches. |
| `layout_kind` | Classifies the first failure using widened products. Codes are 0 for clean, 1 for layout, 2 for bounds and 3 for overflow. Overflow wins a tie at the same row. |
| `layout_boundary` | Checks that a proposed positive row overflows and its predecessor fits by multiplying both indices independently of division. |

The [comparator](../rattle/replay/compare.py) also checks the reference
and kernel offsets of each reported failure with `physical_slot` at
offset zero. If the first overflowing row exceeds the largest `u32`,
no representable row can witness it. Replay still checks the full
`u64` quotient. See the [scalar controls](../rattle/replay/layout-cases.json)
for signed 32-bit and 64-bit edge cases.

## Scope

Replay accepts positive `u32` dimensions and pitches, `u64` storage
in elements and `bits` of 32 (default) or 64. The reference stride
must cover all live columns. The reference view must fit in storage,
which defaults to its final exclusive end. The Python-only
`check_layout` accepts larger integers.

The [Rattle proofs](../rattle/src/lib.rt) cover the arithmetic functions
under their stated preconditions. The caller supplies the actual strides,
accessible storage and multiply width. The comparator tests Python and
the driver on the supplied inputs. It does not verify their source,
compiler lowering, masks, indirect addressing or a GPU memory trace.
