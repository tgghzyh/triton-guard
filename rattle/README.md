# Row stride contracts in Rattle

The [Triton example](../examples/README.md) has two live steps in a row
with four storage slots. The second request should start at element 4.
A kernel that uses the live width as its pitch starts it at element 2.
Both addresses fit in memory, so a bounds check alone misses the error.

This small [Rattle](https://github.com/anthropics/rattle) library states
seven contracts for address arithmetic and snapshot selection. Layout offsets count **elements**.
Rows start at zero, the innermost stride is one and dimensions are `u32`.
Here `stride` is the physical distance between row starts and `pitch` is
the distance the kernel uses.

| Function | Assumptions | Required result |
| --- | --- | --- |
| `row_one_matches` | At least two rows, `0 < active <= stride` | Reports whether the two offsets agree at row 1, step 0. |
| `packed_gap` | At least two rows, `step < active < stride` | The packed offset falls short by a strictly positive gap at **every** live step in row 1. |
| `row_offset` | `step < active <= stride` and the mathematical index fits in nonnegative signed 32 bits | Returns `row * stride + step`, inside this row's live interval and below the next row start. |
| `wide_product` | Any `u32` row and pitch | Computes their exact product by widening to `u64` first. |
| `product_fits` | A `u64` product and width 32 or 64 | Accepts exactly the products below the corresponding signed limit. |
| `physical_slot` | A physical block, capacity and offset in `u32`, with offset below capacity | Computes the exact flattened slot in `u64` and keeps it within this block. |
| `copy_matches` | The final accepted node is known and below capacity | Accepts a copy exactly when both its physical slot and producer generation match. |

The row-1 witness is useful because row 0 starts at zero for any pitch.
When only one row is live, changing the pitch alone cannot move an access.
For the example above, `packed_gap(2, 0, 2, 4)` must return 2,
and `row_offset(1, 0, 2, 4)` must return 4.

## Check the mathematical statement first

The [standalone AnTT proof](theory/src/Lib.antt) covers every live
coordinate. For any rectangular layout with more than one row and at
least one column, the two formulas give the same offsets everywhere
**if and only if** `pitch == stride`. One direction follows by evaluating
the agreement at `(1, 0)`. The converse substitutes equal pitches into
the two formulas at an arbitrary coordinate. This theorem uses natural
numbers with no machine overflow, independently of the Rattle functions.

Build only [AnTT](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt/README.md#getting-started)
for this check. Use Rustup and a C compiler on x86-64 Linux. From the
Triton Guard root, choose a fresh sibling directory for the checkout.

```sh
git clone https://github.com/anthropics/rattle.git ../anthropics-rattle
git -C ../anthropics-rattle checkout --detach 3237c1496bb7566637d2bacf51c67d8c984d4e56
(cd ../anthropics-rattle/antt && cargo build --release --locked -p antt)
bash rattle/theory/check.sh ../anthropics-rattle/antt/target/release/antt
```

The script runs `antt check --no-cache rattle/theory/src` and then checks a copy
with an extra, false claim that agreement on row 0 forces equal pitches.
It requires AnTT to reject this claim. The project needs only AnTT's
native natural-number extension. No Rattle bootstrap, GPU or additional
mathematical library is required.

## Check a concrete report

Install Triton Guard from the repository root. Put the above AnTT binary
on the path, then use a fresh output directory.

```sh
triton-guard certify --out views
antt check --no-cache views/src
antt report --no-cache views/src/Lib.antt
```

`views/views.json` maps each numbered group in `views/src/Lib.antt` to the
input and diagnostic. The first group, `v0`, covers the old Mamba pitch.
Agreement and width obligations cover the rows before the first invalid
row. A counterexample always starts at column zero in this model. Further
claims check the witness, the storage interval and both sides of the
signed row limit. Passing cases quantify over the whole view. For a custom
file use `triton-guard certify records.jsonl --out views` with the same input
as `triton-guard batch`.

Compare the emitted numeric constants with the tensor layout and kernel
arguments. The exporter, Python checker, labels in the manifest and mapping
from a framework to a fixture are outside the proof. The native natural
number extension and the AnTT kernel are trusted.

To run the integration test, set `ANTT_BIN` to the absolute path to
`antt` before running `python -m unittest discover -s tests`. The test also
changes an expected offset from 8 to 4 and requires a proof failure.

## Check the Rattle implementation

Use an isolated x86-64 Linux machine with AVX2, GCC, Rustup, Bazelisk
installed as `bazel`, and the other
[upstream build prerequisites](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source).
Upstream estimates 4–6 hours on 12 cores with 32 GiB RAM for the initial
bootstrap. Reuse the checkout from the previous step.

```sh
(cd ../anthropics-rattle/antt && rustup target add x86_64-unknown-linux-musl)
(cd ../anthropics-rattle/rattle && ./bootstrap.sh)
bash rattle/check.sh ../anthropics-rattle
```

For later runs only the last command is needed. The script copies the
library into a temporary package in the writable Rattle checkout. It
builds the library with proofs enabled, then tests four independent changes
to the copy. Replacing `pitch == stride` with `pitch == active` accepts
the packed pitch. Replacing `product < 2147483648` with `product <= 2147483648`
accepts the first overflowing i32 product. Dropping the within-block offset
selects the first slot for every token. Testing only for future generations
allows old snapshots to pass. The script requires a return-goal
failure for the corresponding function in each build. A compiler crash or
an unrelated build error fails the check. Check the script's exit code for
the combined result. The [selected output](../docs/results/rattle.txt)
includes all four expected rejections.

## Replay the fixtures with a Rattle executable

After bootstrap, independently of the previous check, run

```sh
bash rattle/replay.sh ../anthropics-rattle
# Or compare the two implementations on a trusted JSON Lines file
bash rattle/replay.sh ../anthropics-rattle examples/views.jsonl
```

The script builds a separate [Rattle driver](replay/src/main.rt) linked
with the same `rowguard` library. The [Python comparator](replay/compare.py)
passes the five numeric arguments from each [bundled case](../src/triton_guard/cases.json)
before and after its fix. Expected outcomes stay in Python. The executable
computes the following values for comparison with the fixture and Python API.

* Whether the first elements of row 1 agree.
* Whether the last row product fits the requested signed width, and the
  product itself. Rattle multiplies in `u64` while Python divides the
  signed maximum by the pitch to find the row limit.
* The physical start of row 1 and the gap from the packed layout.

For example, a view with `rows=2`, `active=2`, `stride=4`, `pitch=2`
and `bits=32` should emit `false true 2 4 2`. The comparator checks each
field and the resulting classification. A single disagreement fails the run.

The default run also evaluates six physical slots in the compiled driver.
Python checks the values against a paged KV append and, for the five small
offsets, a speculative copy. The slot theorem assumes that callers already
selected the right physical block and offset. It does not prove prefix
ownership, parent selection or safe concurrent access.

Six additional comparisons exercise the final [copy decision](../docs/rollback.md).
They cover current, stale and future sources, a discarded node, a different
row and the largest `u32` row. The proof assumes the caller supplies the
actual producer tag and the selected node.

The default run also checks the last safe row and the first overflowing
row for two pitches, 1 with signed 32 bits and 2³² − 1 with signed 64 bits.
No tensor allocation is needed. Custom inputs use the same JSON Lines
format as `triton-guard batch`. Give the script trusted files with at
least two rows, positive pitch and `u32` dimensions. The reference stride
must cover the live width. For strides above the signed i32 maximum the
driver uses `wide_product` to obtain the start of row 1. The parser,
printed output, Python classification and mapping to the kernels have no
functional proof. This replay tests agreement on a finite corpus.

## Scope

The [contracts](src/lib.rt) use mathematical integers for intermediate
expressions. The [proof file](proofs/Lib.antt) asks the standard tactic
to discharge all generated obligations, including machine arithmetic.
The `requires` clauses are assumptions that callers must establish.
In particular, `row_offset` assumes the **whole index** fits signed
32 bits and does not establish the allocation size or the number of
live rows. The Python API's `bits` setting applies only to the **row
product** before adding the column. The library proves multiplication and
the width predicate. The Python search for the first failure and storage
diagnostics are outside the scope of the Rattle function proofs.

The proof target is the library in this directory. Python and Triton
execute separate implementations, and the GPU example compares actual
stores to a PyTorch reference. The library makes no claims about compiler
lowering of those implementations, GPU execution or speed. See Rattle's
[research preview limitations](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md).
