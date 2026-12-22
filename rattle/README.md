# Rattle contracts for tensor layouts and KV histories

The [prefix overwrite example](../examples/prefix-overwrite.jsonl) has
three batches. Each one passes in isolation. Request `r0` initially uses
positions 0 and 1 on page 2. While it pauses, request `r1` targets slot 8.
With four slots per page, that write starts at offset 0 on the same
page. When `r0` resumes, it still expects both positions. Checking the
overlap within a page needs only the start and exclusive end of the
write and the cached length. The `prefix_conflict` contract combines this
interval test with the physical pages, request identities and step order.

Try the [Python check](../docs/continuity.md) first. The [standalone
theorems](#check-the-mathematical-statement-first) state the interval
and address properties. The [Rattle driver](#check-a-single-history-decision)
lets you compare individual decisions with a compiled implementation.

## Contracts

The [Triton example](../examples/README.md) has two live steps in a row
with four storage slots. The second request should start at element 4.
A kernel that uses the live width as its pitch starts it at element 2.
Both addresses fit in memory, so a bounds check alone misses the error.

This small [Rattle](https://github.com/anthropics/rattle) library states
[96 contracts](../docs/contract-inventory.md) for address arithmetic, page history, cache scatters, scheduling, snapshot selection and collective buffers.
Layout offsets count **elements**.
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
| `prefix_overlap` | One physical page, `start < stop <= capacity`, `cached <= capacity` | A nonempty write to `[start, stop)` hits the prefix `[0, cached)` exactly when `start < cached`. |
| `prefix_conflict` | Same interval bounds, consistent alias encoding and page coordinates from one pool | Accepts exactly the overlapping writes by another alias on the same physical page strictly between observations of the owner. |
| `same_slot` | An offset present in both pages with the same capacity | Compares the two physical addresses and accepts an unchanged page. |
| `generation_matches` | A producer generation and a current generation supplied by the caller | Accepts exactly the current generation. |
| `copy_matches` | The final accepted node is known and below capacity | Accepts a copy exactly when both its physical slot and producer generation match. |

The trace models share the following primitives. Most arguments are unsigned 32-bit
values. Observed physical slots can span the entire unsigned 64-bit range.
An equal generation identifies one allocation in a pool. A write requires
an exclusive, writable page. For a detach, supply the entire observed
copy range. Parent codes use zero for the pre-draft state.

| Function | Property |
| --- | --- |
| `prefix_transition` | The next step is later, starts at the previous length, never shrinks and reports zero remapped pages and overwritten slots. |
| `write_permitted` | A current ticket names the sole holder of an unfrozen page. |
| `reference_valid` | A live page has a matching generation and the caller is absent for a join or present for a use. |
| `page_reusable` | No references remain and the next tag is exactly the old tag plus one, evaluated without wrapping. |
| `cow_cell` | Distinct pages have identical observed source, retained and copied words. |
| `round_action` | Actor, tag and phase agree with the requested action. Phase is at most 2 and action is 0 or 1. |
| `accepted_edge` | Within a nonempty draft, the child is live and its encoded parent precedes it and matches the last accepted code. |
| `resolution_complete` | A nonempty accepted path requires one copy. Empty acceptance requires zero copies. |
| `owner_stamp` | A free page starts at its first observed tag or advances by exactly one. Reject a wrapped tag. |
| `owner_refs` | Compute the exact count after allocation, share, drop, read or exclusive write. The rejection value for this function and `owner_stamp` is 2³². |
| `owner_member` | Update the acting alias, preserve other members within the generation and clear old aliases on allocation. |
| `owner_frozen` | Sharing sets the read-only bit. Only allocation resets it. |
| `strictly_newer` | A speculative row may skip epochs but cannot repeat or decrease its tag. |
| `extend_path` | Return child + 1 on a valid edge from the previous code, zero on failure. |
| `advance_round` | Resolve into closed or awaiting copy. Only a pending nonempty selection may copy. |
| `selected_slot` | Decode a nonzero terminal code into its exact physical address. |
| `slot_in_draft` | Classify a 64-bit address against the live part of a row. |
| `commit_copy` | Close only a pending copy with a live terminal code, matching actor, generation, source and exact address. |
| `prefix_extent` | Return the protected width of a full or partial historical page. |
| `prefix_remap_total` | Count a changed or missing mapping exactly once. |
| `prefix_hit_total` | Add the length of the write interval intersecting the retained region. |
| `prefix_earlier` | Compare two writes by step, then by recorded slot index. |
| `consume_record` | Advance by one only within the planned event count and at the expected position, step and width. |

Additional contracts bind these decisions to the recorded values and
distinguish faults that occur at the same step. Each name links through
the model guide to the corresponding inputs.

| Model | Functions | Property |
| --- | --- | --- |
| [Prefix](../docs/prefix-model.md) | `prefix_protected`, `prefix_mapped`, `prefix_ordered`, `prefix_diagnosis` | Compute the protected width, check logical and physical coordinates, order slots strictly and prioritize prefix length, page change and overwrite faults. |
| [Ownership](../docs/ownership-model.md) | `owner_issue`, `cow_issue`, `owner_post`, `detach_commit` | Distinguish ownership and copy faults, validate post-state membership and require a complete detach. |
| [Speculation](../docs/speculation-model.md) | `open_round`, `draft_parent`, `finish_round`, `draft_location`, `path_seen` | Establish each row base, parent order, closure, live address and membership in the accepted path. |
| Speculation | `round_issue`, `edge_issue`, `copy_issue` | Bind resolution and closure to the open row even on an empty path. Separate node and ancestry faults and order address and generation diagnostics. |
| [Tickets](../docs/ticket-model.md) | `ticket_link`, `ticket_step`, `ticket_count`, `ticket_fence` | Match the ID and original event index, distinguish cancellation from completion, maintain counts and block page operations until writes drain. |
| [Coverage](../docs/trace-proofs.md#check-an-independent-schedule) | `planned_row`, `snapshot_extent`, `event_order` | Match each alias and logical slice, check all three snapshot lengths and validate step order. |
| [Layouts](../docs/layout-contracts.md) | `layout_inside`, `layout_last_safe`, `layout_boundary`, `layout_first`, `layout_kind` | Check the storage bound, signed limit and adjacent products, then return the first offending row and its cause. |

## State carried between events

The checker maintains one history per request, page, ticket ID or draft row.
The next call consumes the previous admitted result for that key. Each
64-bit word packs two unsigned 32-bit fields as `high * 2^32 + low`.
The [inductive proofs](theory/README.md) explain the connection between
local contracts and a finite history. The `state_injective` theorem rules
out two different field pairs representing the same word.

| Model | Rattle functions | State carried across events |
| --- | --- | --- |
| [Prefix](../docs/prefix-model.md) | `prefix_entry`, `prefix_chain` | Step and full length of the last admitted observation. A failed resume leaves the old word unchanged. |
| [Ownership](../docs/ownership-model.md) | `lease_guard`, `page_chain` | Generation and pending count on a physical page. Both sides of a detach stage updates at one event position. |
| [Tickets](../docs/ticket-model.md) | `ticket_span` | Unseen, a receipt containing the plan's event position and ticket ID, or spent. The page chain also checks the pending count. |
| [Speculation](../docs/speculation-model.md) | `round_chain` | Generation and either an open row, its selected node code or a closed marker. Only a closed row can start a newer generation. |
| Collective buffers | `collective`, `flight`, `joined` | Match the scheduled header, carry the buffer epoch and live operation token, and compare nonempty enqueue counts. |
| [Cache scatter](../docs/scatter-model.md) | `scatter_route`, `scatter_claim`, `scatter_word`, `scatter_effect` | Check each active or padded source lane, admit one writer per destination and compare every cache word against its expected bits. |

The driver evaluates every call with explicit inputs. Python still
associates each event with a history and threads the predicted state.
Formal replay compares every predicted output with the compiled driver.
An independent reader reconstructs those associations and checks that
the calls and results match. Generate fresh schema 3 evidence from the
original JSONL to include these checks.

The [sequence lemmas](theory/src/Lib.antt) connect adjacent transitions.
`reference_balance` counts gains and losses over a finite history.
`frozen_generation` preserves a shared page's read-only flag within its epoch.
`strict_epochs` allows skipped speculative tags. `accepted_root` follows the
supplied parent function backwards from the terminal code. Their premises
are explicit. The [model guide](../docs/trace-proofs.md) describes how the
recording supplies the inputs and which checks still rely on Python.

The row-1 witness is useful because row 0 starts at zero for any pitch.
When only one row is live, changing the pitch alone cannot move an access.
For the example above, `packed_gap(2, 0, 2, 4)` must return 2,
and `row_offset(1, 0, 2, 4)` must return 4.

## Scheduling and shared pages

The [schedule checker](../docs/schedule.md) issues the following calls in
addition to membership and ticket checks. Each has a separate mutation
in the source gate.

| Contract | Accepted state change |
| --- | --- |
| `capture_position`, `capture_field` | Plan, execution and observation agree at the next ordinal below the seal and on every field. |
| `sched_phase`, `sched_fence` | A paused request can only resume. Outstanding work prevents a control transition. Retirement requires no leases. |
| `kv_epoch` | Only an allocation increments the generation. Zero and overflow fail. |
| `kv_refs`, `kv_pending` | Membership, sharing and exclusivity constrain the new count. A waiting block permits only completion. |
| `sched_commit` | The observed lifecycle successor must agree with both the transition and the fence. |
| `kv_commit` | The observed phase, reference count and pending bit must agree simultaneously. An acknowledged write requires a running sole owner. |
| `kv_visible` | Allocation, asynchronous issue and final release clear both the published generation and the producer clock. Write and matching completion set both. Other events preserve them. |
| `kv_consume` | Reading and sharing require a positive published generation matching the current page and no outstanding write. |
| `kv_origin` | The backwards search agrees with the one-based producer clock and refers to a strictly earlier event. |
| `kv_completion` | Ticket, issuer, block and generation must agree before completion publishes a write. |

Python supplies the prior state, chooses the relevant block and associates
events with the active request. The [differential check](../ci/check_scheduler.py)
compares selected inputs and complete emitted decisions with the driver.

## Check the mathematical statement first

The [standalone AnTT proof](theory/src/Lib.antt) covers every live
coordinate. For any rectangular layout with more than one row and at
least one column, the two formulas give the same offsets everywhere
**if and only if** `pitch == stride`. One direction follows by evaluating
the agreement at `(1, 0)`. The converse substitutes equal pitches into
the two formulas at an arbitrary coordinate. This theorem uses natural
numbers with no machine overflow, independently of the Rattle functions.

Three more results describe the arithmetic used in [continuity](../docs/continuity.md)
and [lifetime](../docs/lifetime.md) checks.

* `overlap_iff` shows that any shared offset implies `start < cached`.
  Conversely, given that inequality, `start` itself is a witness. The
  strict bound matters when the write starts exactly at the prefix end.
* `stable_page` preserves the address of every in-range offset under
  equality of the pages and a fixed capacity. Apply this separately to
  each historical page.
* `stale_generation` rules out equality between an earlier generation
  and the current one, even when an allocation reuses an address.

Build only [AnTT](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt/README.md#getting-started)
for this check. Use Rustup and a C compiler on x86-64 Linux. From the
Triton Guard root, choose a fresh sibling directory for the checkout.

```sh
git clone https://github.com/anthropics/rattle.git ../anthropics-rattle
git -C ../anthropics-rattle checkout --detach 3237c1496bb7566637d2bacf51c67d8c984d4e56
(cd ../anthropics-rattle/antt && cargo build --release --locked -p antt)
bash rattle/theory/check.sh ../anthropics-rattle/antt/target/release/antt
```

The script runs `antt check --no-cache rattle/theory/src` and then checks
67 separate copies containing false claims. Examples include a
touching interval treated as an overlap, a stale generation treated as
current and a sibling treated as the accepted parent. Each check must
reject the specific claim. The project needs only AnTT's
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
bootstrap. Reuse the checkout from the previous step or follow the [cold build guide](../docs/cold-build.md).

```sh
(cd ../anthropics-rattle/antt && rustup target add x86_64-unknown-linux-musl)
(cd ../anthropics-rattle/rattle && ./bootstrap.sh)
bash rattle/check.sh ../anthropics-rattle
```

For later runs only the last command is needed. The script copies the
library into a temporary package in the writable Rattle checkout. It
builds the library with proofs enabled and checks 96 independent
changes. For example, relaxing the strict step comparison allows a write
in the owner's previous step. Comparing the retained word twice loses the
check on the destination. Dropping the equality on the last accepted
parent admits an invalid branch. Every mutation must leave an unsatisfied
return goal in the named function. A parser failure or an unrelated
compiler error fails the script. Both builds default to two Bazel jobs.
Set `RATTLE_JOBS` to select a different limit.

## Replay the fixtures with a Rattle executable

After bootstrap, independently of the previous check, run

```sh
bash rattle/replay.sh ../anthropics-rattle
# Or compare the two implementations on a trusted JSON Lines file
bash rattle/replay.sh ../anthropics-rattle examples/views.jsonl
```

The script builds a separate [Rattle driver](replay/src/main.rt) linked
with the same `rowguard` library. The [Python comparator](replay/compare.py)
checks each [bundled case](../src/triton_guard/cases.json) before and after
its fix. The driver computes the first failing row and diagnosis, checks
both storage extents and returns the signed product limit. For a representable
first overflow it checks the products at that row and the previous one.
For a failure it also computes both row starts. Use the public
[layout check](../docs/layout-contracts.md) for individual views.

The original five-argument probe still covers views with at least two
rows. It returns pitch agreement at row one, signed product fit, the
last row product, the reference stride and the gap from a packed row.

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

The history checks cover eight write intervals, six page comparisons
and five generation pairs. The comparator enumerates the written offsets
for the overlap tests and runs the Python history checkers for page and
generation decisions. Thirteen more cases compare the combined conflict
decision against an enumeration of physical writes. These inputs include
empty and full prefixes, touching intervals, remapped pages, same-alias
writes, equal or reversed steps and the largest `u32`.

The default run also checks the last safe row and the first overflowing
row for two pitches, 1 with signed 32 bits and 2³² − 1 with signed 64 bits.
No tensor allocation is needed. Custom inputs use the same JSON Lines
format as `triton-guard batch`. Give the script trusted files with at
least one row, positive pitch, `u32` dimensions and `u64` storage. The reference stride
must cover the live width. For strides above the signed i32 maximum the
driver uses `wide_product` to obtain the start of row 1. The parser,
printed output, Python classification and mapping to the kernels have no
functional proof. This replay tests agreement on a finite corpus.

The driver accepts several fixed-arity operations in one invocation,
preserving output order. The [730 history controls](replay/model-cases.json)
and [73 layout controls](replay/layout-cases.json) include invalid transitions,
valid transitions and machine-width limits.

## Check a single history decision

To keep a copy of the executable, provide a fresh **absolute** path before
running the replay script. Use a trusted compiler checkout in an isolated
Linux environment.

```sh
TRITON_GUARD_REPLAY_OUT="$PWD/kv-replay" bash rattle/replay.sh ../anthropics-rattle
./kv-replay conflict 4 0 1 2 2 2 2 0 1 0 1 2  # true, the paused request example
./kv-replay conflict 4 0 1 2 2 5 2 0 1 0 1 2  # false, the writer uses page 5
./kv-replay overlap 4 0 1 2  # true, write to offset 0
./kv-replay overlap 4 2 3 2  # false, write immediately after the prefix
./kv-replay page 2 5 4 0     # false, slot 8 vs slot 20
./kv-replay generation 1 2   # false, older producer
```

Pass the indicated arguments as unsigned decimal integers in `u32` range.
The last argument of `copy` uses `u64`. Use validated inputs. A parser
failure or failed precondition can abort the driver. Check the process
exit code and treat a failed invocation as unavailable evidence.

| Arguments | One line of stdout |
| --- | --- |
| `conflict capacity start stop cached old_page writer_page resumed_page owner writer previous write resume` | `true` if all five conditions below hold, `false` otherwise. |
| `overlap capacity start stop cached` | `true` if the write intersects the prefix, `false` otherwise. |
| `page prior current capacity offset` | `true` if the old and new slot agree, `false` otherwise. |
| `generation producer current` | `true` if the generations agree, `false` otherwise. |
| `slot block capacity offset` | The flattened slot in decimal. |
| `copy row capacity node current source slot` | `true` if both slot and producer match, `false` otherwise. |

The [combined contract](src/lib.rt) proves both directions. For every
valid input, `true` implies all five conditions hold. Conversely, any
valid input satisfying all five yields `true`.

1. `old_page == writer_page`
2. `old_page == resumed_page`
3. `owner != writer`
4. `previous < write < resume`
5. `start < cached`, using the `prefix_overlap` contract

The caller must associate the old and resumed observations with the same
request and logical block, supply a faithful one-to-one encoding of
request aliases, and establish that the prefix was retained. Check each
page separately if the append spans multiple pages. The combined check
only covers the supplied observations. A page reused after a request
finishes may be legal.

## Scope

The [contracts](src/lib.rt) use mathematical integers for intermediate
expressions. The [proof file](proofs/Lib.antt) asks the standard tactic
to discharge all generated obligations, including machine arithmetic.
The `requires` clauses are assumptions that callers must establish.
In particular, `row_offset` assumes the **whole index** fits signed
32 bits and does not establish the allocation size or the number of
live rows. The Python API's `bits` setting applies only to the **row
product** before adding the column. The layout functions specify the first failing row, failure precedence
and storage predicates for their input domain. Python implements a
separate algorithm. The comparison tests agreement on concrete views.

The proof target is the library in this directory. Python and Triton
execute separate implementations, and the GPU example compares actual
stores to a PyTorch reference. The library makes no claims about compiler
lowering of those implementations, GPU execution or speed. See Rattle's
[research preview limitations](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md).
