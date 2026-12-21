# Verify KV page ownership and copy-on-write

A correct allocation sequence can still lose a cached prefix. In the
[passing trace](../examples/ownership-model.jsonl), `r0` and `r1` share
block 5. When `r1` needs to write, it copies two words to a private block.
The [faulty trace](../examples/ownership-model-fault.jsonl) changes just
the second copied word from 42 to 0. All block IDs, reference counts and
generation tags agree in both recordings.

## Check both recordings

From the repository root, install this checkout with `python -m pip install .`.
Use a fresh output directory for each example.

```sh
triton-guard prove examples/ownership-model.jsonl --model ownership --out cow
triton-guard check-proof cow --against examples/ownership-model.jsonl

triton-guard prove examples/ownership-model-fault.jsonl --model ownership --out broken
triton-guard check-proof broken --against examples/ownership-model-fault.jsonl --expect copy_mismatch
```

The first observation sequence yields `ok`. The second yields
`copy_mismatch` at step 2, block 2, word 1. Checking evidence for this
failure confirms the observation. Test the fix with a fresh recording.
The commands above use Python. For formal verification, build
[AnTT and the Rattle driver](../rattle/README.md) from the pinned sources.
Point `ANTT_BIN` and `RATTLE_BIN` at the absolute paths of the executables.
Require both checks when replaying the certificate.

```sh
triton-guard check-proof cow --against examples/ownership-model.jsonl \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal
```

The result must show `evidence matched`, `AnTT passed` and `Rattle passed`.
Regenerate older certificates with this checkout to include state transitions.

## Observe a real buffer

With PyTorch installed, read the retained and copied words back from
two tensors in the same physical pool. This controlled test performs a
complete copy and a short copy. It saves the records and certificates
in separate files. For a CUDA run, use `--device cuda` on an idle device.

```sh
python examples/observe_cow.py --device cpu --out observed \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
```

## Record a detach

Start with the [page lifetime events](lifetime.md#event-contract) from one
physical pool. Keep the planned write's original generation until the
write actually completes. Use unsigned 32-bit integers for steps, block
IDs, generations and words. Supply stable pseudonyms such as `r0`.
File order breaks ties between events at the same step.

Add four fields to every `detach`. The [example](../examples/ownership-model.jsonl)
uses the following observations.

| Field | Example | Capture point |
| --- | --- | --- |
| `words` | 2 | Number of words in the protected prefix, known before the copy |
| `before` | [41, 42] | Source immediately before the copy |
| `retained` | [41, 42] | Same source after the copy completes |
| `copied` | [41, 42] | Destination after the copy and before the first private write |

For a small synchronized test, record a known pattern of unsigned 32-bit
words. Observe both pages at the stated points. Preserve the original
bits and order. When starting with `LifetimeTrace`, enrich a copy of the
events in the harness.

```python
from triton_guard import LifetimeTrace

trace = LifetimeTrace()
trace.allocate(0, "owner", 5)
trace.share(1, "reader", 5)
trace.detach(2, "reader", 5, 2)
events = trace.events
events[-1].update(words=2, before=[41, 42], retained=[41, 42], copied=[41, 42])
```

These constants illustrate the format. A real test must obtain the three
vectors independently. Use synthetic markers in public reports. Raw KV
contents may reveal sensitive inputs. The original `lifetime` command
accepts the metadata format without these four additional fields.

## Follow one page through the replay

Every physical block has a generation, a reference count, a read-only
flag and a membership bit per request. The first allocation sets the
generation, gives the allocator one reference and clears the flag.
The checker gives each distinct request string a number in order of
first appearance. For example, `r01` and `r1` are distinct.

The [passing recording](../examples/ownership-model.jsonl) yields these
states. A detach stages a release on the source and an allocation on the
destination. Both transitions and all observed copy words must agree
before replay continues.

| Event | Block | Generation | Holders | Read-only |
| --- | --- | --- | --- | --- |
| Allocate | 5 | 1 | `r0` | No |
| Allocate | 2 | 7 | `r2` | No |
| Release | 2 | 7 | None | No |
| Share | 5 | 1 | `r0`, `r1` | Yes |
| Detach source | 5 | 1 | `r0` | Yes |
| Detach destination | 2 | 8 | `r1` | No |

The final write to block 2 and read from block 5 preserve these states.
A write to block 5 would fail with `shared_write` even though `r0` is
now its only holder. A later copy from either block must agree with its
previous snapshot until an observed legal write or reallocation starts a
new baseline. A changed source yields `source_changed`.

## Check the transitions

The numeric action codes are 0 for allocation, 1 for share, 2 for release,
3 for read and 4 for write. A detach uses 2 and 0 in that order.
`owner_stamp` and `owner_refs` return `4294967296` on rejection, leaving
every unsigned 32-bit value available for a valid generation or count.
Zero references is a valid result when the last holder leaves.

| Rattle function | Checked condition |
| --- | --- |
| `owner_issue` | Classifies the operation using the state before the event. A failure must have the right diagnostic and step. |
| `owner_stamp` | Returns the initial generation for an unseen block or the exact successor for a retired block. A live block, skipped tag or wraparound fails. |
| `owner_refs` | Checks the tag, count and membership conditions of the action. Returns 1 on allocation, adds one on share, removes one on release and preserves the count on an allowed read or write. |
| `owner_member` | Computes the next membership bit for any tracked alias. Allocation resets every alias except the allocator. Share and release change only the actor. |
| `owner_frozen` | Allocation clears the flag. Share sets it. Release, read and write preserve it. |
| `owner_post` | Links the count, membership and read-only results. Checks reference conservation, binary flags, a live reference for any member, and read-only status for every shared page. |
| `reference_valid` | There are live holders, the tag is current and the request is absent for a share or present for a read, release or detach. |
| `write_permitted` | The producer tag is current. The writer holds the sole reference and this generation has never been shared. |
| `page_reusable` | All previous references have been released and the new generation equals the previous one plus one. Widening the addition rules out wraparound. |
| `cow_cell` | The blocks differ. The retained and copied words both equal the original word. |
| `cow_issue` | Identifies which comparison failed, giving a change to the source word priority over a destination mismatch on the same comparison. |
| `detach_commit` | The two separately admitted transitions transfer one reference between distinct blocks for the same actor. The new page is private and all words have passed. |

The [independent reader](../src/triton_guard/_ownership_binding.py)
reconstructs the first diagnostic from the numeric returns as follows.

| Code | `owner_issue` | `cow_issue` |
| --- | --- | --- |
| 0 | `ok` | `ok` |
| 1 | `busy` | `source_changed` |
| 2 | `stale_generation` | `copy_mismatch` |
| 3 | `stale_write` | |
| 4 | `released` | |
| 5 | `duplicate_share` | |
| 6 | `not_holder` | |
| 7 | `shared_write` | |
| 8 | Missing history or an unrepresentable reference count. Stop without a certificate. | |

For a reuse, a skipped generation means the history is incomplete.
For an old allocation attempt, a live target takes precedence over a
stale tag. For an access, check its tag before the holder set. A write
from an earlier allocation yields `stale_write` even if its author no
longer holds the page.

The reader stages both halves of a detach. It counts a word only after
the synchronized observations and any still-valid earlier snapshot agree.
In the [short copy](../examples/ownership-model-fault.jsonl), the first
word passes and the second fails. The final `detach_commit` compares
one verified word with two required words and rejects the update.
Only a successful commit publishes the two new page states in the replay.

AnTT checks reference conservation on each admitted transition
using `old_count + new_membership = new_count + old_membership`.
The detach on block 5 contributes `2 + 0 = 1 + 1`. The new private
allocation on block 2 contributes `0 + 1 = 1 + 0`.

The [AnTT theorems](../rattle/theory/src/Lib.antt) also cover arbitrary
finite histories of a single page. `reference_balance` sums the local
conservation equations. The final count plus all pre-event membership
bits equals the initial count plus all post-event membership bits.
`frozen_generation` starts just after a share. If tags never decrease
and each same-generation step preserves a set read-only flag, the page
stays read-only whenever the final tag equals the starting tag. This
includes the case where every other holder has left.

The first allocation of each block establishes its generation. A trace
with only initial allocations, an explicit gap, missing source history,
a skipped generation or an incomplete snapshot yields `incomplete`.
All three vectors must cover exactly the positive declared word count.
Keep the extent fixed between snapshots until a write or reallocation.
Reusing a live target yields `busy`. A detach to the same block is
malformed. The checker validates the input shape even after a violation.

The observer uses a [separate two-word plan](../examples/plans/cow.jsonl)
for both executions. This detects a truncated declaration even when all
three arrays are shortened to match it. See the [coverage check](trace-proofs.md#check-an-independent-schedule)
to enforce this in CI.

## Follow a physical block across events

`page_chain` consumes the previous result for that block. Its high field
stores the generation. The low field counts outstanding writes and stays
zero for the original ownership format. File positions are one-based,
so a missing predecessor is distinct from the first event. Two operations
at the same scheduler step still have a strict order. The contract calls
`lease_guard` to check the allocation or the page's pending count. Reuse
requires zero references, no pending writes and the next generation.

A detach stages two state words at the same position, one per block.
The replay publishes both only after the copy checks and `detach_commit`
succeed. See the [finite-history proofs](../rattle/theory/README.md#state-across-events)
for the assumptions about page identity and membership across events.

## Scope

[Rattle](../rattle/src/lib.rt) specifies the scalar transitions for all
inputs in their domains. The [Python model](../src/triton_guard/ownership_model.py)
threads the predicted outputs into the next operation on each block and
cross-checks the affected state with the lifetime checker. It stores only
live aliases. The per-alias contract preserves all other aliases within a
generation, so the replay needs just the actor's bit for each update.
With formal checking enabled, the compiled driver must return the same
outputs for every occurrence of each call in the reconstructed recording. AnTT
checks the generated arithmetic claims.

The event loop, block selection, request numbering and association of
snapshots with events remain Python code. The contracts do not prove the
correctness of the entire recorder or GPU execution. Replay assumes a
complete recording, accurate protected extent and synchronized
observations in device order. It cannot detect writes outside the
observed prefix or changes that are reversed between observations.
Legacy write events carry an allocation generation but no individual
ticket ID. They cannot distinguish two legal writes from a repeated
completion of a single ticket in the same generation.
Use the [tickets model](ticket-model.md) to track each scheduled write,
verify its completion or cancellation and check that a page drains
before release.
