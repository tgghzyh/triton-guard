# Verify a prefix across an append-only recording

A request can pause with a partially filled last page. An intervening
write to a free slot on that page leaves the prefix intact. A write one
slot earlier can destroy it. The distinction depends on the old length,
the physical pages and the order in which the requests appear.

## Try both cases

From the repository root, install this checkout and use fresh directories.

```sh
python -m pip install .
triton-guard prove examples/prefix-model.jsonl --model prefix --out kept
triton-guard check-proof kept --against examples/prefix-model.jsonl
triton-guard prove examples/prefix-model-bad.jsonl --model prefix --out overwritten
triton-guard check-proof overwritten --against examples/prefix-model-bad.jsonl --expect prefix_overwrite
```

The [passing example](../examples/prefix-model.jsonl) and
[counterexample](../examples/prefix-model-bad.jsonl) use four slots
per page. Each batch agrees with its own block table.

| Step | Recorded request | Slots and retained state |
| --- | --- | --- |
| 0 | `r0` | Appends to slots 12, 13 and 14 on page 3. |
| 1 | `r0` | Appends to 15, 4 and 5. It now uses all of page 3 and offsets 0 and 1 of page 1. |
| 2 | `r1` | The passing trace targets slot 6. The failing one targets slots 5 and 6. |
| 3 | `r2` | Targets slot 0 on an unrelated page. |
| 4 | `r0` | Resumes from length 6 and appends to slots 6, 7 and 8, adding a third page. |

At step 4, the old prefix of `r0` includes slot **1 × 4 + 1 = 5**.
The write to slot 6 falls just outside the prefix. Only the second trace
has a `prefix_overwrite` finding. Step 4 is when the conflict becomes
observable. The conflicting write was planned at step 2. A request that
never returns could already have finished.

To replay the contracts, follow the [tool setup](trace-proofs.md#build-and-check-the-tools)
and run the same check with both executables. For the failing example,
expect `kind=prefix_overwrite`, `step=4` and `full_check=true`. A successful
check confirms that the evidence supports the expected finding.

```sh
triton-guard check-proof overwritten --against examples/prefix-model-bad.jsonl \
  --model prefix --expect prefix_overwrite \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal --json
```

## Compare the plan with PyTorch writes

With PyTorch installed, run the [marker experiment](../examples/observe_prefix.py)
in a fresh directory. CPU is the default. To repeat on an available GPU,
use `--device cuda` and a different directory. Add both `--antt "$ANTT_BIN"`
and `--rattle "$RATTLE_BIN"` for formal replay.

```sh
python examples/observe_prefix.py --out markers
```

The owner fills ten slots on pages 5, 2 and 6, pauses for two batches,
then appends three slots at step 3. Each batch uses the recorded indices
to write distinct integers into a 32-slot tensor. The script synchronizes
CUDA before each readback and checks the entire pool against a host copy.

To exercise vLLM's `reshape_and_cache_flash` CUDA operator, run this on
an idle, compatible GPU with vLLM installed.

```sh
python examples/observe_prefix.py --device cuda --backend vllm --out kv-stores
```

This variant writes separate FP16 K and V tensors with two heads and 64
channels each. The host checks all 32 slots in both tensors after every
batch, including untouched slots. The snapshots display the first key
channel. The [recorded experiment](results/verification-2.md) uses synthetic
data and the vLLM operator directly.

| Recording | Step 1 writes | Step 2 writes | Expected prefix changes |
| --- | --- | --- | --- |
| `markers/clean.jsonl` | 26, 27 | 16, 17 | None |
| `markers/negative.jsonl` | 25, 26, 27 | 8, 9 | Slot 25, then slots 8 and 9 |

Inspect `cases.negative.observation.snapshots` in the JSON output. Each
row lists the ten original slots in logical order after one batch.
Slot 25 changes from 109 to 200 at step 1. Slots 8 and 9 change at
step 2. They appear earlier in the table, but slot 25 is the first
conflict. Both traces pass the individual batch checks. The owner must
resume before the history check can diagnose the overwrite.

The output directory also holds `clean/` and `negative/` proof bundles.
Each check requires its own static [clean](../examples/plans/prefix-clean.jsonl)
or [negative](../examples/plans/prefix-negative.jsonl) schedule. These list
the expected rows, lengths and pool geometry without prescribing physical
pages or slots. Marker observations are a separate experimental check on
this synthetic tensor and stay outside the recorded worker data.

```sh
triton-guard check-proof markers/negative --against markers/negative.jsonl \
  --model prefix --expect prefix_overwrite --require-coverage \
  --coverage examples/plans/prefix-negative.jsonl
```

## What each layer checks

The [Python model](../src/triton_guard/prefix_model.py) validates every
batch using the [worker format](vllm.md) and indexes contiguous runs of
recorded slots by physical page. Each time an alias returns, the model
compares its old and resumed page tables, then searches intervening writes
on the retained pages. It visits page ranges without expanding cached
tokens. Repeated physical pages cover nested prefixes, so a write counts
only once per owner.

### Writes within one batch

The [Rattle library](../rattle/src/lib.rt) checks each individually valid
batch in the recording, including batches following a history violation.
First collect the widths of all protected prefixes in that batch. Then
check the writes. A row later in the batch can already own an offset
that an earlier row is about to overwrite.

- `prefix_protected` folds one table entry into a per-page maximum.
  For page size `s`, row prefix `p` and logical page `j`, this entry
  protects the first `min(s, max(0, p - j × s))` slots of its physical
  page. The union of any number of such ranges is their longest range.
- `prefix_mapped` checks that the position lies in the appended interval,
  that the logical page and offset recover that position, and that the
  table's physical page and the **same offset** recover the observed slot.
  Both physical page and slot must be in the pool. The offset must be at
  or beyond the protected width.
- `prefix_ordered` checks strict increase between every adjacent pair
  after sorting all destinations within one batch, retaining duplicates.
  This rules out duplicate writes even when the two writers are far apart
  in request order. The next batch may legally reuse the same slot.

For example, the write in step 2 of the passing example is position 2
in a row mapped to page 1. A different row with table `[4, 1]` could
write position 6 to the **same** slot 6. Their logical page numbers are
0 and 1. The Rattle arguments distinguish these writes. The generated
AnTT facts include both the logical and physical address calculations.

A [second pass](../src/triton_guard/_prefix_binding.py) walks each row
by page, reconstructs the protected ranges from the number of full and
partial pages, and compares the quotient and remainder of every recorded
slot to the expected page and offset. It checks that the number of
distinct destinations equals the number of writes. Neither pass expands
the cached prefix into individual slots.

### Resumes across batches

For each resume, two counters start at zero. Each update takes the previous
result as input. The second pass groups recorded slots by adjacency,
checks command order and carries each predicted result forward to its next
use. Formal replay recomputes each operation and stops the history check
at the first failed resume.

- `prefix_extent` computes the live length of each old page as
  `min(page_size, old_length - page_base)`. At step 4 the second page
  holds `min(4, 6 - 4) = 2` cached slots.
- `prefix_remap_total` adds one for each changed or missing page entry.
  A separate presence flag distinguishes a missing entry from page zero.
- `same_slot` compares the final live offset of each retained logical page.
  With a fixed positive capacity, distinct physical pages have disjoint
  slot ranges.
- `prefix_conflict` checks page equality, distinct aliases, strict ordering
  between observations and interval overlap. `physical_slot` recomputes the
  first slot of the intervening write range.
- `prefix_hit_total` adds the size of the intersection of the write
  `[start, stop)` and the live range `[0, cached)`. For the failing example
  `[1, 3)` intersects `[0, 2)` in one slot. For the passing example
  `[2, 3)` contributes zero. Repeated writes count separately.
- `prefix_earlier` compares a hit with the earliest hit seen so far by
  step, then by index in that batch's slot mapping. The initial bound
  is `(resume_step, 0)`. All intervening writes precede that step.
- `prefix_transition` accepts exactly when the step increases, the new
  prefix equals the old length, the length does not shrink, and the
  resulting remap and overwrite counts are both zero.
- `prefix_diagnosis` selects the finding in priority order. A changed
  prefix length yields `prefix_length`. Otherwise any remap yields
  `page_changed`, even if another stable page was overwritten. An
  overwrite alone yields `prefix_overwrite`. Otherwise the result is
  `ok`. The independent reader checks both the kind and the failing step.

For each request, `prefix_entry` records the first observed step and
length in one 64-bit word. A later `prefix_chain` consumes that word,
checks the alias and requires the sum of extents supplied by the replay
to match the prior length. It calls `prefix_transition` with the
observed remap and overwrite counts. A successful resume returns a strictly
larger word. A failed resume returns the prior word and stops the history.
Even the maximum step and length can be represented. The
[growth theorem](../rattle/theory/README.md#state-across-events) sums
the appended widths across an arbitrary number of successful resumes.

Concrete AnTT goals check arithmetic such as step order, append length,
page bounds, slot calculations, counter updates and witness order.
The default commands reconstruct evidence in Python. Use a new recording
to evaluate a fix.

The first disagreement is ordered by resume step and row. Within a row,
length takes precedence over page changes, then overwrites. Among
overwrites, the earliest write step wins, with recorded slot order
breaking ties. The result must agree with the independent streaming
[continuity check](continuity.md). A missing batch, changed geometry,
invalid individual batch or absence of any nonempty resume prevents a
clean proof. The whole trace is validated before the analysis stops at
the first disagreement.

## Assumptions and controls

Record consecutive batches from one pool with stable pseudonyms. Use this
model for append-only growth where prior pages stay mapped. Relocation,
copy-on-write, preemption and rollback need separate evidence. A first
observation can include an existing prefix whose origin remains unknown.
Step numbers, slot indices within a batch, lengths, pool dimensions and
transition counts must fit unsigned 32-bit integers. Slot addresses and
counter additions use 64 bits. A count outside the transition range stops
the check before it can wrap.

Python still selects the table entries and spans, sorts destinations,
links updates and maps the earliest hit back to its writer. Correct recording,
stable alias encoding and complete extraction remain assumptions. A request
that never resumes supplies no evidence of reuse. A record describes planned
writes. To know which bytes the device stored, compare actual buffers.

The [tests](../tests/test_prefix_model.py) check 720 two-page combinations
against literal slot sets. They also replay 20 [vLLM recordings](vllm-runs.md)
with 900 observed transitions. These finite checks exercise extraction and
boundary cases separately from the proofs of the Rattle functions.
