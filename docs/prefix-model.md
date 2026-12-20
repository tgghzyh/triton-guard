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

## What each layer checks

The [Python model](../src/triton_guard/prefix_model.py) validates every
batch using the [worker format](vllm.md) and indexes contiguous runs of
recorded slots by physical page. Each time an alias returns, the model
compares its old and resumed page tables, then searches intervening writes
on the retained pages. It visits page ranges without expanding cached
tokens. Repeated physical pages cover nested prefixes, so a write counts
only once per owner.

For each resume, the [Rattle library](../rattle/src/lib.rt) checks the
following obligations.

- `same_slot` compares the final live offset of each retained logical page.
  With a fixed positive capacity, distinct physical pages have disjoint
  slot ranges.
- `prefix_conflict` checks page equality, distinct aliases, strict ordering
  between observations and interval overlap. `physical_slot` recomputes the
  first slot of the intervening write range.
- `prefix_transition` accepts exactly when the step increases, the new
  prefix equals the old length, the length does not shrink, and the
  reported remap and overwrite counts are both zero. The overwrite count
  covers writes to retained live slots, including repeated writes.

Concrete AnTT goals check arithmetic such as step order, append length,
page bounds, slot calculations and overlaps. Checking a failing witness
confirms the recorded violation. Use a new recording to evaluate a fix.
The default commands above reconstruct evidence in Python. Formal replay
also requires trusted tools from the [Rattle build](../rattle/README.md).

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
Step numbers, lengths, pool dimensions and transition counts must fit
unsigned 32-bit integers. Slot addresses use 64 bits.

The recorder, grouping of slot ranges, alias encoding, counts and witness
selection are trusted inputs to the contracts. A record describes planned
writes. To know which bytes the device stored, compare actual buffers.

The [tests](../tests/test_prefix_model.py) check 720 two-page combinations
against literal slot sets. They also replay 20 [vLLM recordings](vllm-runs.md)
with 900 observed transitions. These finite checks exercise extraction and
boundary cases separately from the proofs of the Rattle functions.
