# Verify KV cache scatter at word granularity

A correct slot number does not guarantee a correct write. A kernel can
store the wrong bits, skip a lane or damage a neighboring slot. The
`scatter` model checks a sequence of instrumented launches against a
complete readback of a small cache pool. It checks both the destination
and the 32-bit pattern of every word, including words that should remain
untouched.

## Replay a recording

The [three-launch example](../examples/scatter.jsonl) uses 12 slots with
two words per slot. At step 0, the first token targets slot 11. Its words
land at addresses 22 and 23. The second token targets slot 0. The third
token is padding and must issue no stores. Slot 11 is written again in a
later launch, which is allowed.

From the repository root, use fresh output paths. The following commands
export the arithmetic claims and check the binding to the trace and the
[separate schedule](../examples/plans/scatter.jsonl) in Python.

```sh
triton-guard prove examples/scatter.jsonl --model scatter \
  --coverage examples/plans/scatter.jsonl --out scatter-proof
triton-guard check-proof scatter-proof --against examples/scatter.jsonl \
  --model scatter --coverage examples/plans/scatter.jsonl --require-coverage
```

For formal replay, point the variables at the absolute paths of the
[AnTT executable and compiled Rattle driver](../rattle/README.md).

```sh
triton-guard check-proof scatter-proof --against examples/scatter.jsonl \
  --model scatter --coverage examples/plans/scatter.jsonl --require-coverage \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal
```

Require `evidence matched`, `coverage matched`, `AnTT passed` and
`Rattle passed`. A missing tool never counts as a formal pass.

## Capture an instrumented kernel

Install PyTorch and Triton in a suitable environment. The
[diagnostic kernel](../examples/capture_scatter.py) uses synthetic
values. Start with the Triton interpreter. Width 6 exercises a partial
tile. Here the second launch deliberately flips one bit at the intended
address.

```sh
python examples/capture_scatter.py --device cpu --width 6 \
  --case value_mismatch --out bit-flip
triton-guard verify-trace bit-flip/trace.jsonl --model scatter \
  --coverage bit-flip/plan.jsonl --require-coverage --expect value_mismatch \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
```

For a clean device recording, run the capture with `--device cuda --case ok`
in an isolated test on an available GPU. Use a new directory and expect
`ok`. The other diagnostic variants exercise `missing_write`,
`wrong_address` and `untouched_changed`. Matching a requested failure
confirms that the checker identified it. Record a clean run to test a fix.

## Recording contract

Use one JSON object per launch, with exactly the fields below. Store arrays
as flat JSON lists in row-major order. The pool shape stays fixed. Step
numbers must advance by one. Each `before` must equal the previous
`after` bit for bit.

| Field | Meaning |
| --- | --- |
| `step` | Unsigned 32-bit launch index |
| `num_blocks`, `block_size`, `width` | Positive 32-bit counts of blocks, slots per block and words per slot |
| `slot_mapping` | One physical slot per token, or −1 for a padded token |
| `source` | Input words in token order, including padding, exactly `len(slot_mapping) * width` entries |
| `addresses` | One observed physical word address per source lane, or −1 if no store issued |
| `before`, `after` | Synchronized full-pool snapshots of `num_blocks * block_size * width` words each |

All values other than the two masking sentinels are unsigned 32-bit
integers. Preserve raw bits when reading signed tensors. Avoid floating
point conversion, including for signed zeros and NaN payloads. Use
synthetic values in public traces because a full cache readback can
contain sensitive data.

For token `t` and lane `j`, the intended operation reads word
`t * width + j` and stores it at `slot_mapping[t] * width + j`. Capture
the address actually used by the store under its actual mask. Recomputing
the intended address on the host would hide routing faults. An independent
coverage file contains only `step`, the three dimensions and
`slot_mapping`. It binds the schedule, including padding and the tail
after any failure. The source data and readbacks remain observations.

## How to interpret a finding

| Finding | First contradiction |
| --- | --- |
| `state_mismatch` | A word changed between consecutive launches |
| `slot_out_of_bounds` | The planned slot does not exist |
| `unexpected_write` | A padding lane reported a store |
| `missing_write` | An active lane reported no store |
| `wrong_address` | A lane reported a different address |
| `duplicate_write` | Two active sources claim the same destination in one launch, even with identical values |
| `value_mismatch` | A claimed destination differs from its source bits |
| `untouched_changed` | An unclaimed word differs from its initial bits |

The checker validates the shape of the whole recording first. It checks
continuity before routing, then walks source lanes in token order. An
invalid route or duplicate prevents applying that launch. With valid
routes, the checker visits every pool word and reports the lowest
mismatching address. It stops at the first failing launch.

## Formal scope

The [Rattle functions](../rattle/src/lib.rt) connect the stages.
`scatter_route` checks the address and mask. `scatter_claim` admits a
writer only into a free cell and returns a receipt containing the
one-based source index and its value. `scatter_word` reconstructs the
expected payload from the receipt, or preserves the initial bits of a
free cell. `scatter_effect` checks the observed result. Receipts reset at
each launch. The [independent reader](../src/triton_guard/_scatter_binding.py)
uses the recorded addresses to assign receipts and recovers their source
positions during readback. The [AnTT proofs](../rattle/theory/README.md#cache-scatter)
show address bounds and the exact final state for any finite sequence of
distinct admitted stores satisfying the single-store update rule.

Python still extracts and orders events. This evidence assumes faithful
instrumentation and synchronized snapshots, with one instrumented store
opportunity per source lane and no concurrent writers. A store omitted
from instrumentation that restores or preserves the original bits can
escape detection. These checks describe the observed launches. They do
not prove the generated GPU machine code, the absence of races in another
execution or the model's numerical accuracy. Use small complete pools.
The proof budget counts both source lanes and every word of each snapshot.
