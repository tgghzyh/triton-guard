# Verify a speculative acceptance path and its final copy

A scheduler can choose an invalid branch and still copy the expected
slot for the last node. With parents `[-1, 0, 0, 2]`, candidate 3 follows
candidate 2. Accepting `[0, 1, 3]` breaks that edge. In row 1 with capacity
8, slot 11 is correct for candidate 3 but cannot repair the path.

## Check the recordings

Install the checkout with `python -m pip install .` and run from the
repository root. Use a fresh directory for each export.

```sh
triton-guard prove examples/speculation-model.jsonl --model speculation --out fresh \
  --coverage examples/plans/sglang.jsonl
triton-guard check-proof fresh --against examples/speculation-model.jsonl \
  --coverage examples/plans/sglang.jsonl --require-coverage

triton-guard prove examples/speculation-model-path.jsonl --model speculation --out branch
triton-guard check-proof branch --against examples/speculation-model-path.jsonl --expect path

triton-guard prove examples/rollback.jsonl --model speculation --out stale \
  --coverage examples/plans/sglang.jsonl
triton-guard check-proof stale --against examples/rollback.jsonl --expect stale_source \
  --coverage examples/plans/sglang.jsonl --require-coverage
```

These commands reconstruct the evidence in Python. Formal checking also
requires [AnTT and the compiled Rattle driver](../rattle/README.md).
Successfully checking a counterexample confirms its finding. To validate a
fix, record the new execution and require an `ok` finding.

| Recording | Expected finding | Decisive observation |
| --- | --- | --- |
| [Fresh](../examples/speculation-model.jsonl) | `ok` | Generation 7 closes without a copy. Generation 8 accepts `[0, 2]` and copies its own slot 10. |
| [Invalid branch](../examples/speculation-model-path.jsonl) | `path` | Node 3 names parent 2 while the previous accepted node is 1. |
| [Stale copy](../examples/rollback.jsonl) | `stale_source` | Row, path and slot are correct. The actual producer tag is 7 instead of 8. |

The fresh and stale traces come from the two alternatives in a
[controlled SGLang Mamba replay](rollback.md#run-two-rounds-on-cpu-with-the-sglang-kernel).
The harness deliberately selects an earlier snapshot in the stale case.
The [CPU interpreter results](results/rollback-cpu.json) show the next
output component changing from 52 to 20. The path example is synthetic.

## Capture and check two continuations

Follow the [pinned SGLang setup](../examples/README.md#run-the-sglang-mamba-kernel)
to get `after.py` in `$sources`. The first command uses the CPU interpreter.
For the second, use an available CUDA device, unset `TRITON_INTERPRET`,
and set `ANTT` and `RATTLE` to the trusted AnTT executable and compiled
replay driver.

```sh
python examples/sglang_rollback.py "$sources" --out cpu-rounds
python examples/sglang_rollback.py "$sources" --device cuda --out gpu-rounds \
  --antt "$ANTT" --rattle "$RATTLE"
```

Each run needs a new output directory. It saves `source-7.jsonl` and
`source-8.jsonl` with a certificate directory beside each file. Both
exports require the same [five-event plan](../examples/plans/sglang.jsonl).
The plan fixes the rows, requests, generations, candidate trees and
resolutions before observation. It leaves the actual slot and producer
tag out of the copy record. Keep your plan separate from the resulting
trace so a dropped event or changed selection can be detected.

The harness
checks the verify outputs, the entire candidate buffer including padding,
and that verification left the recurrent state unchanged. It keeps a
tagged snapshot of slot 10 from each round, copies each snapshot in turn
and checks the next output. Generation 7 should produce 20 and a
`stale_source` finding. Generation 8 should produce 52 and `ok`.
The stale selection is a controlled fault in the harness. In the JSON
report, check `results[].proof.full_check` to tell whether both formal
tools ran successfully. Omitting both tool paths runs Python checks only.

## Trace requirements

Use the [rollback events](rollback.md#event-contract). Keep the same
capacity throughout one pool. Record events in observation order, including
within each scheduler step. Use unsigned 32-bit row IDs, steps, generation
tags, capacity and accepted node IDs. A flattened slot fits in 64 bits.
A parent of −1 denotes the state before drafting. Every other parent
index must precede its child. Several roots are allowed.

Rows may interleave. The next use of a physical row needs a strictly
newer generation and a closed previous round. Skips such as 7 to 13
are valid. Repetition, decreasing tags and wrap from 4294967295 to 0
are stale. Empty acceptance closes the round immediately.
Nonempty acceptance requires exactly one final
copy. Capture `source_generation` from the actual selected snapshot.
A missing verify, resolution, required copy or producer tag at the
correct slot leaves insufficient evidence. A wrong slot on its own
already contradicts the expected address.

## What Rattle checks

The [library](../rattle/src/lib.rt) checks these decisions for the values
supplied by the [trace extractor](../src/triton_guard/speculation_model.py).

| Contract | Required relation |
| --- | --- |
| `strictly_newer` | Row reuse requires the proposed generation to exceed the prior generation, in recorded order. |
| `round_action` | The alias and generation match the active row and the operation matches its phase. Closed rows admit no action. |
| `accepted_edge` | The candidate is live, the parent precedes the candidate and it is the previous accepted node. Code 0 represents the pre-draft state. Candidate i has code i + 1. |
| `extend_path` | From the previous code, return the new child's code if the edge is valid. It must strictly increase and stay within the live count. Stop on zero. |
| `advance_round` | Compute the proposed phase from the previous phase, action and terminal code. Resolve an empty path directly to closed. Require one copy for a nonempty path. |
| `resolution_complete` | Empty acceptance requires zero copies. A nonempty path requires one. |
| `slot_in_draft` | The observed slot lies in the physical row's live interval. After empty acceptance, this distinguishes a rolled-back state from an unrelated copy. |
| `selected_slot` | A nonzero terminal code selects slot `row * capacity + code - 1` using wide arithmetic. |
| `copy_matches` | The copy uses the current generation and slot `row * capacity + last_accepted`. |
| `commit_copy` | Only the copy phase, a live terminal code, the correct owner, matching event and producer generations, and the selected slot together close a tagged copy. Any mismatch rejects the commit. |

For the fresh recording, the path `[0, 2]` advances the code from 0 to
1 to 3. Resolution changes phase 0 (awaiting resolution) to phase 1
(awaiting a copy). The selected slot is `1 * 8 + 3 - 1 = 10`.
`commit_copy` returns phase 2 (closed) for source generation 8. Substituting
generation 7 leaves the slot unchanged and returns 3 (invalid).
An absent producer tag never creates a synthetic commit.

AnTT checks concrete equalities and inequalities for event order,
bounds, encoded links, generation tags and addresses. For 7 to 8 it
checks `7 < 8`. For 8 to 7 it checks `7 < 8 + 1` and `Equal 8 (7 + 1)`.
For 7 to 7 it checks `Equal 7 7`.

The Python extractor proposes an ordered sequence of calls and results.
A [separate reader](../src/triton_guard/_speculation_binding.py) reconstructs
each input from the recorded events and earlier return values. It checks
that the selected code from one edge becomes the previous code for the
next edge, and that the terminal code, phase, owner and tags reach the
commit together. The compiled driver recomputes the local results during
formal checks. The Python record readers and the ordering of these calls
remain part of the trusted implementation.

The [tests](../tests/test_speculation_model.py)
compare those decisions with a backwards ancestry walk over 8,407
forest and selection pairs with one to four live nodes.

A generation mismatch establishes a discrepancy in the supplied tags.
To require evidence of the earlier producer too, use the
[stale-source certificate](state-proof.md). Neither the tag check nor a
valid path establishes what the GPU stored, how the sampling policy chose
a node, or whether the model output is numerically correct.
