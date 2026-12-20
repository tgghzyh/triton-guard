# Verify a speculative acceptance path and its final copy

A scheduler can choose an invalid branch and still copy the expected
slot for the last node. With parents `[-1, 0, 0, 2]`, candidate 3 follows
candidate 2. Accepting `[0, 1, 3]` breaks that edge. In row 1 with capacity
8, slot 11 is correct for candidate 3 but cannot repair the path.

## Check the recordings

Install the checkout with `python -m pip install .` and run from the
repository root. Use a fresh directory for each export.

```sh
triton-guard prove examples/speculation-model.jsonl --model speculation --out fresh
triton-guard check-proof fresh --against examples/speculation-model.jsonl

triton-guard prove examples/speculation-model-path.jsonl --model speculation --out branch
triton-guard check-proof branch --against examples/speculation-model-path.jsonl --expect path

triton-guard prove examples/rollback.jsonl --model speculation --out stale
triton-guard check-proof stale --against examples/rollback.jsonl --expect stale_source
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

## Trace requirements

Use the [rollback events](rollback.md#event-contract). Keep the same
capacity throughout one pool. Record events in observation order, including
within each scheduler step. Use unsigned 32-bit row IDs, steps, generation
tags, capacity and accepted node IDs. A flattened slot fits in 64 bits.
A parent of −1 denotes the state before drafting. Every other parent
index must precede its child. Several roots are allowed.

Rows may interleave. The next use of a physical row needs a strictly
newer generation and a closed previous round. Empty acceptance closes
the round immediately. Nonempty acceptance requires exactly one final
copy. Capture `source_generation` from the actual selected snapshot.
A missing verify, resolution, required copy or producer tag at the
correct slot leaves insufficient evidence. A wrong slot on its own
already contradicts the expected address.

## What Rattle checks

The [library](../rattle/src/lib.rt) checks these decisions for the values
supplied by the [trace extractor](../src/triton_guard/speculation_model.py).

| Contract | Required relation |
| --- | --- |
| `round_action` | The alias and generation match the active row and the operation matches its phase. Closed rows admit no action. |
| `accepted_edge` | The candidate is live, the parent precedes the candidate and it is the previous accepted node. Code 0 represents the pre-draft state. Candidate i has code i + 1. |
| `resolution_complete` | Empty acceptance requires zero copies. A nonempty path requires one. |
| `copy_matches` | The copy uses the current generation and slot `row * capacity + last_accepted`. |

AnTT checks concrete equalities and inequalities for event order,
bounds, encoded links, generation tags and addresses. The Python layer
maps aliases, reads each parent from the recorded tree, orders events
and combines the local decisions. The [tests](../tests/test_speculation_model.py)
compare those decisions with a backwards ancestry walk over 8,407
forest and selection pairs with one to four live nodes.

A generation mismatch establishes a discrepancy in the supplied tags.
To require evidence of the earlier producer too, use the
[stale-source certificate](state-proof.md). Neither the tag check nor a
valid path establishes what the GPU stored, how the sampling policy chose
a node, or whether the model output is numerically correct.
