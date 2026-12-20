# Check how an old generation reached a reused slot

A generation tag tells you which allocation or speculative round produced
a value. A late write can refer to a valid block. A stale copy can select
the right slot. A witness identifies the earlier use of that same storage
and the later operation that still names the old generation.

## Try two failures on a CPU

Run these commands at the root of this checkout with Python 3.10 or newer.
Use fresh output directories. Both examples use synthetic metadata.

```sh
python -m pip install .
triton-guard minimize --out late-write
triton-guard certify --bundle late-write --out write-proof
triton-guard verify-proof write-proof --json

triton-guard minimize examples/rollback.jsonl --out old-snapshot
triton-guard certify --bundle old-snapshot --out copy-proof
triton-guard verify-proof copy-proof --json
```

The default check reconstructs the evidence in Python. To check the
generated arithmetic goals with AnTT and run the Rattle implementation,
set `ANTT_BIN` and `RATTLE_BIN` to absolute paths to your own trusted
[tools](proofs.md#run-the-formal-checks), then run

```sh
triton-guard verify-proof write-proof --against examples/lifetime.jsonl \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal --json
triton-guard verify-proof copy-proof --against examples/rollback.jsonl \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal --json
```

Both results must have `full_check` set to `true`. Review aliases,
page IDs and event timing before sharing a report.

## Read a witness

The indices below count events starting at zero in the **reduced trace**.
File order distinguishes operations that share a scheduler step.

| Observation | [KV page lifetime](lifetime.md) | [Speculative rollback](rollback.md) |
| --- | --- | --- |
| Old producer | Event 0 gives block 5 to `r0` in generation 1. | Event 0 produces four candidates in row 1 of generation 7. |
| Transition | Event 1 drops the last reference. Event 2 allocates the block to `r1` in generation 2. | Event 1 rejects the draft. Event 2 opens generation 8. Event 3 accepts the path `[0, 2]`. |
| Failure | Event 3 writes block 5 with the tag from generation 1. | Event 4 copies slot 10 with the tag from generation 7. |
| Arithmetic | One reuse advances the generation from 1 to 2. The write carries the smaller tag. | Candidate 2 exists in both rounds. Its slot is `1 × 8 + 2 = 10`. The source tag 7 precedes the expected tag 8. |

For the page example, the witness checker follows allocations, references,
retirements and copy-on-write detachments in one pool. The original writer
must have received an exclusive allocation. Sharing makes that generation
read-only. Reallocation requires all holders to release the page and the
tag to advance by one. The witness counts subsequent allocations of this
block, including detach destinations.

For the copy example, every accepted edge must follow a recorded parent.
The copy must name the final accepted candidate in the same physical row.
The earlier round must contain that candidate index even if its draft was
rejected. Row generations can skip numbers. Changing the last
`source_generation` in a copy of the input to 8 makes the rollback check
pass and removes the stale-source witness.

To see the effect on the next step, run the [SGLang CPU experiment](rollback.md#run-two-rounds-on-cpu-with-the-sglang-kernel).
It takes snapshots of slot 10 during both rounds, then injects a stale
copy in one continuation. In the [recorded experiment](results/rollback-cpu.json)
the next output component changes from 52 to 20. This comparison exercises
the kernel separately from the arithmetic proof.

## Scope of the claim

The [extractor](../src/triton_guard/state_proof.py) checks the metadata
independently of the replay checker. It requires a history ending at the
reported failure. A stale tag can reproduce a diagnostic even when the
recording starts too late to identify the producer. In that case, capture
the earlier allocation or verify round before requesting a certificate.

AnTT checks arithmetic over the extracted numbers, including event order,
generation inequality, page reuse counts or candidate bounds and slot
arithmetic. Identity, event interpretation and the mapping from trace to
numbers rely on the extractor. The recorder must supply the tag retained
by the actual producer and the observed order of operations. To establish
what a GPU stored, use synchronized buffer and output comparisons.
