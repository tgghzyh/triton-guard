# Inspect an unfamiliar cache trace

Use `triton-guard inspect PATH` when you have a recording and want to know
what it contains, which check applies and where to look next. The command
reads JSON Lines once, on a CPU. It leaves the input unchanged.

## Try it from an installation

Generate the built-in delayed-write example in a new directory, then inspect
its trace. These commands work outside the source checkout.

```sh
triton-guard minimize --out late-write
triton-guard inspect late-write/trace.jsonl
```

The first command creates a four-event reproduction. The second returns 1.
Request `r0` scheduled a write to block 5, released it, then wrote after the
block changed owners. Check whether the allocator can recycle a page before
its pending writes finish.

## Recognize a recording

| Input | Selected command | Additional summary |
| --- | --- | --- |
| [Batch trace](vllm.md) | `replay` | Total request rows, planned write slots, pool size and block size |
| [Page history](lifetime.md) | `lifetime` | Operation counts, including any gaps |
| [Speculative rounds](rollback.md) | `rollback` | Operation counts and slots per row if a verification was observed |

For consecutive append-only batches with fixed page assignments, run
[`continuity`](continuity.md) separately to check prefix history.
Inspection uses the per-batch checker for all batch recordings.

In a checkout, try the [two-batch recording](../examples/vllm-trace.jsonl).

```sh
triton-guard inspect examples/vllm-trace.jsonl
```

```text
replay  records 2  requests 2  steps 0..1
rows 4  write slots 8  8 blocks x 4 slots
step 1  request r1  SLOT  row 1, token 0, slot_mapping[3]  expected slot 12, got 16
Compare the table and slot mapping in the same request order at this step.
```

Two request aliases appear in both batches, producing four rows in total.
The final batch points `r1` at the first slot of block 4. The supplied
table places it in block 3. The example deliberately injects this error.

## Use in a pipeline

```sh
triton-guard inspect capture.jsonl --json
triton-guard inspect - --json < capture.jsonl
```

The JSON object retains the selected command's diagnostic fields, including
`ok` and `kind`. It adds `command`, `summary` and a human-readable `hint`.
Use the diagnostic fields for automated decisions. Counts include all
validated records, even those after the first finding. `requests` counts
distinct aliases. `first_step` and `last_step` give the observed range.
For batches, `num_blocks` or `block_size` is null if that value varies.

| Exit | Meaning | Next step |
| ---: | --- | --- |
| 0 | The recorded metadata passed the selected check. | Use the same check on a fresh capture after a change. |
| 1 | The trace shows a disagreement. | [Reduce the failure](reproduce.md) with `triton-guard minimize capture.jsonl --out repro`. |
| 2 | A valid trace produced `incomplete`. | Use the hint to capture the missing evidence. |
| 2 | Input is empty, malformed, unreadable or mixed. | Read the diagnostic on stderr. No report is printed, even with `--json`. |

Each file must contain one kind of recording. For independent records use
`triton-guard batch` for layouts, `triton-guard paged` for KV batches or
`triton-guard speculative` for single-round state copies. Inspection relies
on the recorded metadata. It cannot confirm which memory the GPU touched.
