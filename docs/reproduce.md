# Share a cache failure without sending a model

A worker test records two batches. One slot is wrong. A maintainer wants
the offending request and a command that reproduces the finding. From a
checkout with Python 3.10 or newer, run

```sh
python -m pip install .
triton-guard minimize examples/vllm-trace.jsonl --out repro
python -B -S repro/test_repro.py
```

The [example](vllm.md) injects a stale mapping in a CPU harness. Its four
request rows shrink to one. The slot before and after reduction still
points at 16 where the table requires 12. The retained JSON line is

```json
{"block_size":4,"block_table":[[3]],"lengths":[1],"num_blocks":8,"prefix_lengths":[0],"requests":["r1"],"slot_mapping":[16],"step":1,"version":1}
```

The recipient needs Python 3.10+ only. The `-S` flag skips site packages.
The test succeeds when the checker finds the **same diagnostic**. Try
changing 16 to 12 in a copy. The assertion now fails because the diagnostic
is gone. To check a fresh capture after a fix, run `triton-guard replay`
on that capture or use the [CI action](ci.md). Those checks expect clean
input and return 1 on a mismatch.

## Choose a trace

| Input to `minimize` | How to collect it | What a failure means |
| --- | --- | --- |
| No path | Built-in six-event demo | An old write completed after its KV block changed owners. |
| No path with `--continuity` | Built-in three-step demo | Another request wrote to a paused request's prefix. |
| [Batch trace](../examples/vllm-trace.jsonl) | [Observe a supported vLLM worker](vllm.md) or use `TraceWriter` | The planned writes conflict with the recorded table, a prefix or another write. |
| [Consecutive batches](../examples/prefix-overwrite.jsonl) with `--continuity` | [Record all steps](continuity.md) with stable pages and append-only requests | An alias resumed at a different length, changed pages or kept an overwritten prefix. |
| [Page history](../examples/lifetime.jsonl) | [Record allocations, shares and writes](lifetime.md) | A recorded operation violates the ownership or generation rules. |
| [Speculative rounds](../examples/rollback.jsonl) | [Record verify, resolve and copy operations](rollback.md) | A copy used the wrong state or the trace violates the round protocol. |

```sh
triton-guard minimize --out late-write
triton-guard minimize examples/rollback.jsonl --out old-snapshot --json
```

Pass one trace type per file or use `-` for standard input. Supply a new
directory under an existing parent. A successful export returns 0. Invalid
input, a clean trace, an incomplete first finding or an existing destination
returns 2. The Python equivalent is `minimize(path, out, budget=256)`.
Use `None` as the path for the demo.
For a complete batch recording, pass `continuity=True` with an explicit
input path to enable cross-step checks.

## What to send

- `trace.jsonl` contains the reduced input. A recipient with a trusted
  installation can inspect and replay this file alone.
- `report.json` records the original and reduced diagnostics, sizes, trial
  count and whether the budget was exhausted. Since 1.2 it includes a
  [digest of all events](proofs.md#review-someone-elses-evidence) for
  `verify-proof --against`, including those absent from the reduced trace.
- `test_repro.py` runs a standard-library test using the bundled
  `guard_snapshot` modules. Keep the whole directory and license together
  for offline use. Review executable files received from others before use.

Request aliases, lengths, page IDs and access patterns can still be sensitive.
Review these fields before attaching a trace to an issue. Use the capture
helpers to assign aliases. Never put real request IDs in alias fields.

## What reduction preserves

Every record is validated before reduction, including the tail after the
first fault. For batch traces the tool keeps the failing batch and the
participating requests, then rebuilds the flattened slot list in order.
Local row numbers and slot-list indices can change. Request aliases, token
positions, physical slot values and the kind of failure must match.

For cross-step findings the reducer retains a consecutive window from
the previous observation through the conflicting step. It preserves
the evidence of any intervening write and rechecks the diagnostic.

For page histories and speculative rounds the tool finds the failing
prefix, then tries to isolate the relevant row or block history. It follows
page dependencies through detach operations before trying to remove groups
of events and individual events.
It retains an observed producer for a stale write or copy. It replays
each candidate against the complete first diagnostic. The final check
runs even if the trial budget runs out. Use `--budget 512` for more attempts.

The tool reads the input into memory. It can leave extra records and
does not guarantee the smallest possible trace. It reproduces a metadata
disagreement. Reproducing runtime behavior still requires the original
integration and an independent observation of the actual operation.

## Recheck a bug report without running the attached code

Ask the reporter for just `report.json` and `trace.jsonl` from the same
`minimize` directory. Save both files in a directory called `incoming`.
From your own trusted environment, outside that directory, run

```sh
triton-guard verify incoming
triton-guard verify incoming --json
```

For the two-batch example above, expect

```text
REPRODUCED  replay  slot  step 1  request r1
```

The command reads the two data files, checks their structure and uses your
installed checker. It ignores the attached Python files and leaves the
directory unchanged. It refuses symbolic links for the two input files.
The comparison uses the reduced coordinates because removing unrelated
requests can change local row numbers.

| Exit | Result | Interpretation |
| ---: | --- | --- |
| 0 | `reproduced` | The installed checker found the same failure, including all reported coordinates and values. |
| 1 | `changed` | The first finding changed or the trace now passes. Inspect the expected and observed values. |
| 2 | `incomplete` | Evidence is missing. Request a fresh capture with the necessary events and producer tags. |
| 2 | Input error on stderr | A data file is missing, malformed or inconsistent with the report. |

With `--json`, a valid result includes `ok`, `kind`, `command`, `expected`
and `observed`. The top-level `ok` means the failure was reproduced. In
Python, use `from triton_guard.verify import verify_bundle` and
`verify_bundle("incoming").require_ok()`.

Verification checks whether the recorded discrepancy is reproducible.
It cannot establish where the trace came from or how the device behaved.
To evaluate a fix, run [inspect](inspect.md) on a fresh capture and require
exit 0.
