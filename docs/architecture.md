# Triton Guard architecture

## From instrumentation to a verdict

1. An [adapter](framework-capture.md) records a worker's decisions. A
   separate input can specify the intended schedule. Keep the original
   recordings with the test owner.
2. The Python model emits an ordered list of concrete Rattle calls, a
   predicted finding, and arithmetic facts. A second reader checks the
   list against the observations. The [distributed reader](../src/triton_guard/_collective_binding.py)
   keeps one local order per rank and reconciles SUMs by ordinal.
3. AnTT checks arithmetic statements. The Rattle driver replays the
   decisions and both positive and negative controls. The [source job](formal-ci.md)
   separately proves the library contracts and checks deliberate mutations.
4. The expected finding is an independent test policy. A known failing
   history can pass that policy. Use the default expectation of `ok`
   for a newly captured production regression.
5. A [counterexample](counterexamples.md) preserves the original, the
   change and the resulting history. The report can be regenerated offline.

## History proofs

The [trace proof CLI](trace-proofs.md) builds and checks complete
recordings. Its five extractors cover [prefix transitions](prefix-model.md),
[ownership](ownership-model.md), [write tickets](ticket-model.md), [speculative paths](speculation-model.md)
and [word-level scatter effects](scatter-model.md).

The [SGLang service recorder](sglang-service.md) checks greedy outputs
against a separate server and associates worker-layer addresses with
allocation and prefix events. The [two-host reader](multinode.md)
checks per-rank receipts, submitted and completed operations and the
actual SUM vectors. The service and collective importers validate their
own observations before using the common proof pipeline.

The verifier derives the obligations again from the supplied recording.
A separate [reader for each model](../src/triton_guard/_binding.py)
consumes the ordered calls, carrying scalar results into later arguments.
Missing, surplus or reordered calls fail reconstruction. Each physical
prefix write is recomputed from a logical position and a page. An optional
[plan](trace-proofs.md#check-an-independent-schedule) binds the expected
events, rows and widths to a second input. The [coverage reader](../src/triton_guard/_coverage_binding.py)
independently consumes the remaining calls, including the tail after a fault.
The [arithmetic reader](../src/triton_guard/_claim_binding.py) requires an
ordered subsequence of key arithmetic facts before sharing any of them.
It also derives facts for the schedule and write slots. Arithmetic claims share AnTT
facts while their original order is retained. The compiled Rattle driver
checks every predicted result in batches. A separate policy compares the
observed kind with the user's expected kind.

The verification boundary is the [Rattle library](../rattle/src/lib.rt).
Its contracts specify which arithmetic and history decisions hold for every
input satisfying their preconditions. [AnTT](proofs.md) also checks concrete
facts derived from an individual failure. The layers have separate jobs.

| Layer | Input | Result |
| --- | --- | --- |
| Capture | Worker metadata or test buffers | Ordered records with stable aliases |
| Replay and reduction | One recording under its event model | First disagreement and a reduced example |
| Witness extraction | Reduced records plus the reported finding | Integer arguments and concrete AnTT statements |
| Verification | Independent recording, regenerated statements and trusted tools | Separate results for reduction, AnTT and compiled Rattle decisions |

Rattle checks the library when building it. A report invokes the compiled
functions on the witness and control inputs. Python handles instrumentation,
event interpretation and reduction. Those operations remain outside the
library proof. See [how to audit a finding](proofs.md) before relying on a report.

![Three paths from worker observations through JSON Lines to offline CPU checks and a portable Python test](architecture.svg)

## Follow one request

From a checkout with Triton Guard installed, run

```sh
triton-guard inspect examples/vllm-trace.jsonl
```

The [example](../examples/vllm-trace.jsonl) contains a deliberate error.
The command returns exit code 1. To understand why, follow request `r1`
through the four steps below.

1. The [vLLM adapter](../src/triton_guard/vllm.py) **captures** the
   gathered block table and the slots returned by `prepare_attn`.
   [`TraceWriter.capture`](../src/triton_guard/trace.py) assigns aliases,
   drops unused columns, checks the batch and writes its metadata.
2. [`inspect`](inspect.md) **identifies the trace** from the first JSON
   object. Its `version` field selects `replay` for the whole file. The
   checker validates each record, keeping the first mismatch. A malformed
   later line still invalidates the file.
3. [`check_paged_kv`](../src/triton_guard/paged.py) **compares slots**. At
   step 1, request `r1` appends token 0 to physical block 3.
   With four slots per block, the expected slot is `3 × 4 + 0 = 12`.
   The first request appends three tokens, so the slot for `r1` is the
   fourth entry of the packed list. That entry is **16**.
4. To **reduce the trace**, run [`minimize`](reproduce.md) separately on
   the original file. It keeps `r1` and replays the reduced batch. The
   slot moves from list index 3 to index 0. The step, request, token and
   discrepancy **12 vs 16** survive.

The exported test passes when it reproduces this finding. To test a fix,
capture a **fresh** trace and require a clean result with `inspect` or the
[GitHub Action](ci.md). A fixed mapping for this example would end in 12.

## Choose what to record

Use one trace family per file. Each line is one JSON object. Preserve
observation order, including events that share a step.

| Question | Inside the worker or test | CPU checker and scope |
| --- | --- | --- |
| Do the planned writes match the table? | [`capture_vllm`](vllm.md) observes one runner. For another producer, pass host sequences to `TraceWriter.capture`. | [`replay`](../src/triton_guard/trace.py) checks each batch independently. A wrong table and a matching wrong slot can agree. |
| Did the request keep its cached prefix? | Record consecutive batches from a fixed pool with stable pages. | [`continuity`](continuity.md) tracks each alias across row changes, pauses and appends. |
| Does a generation report agree with its captures? | Save the paired timings and numbered traces from [the generation driver](../examples/vllm_generate.py). | [`audit-run`](vllm-runs.md) checks continuity, coverage, available hashes and paired overhead. |
| Can this request still write to the page? | [`LifetimeTrace`](lifetime.md) records one pool. Save the ticket from `plan_write` when scheduling, then call `complete` at the observed write. | [`check_lifetime`](../src/triton_guard/lifetime.py) tracks holders and allocation generations across events. Record known event loss with `gap`. |
| Did the copy select the accepted state from this round? | [`sglang_verify_events`](rollback.md) builds verification events from host metadata. Add the resolution and any actual copy, including the tag retained with its source. | [`check_rollback`](../src/triton_guard/rollback.py) checks the path, physical slot and producer generation across rounds in one fixed-width pool. |

The [inspection code](../src/triton_guard/inspection.py) streams a trace,
counts observations and suggests what to check next. Exit 0 means agreement,
1 means a mismatch, and 2 means invalid input or insufficient evidence.
Use the explicit `replay`, `lifetime` or `rollback` commands when a pipeline
expects one particular family. The [reducer](../src/triton_guard/repro.py)
uses the same checkers and keeps the records in memory for repeated trials.

## Checks that run separately

| When to use it | Entry point | Evidence |
| --- | --- | --- |
| Before launching a kernel | [`GuardedKernel`](launch.md) binds arguments and calls [`check_tensor`](../src/triton_guard/layout.py). | The tensor's physical stride and the pitch expression you supply. A mismatch blocks this wrapped call. |
| After a kernel runs in a test | [`check_writes`](../src/triton_guard/writes.py) compares the actual buffer to an independent reference. | Final values in live and reserved slots. Writing an unchanged value leaves no visible difference. |
| Checking independent inputs | `batch`, [`paged`](paged.md) and [`speculative`](speculative.md) | One layout, KV batch or accepted path per line. These commands check each line separately. |
| Reviewing arithmetic | [`certify` and the Rattle library](../rattle/README.md) | AnTT checks generated layout obligations. The Rattle functions have their own contracts for address and copy calculations. |
| Comparing benchmark reports | [`compare_performance`](performance.md) | Paired measurements from matching environments and workloads. Collect these separately from diagnostic capture. |

## Add a producer

For a new inference engine, start with a small test at the point where
both the table and the slots are available. Take both from the same live
batch before the buffers are reused. Normalize to request order and remove
graph padding. Pass the observed slot values unchanged so that an error in
the engine's calculation remains visible.

```python
from triton_guard import TraceWriter, read_events, replay

with TraceWriter("worker.jsonl") as writer:
    report = writer.capture(
        step=1,
        request_ids=["local-id"],
        block_table=[[3]],
        lengths=[1],
        prefix_lengths=[0],
        block_size=4,
        num_blocks=8,
        slot_mapping=[12],
    )
    report.require_ok()

replay(read_events("worker.jsonl")).require_ok()
```

Use a new filename for each recording. Try changing only the observed
slot to 16 in a second run. The capture still writes the failing record,
then `require_ok()` raises. If the engine uses a different addressing rule,
document its assumptions and add a [passing control and a failing case](../CONTRIBUTING.md)
before reusing a checker.

## Trust boundaries

- Device reads may synchronize execution. A host callback alone cannot
  establish the order of GPU stores. Use a synchronized test when that
  order matters.
- `TraceWriter` and `LifetimeTrace` replace request IDs with local aliases.
  Supply your own aliases for speculative events. Review lengths, page IDs
  and allocation patterns before sharing any file.
- A standalone bundle contains executable Python. Review the code before
  running it. Use `triton-guard verify DIR` from a trusted installation to
  reproduce the finding by reading only the report and trace. Run
  `triton-guard inspect` on a fresh trace to check a fix.
