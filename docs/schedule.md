# Check preemption and KV page reuse

When a scheduler pauses a request, the allocator may still owe it a page.
Can a second request overwrite the page while the first request is away?
What if the final write has been submitted but its completion has yet to arrive?

Run the bundled [33-event recording](results/preemption-cpu/observer.jsonl)
from the 3.2 wheel. The recording came from PyTorch 2.9.1 on CPU.
It uses three requests, three blocks and two asynchronous writes. Replay
only needs Python and, for the second command, the [matching tools](tools.md#development-builds).

```sh
triton-guard schedule --example
triton-guard schedule --example --require-formal --json
```

Look for `"full_check": true`, `"completed": 2`, `"reuses": 1` and
`"pinned_intervals": 4`. The last number counts two leases held over
preemption and two issue-to-completion intervals. At event 7, request 1
pauses while it shares block 1. Request 2 issues a write on block 2 at
event 9. Request 3 uses block 3 before event 13 acknowledges the write.
A later allocation advances block 3 to generation 2.

## Record a controlled workload

Run from a checkout with PyTorch installed. Choose an unused directory.

```sh
python examples/capture_preemption.py --device cpu --out run
triton-guard schedule run --plan-sha256 88257f0a2756fd16c8bbeadb7ebab7ee4aed1206962b3f36be66d2b1ec766643 --require-formal --json
```

For CUDA, select one idle device and use `--device cuda`. The probe
uses a worker thread on CPU or a separate stream and event on CUDA.
Pending means the caller has yet to acknowledge completion. Hardware
overlap and execution time are outside this model.

The recorder prints the plan's SHA-256 before execution. Save that value
outside the run. The command above uses the fixed plan of this example.
For a different workload, obtain the digest from the trusted scheduler
before dispatch. Hashing the received files after a failure cannot detect a
common loss from all three streams.

## Supply a schedule

Keep three distinct, regular JSONL files, each at most 1 MiB. The
window starts empty, has 1 to 512 events and at most 32 distinct
requests. All numeric fields are unsigned 32-bit integers.

| File | One record |
| --- | --- |
| `plan.jsonl` | A dispatch object with `seq`, `op`, `request`, `block`, `generation`, `peer` and `ticket`. The digest binds the exact bytes. |
| `worker.jsonl` | The same schema recorded at execution. Object key order may differ. |
| `observer.jsonl` | An array `[seq, opcode, request, block, generation, peer, ticket, phase_after, refs_after, pending_after]`. |

Number events from zero. Operations in order from 0 to 10 are `start`,
`preempt`, `resume`, `finish`, `alloc`, `share`, `read`, `write`, `issue`,
`complete` and `release`. All applicable IDs are positive and unused fields
are zero. Phase codes are 0 unseen, 1 running, 2 paused and 3 finished.
Control events carry zero page fields and zero observed page counts.
For a page event, record the number of holders and the outstanding write
bit after execution. The two execution views in the example share one
runtime. Production adapters should obtain observations separately.

- Allocate only an unowned block. Start its generation at 1, then
  advance by exactly one on each reuse. Only running holders may
  access it. Share with a running non-holder through `peer`.
- Allocation starts with no readable data, including after reuse.
  A synchronous write publishes the current generation. Issuing an
  asynchronous write hides any earlier value until matching completion.
  Reading and sharing both require a published generation. A final
  release invalidates it. A surviving holder retains the same producer.
- A shared block permits reads. For a write, obtain sole ownership or
  allocate a private block. An issued write requires a globally fresh
  ticket. Its completion must match request, block, generation and ticket.
  Operations on other blocks can interleave.
- Preempt and resume with the same leases. Drain pending writes before a
  control transition. Finish after releasing all leases. Every request must
  finish and every ticket must be acknowledged before the window ends.

## Trace a read to its producer

Inspect `consumptions` in the JSON. Every `read` and `share` lists the
consumer's event, request, block, generation, producer event and writer.
For example, the bundled run issues at event 9 and completes at 13.
Event 14 reads the value published at 13. Event 9 alone cannot authorize it.
A forward publication clock and a backwards search of the observer
records must agree. The [history theorem](../rattle/theory/README.md)
derives an earlier producer in the same generation and excludes a newer
publication or invalidation between that producer and the consumer.

This schedule treats a write as publication of one complete logical
block. Use a finer block ID for independently initialized fragments.
The producer relation cannot establish token contents or memory visibility
outside the observed protocol. The [scatter model](scatter-model.md)
separately checks recorded word values and destinations.

## Explore the bounded control graph

From a checkout, run the following with the compiled development driver.

```sh
python3 -Bu ci/check_schedule_graph.py /absolute/path/to/replay
```

An independent transition table uses two request IDs, one page, generations
1 and 2, two non-reusable ticket IDs and all eleven operations. The state
retains the two phases, holder mask, epoch, most recent writer, waiting
ticket and set of used tickets. A share targets the other request.
The search keeps a shortest concrete history for each distinct state.
It merges histories with different event positions or ticket timings
when the retained fields agree. It checks each outgoing action against
the Python interpreter with a predicted receipt, then replays the distinct
emitted decisions using Rattle.

The graph has 568 reachable states and 24,992 candidate transitions.
1,912 transitions are allowed. A reverse search from the nine states with
both requests finished and all resources released finds a path of at most
six more steps from every state. This is an existence result. It cannot
guarantee progress under an unfair scheduler. The search includes
control-only retirement states, while the recording checker requires at
least one page event. The graph abstracts data values, actual timestamps,
other pages, unseen device work and larger deployments.

## What gets checked

The first pass tracks owners by page. The second derives leases by request
and intervals by ticket using only the observer records. They must agree
with the observed post-state. [Rattle](../rattle/README.md) checks
position, fields, lifecycle, resource transitions and membership. In
particular, `sched_commit` joins the lifecycle with the lease fence and
`kv_commit` checks the lifecycle, reference and pending state together.
The checker also emits concrete arithmetic obligations for AnTT.

[Induction on histories](../rattle/theory/README.md) proves pinning
and exclusive-write exclusion under local balance rules. A separate
[correspondence test](../ci/check_scheduler.py) checks selected finite
domains against the compiled driver. The induction requires its stated
hypotheses. Neither the extractor nor the Python interpreter has a
machine-checked implementation equivalence proof.

A mismatch stops replay with a file or event diagnostic. An invalid
schedule rejected before tool invocation has no formal success result.
The plan can detect missing dispatches, even a common truncation, only
relative to the original trusted plan. A hidden device write, an incorrect
plan or fabricated evidence can escape these checks. Use
[scatter readback](scatter-model.md) to inspect actual writes and
[framework probes](framework-capture.md) to record framework-specific histories.
