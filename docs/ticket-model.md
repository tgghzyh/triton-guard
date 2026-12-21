# Check pending KV writes before page reuse

A generation tag catches a late write after reuse. It cannot distinguish two
valid writes to the same page from two callbacks for one write. The `tickets`
model records issuance and the terminal callback separately. It also catches
a release while a write is still outstanding, even if the callback has yet to
arrive. Use [ownership](ownership-model.md) for older traces that have only
a `write` event.

## Try the examples

Use fresh output paths. The first trace schedules two writes on one page,
cancels the second, completes the first, then safely releases and reallocates
the page.

```sh
triton-guard sample tickets --out writes.jsonl
triton-guard prove writes.jsonl --model tickets --out ledger
triton-guard check-proof ledger --against writes.jsonl
```

In the next trace, ticket 0 completes twice on the same generation. The
second completion fails at step 3.

```sh
triton-guard sample duplicate-complete --out repeated.jsonl
triton-guard prove repeated.jsonl --model tickets --out duplicate
triton-guard check-proof duplicate --against repeated.jsonl --expect duplicate_complete
```

The final trace releases block 5 at step 2 with ticket 0 still outstanding.
The first finding is `pending_write` at that release, before reallocation and
the late callback.

```sh
triton-guard sample pending-write --out early.jsonl
triton-guard prove early.jsonl --model tickets --out reuse
triton-guard check-proof reuse --against early.jsonl --expect pending_write
```

These commands replay the Python evidence. A matching `--expect` confirms the
diagnosis. To require both [formal tools](../rattle/README.md), run the check
with the absolute paths of the built executables.

```sh
triton-guard check-proof ledger --against writes.jsonl \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal
```

## Instrument a scheduler

Use one recorder per physical pool. Start with no outstanding writes and
observe each block's initial allocation. Serialize callbacks in observed
order. Record completion only after the device write finishes. Record a
cancellation only when the write can no longer execute and made no change
to the page. A cancellation request alone is insufficient.

```python
import json
from pathlib import Path

from triton_guard import TicketTrace

trace = TicketTrace()
trace.allocate(0, "A", 5)
first = trace.plan_write(1, "A", 5)
second = trace.plan_write(1, "A", 5)
trace.cancel(2, second)
trace.complete(2, first)
trace.release(3, "A", 5)
trace.allocate(4, "B", 5)
third = trace.plan_write(4, "B", 5)
trace.complete(5, third)

with Path("recorded.jsonl").open("x", encoding="utf-8") as stream:
    for event in trace.events:
        print(json.dumps(event), file=stream)
```

The recorder assigns aliases and returns a ticket carrying the original
request, block and generation. Pass it unchanged to `complete` or `cancel`.
Delayed callbacks keep their original metadata. A duplicate callback is
recorded so the checker can diagnose it. For a `detach`, add [synchronized
copy observations](ownership-model.md#record-a-detach) to the exported
event list before writing it to disk.

## Event contract

Use the [ownership format](ownership-model.md) for `alloc`, `read`, `share`,
`release`, `detach` and `gap`. Replace each `write` with a `plan` followed
by one `complete` or `cancel`. Keep the ticket ID unique within the entire
recording, including after page reuse. All three operations have exactly
the following fields.

```jsonl
{"step":1,"op":"plan","request":"r0","block":5,"generation":1,"ticket":0}
{"step":2,"op":"complete","request":"r0","block":5,"generation":1,"ticket":0}
```

Use unsigned 32-bit integers and stable request aliases such as `r0`.
Steps are nondecreasing and file order breaks ties. A plan requires an
exclusive writable page. Only a completion invalidates the last observed
copy baseline. A cancellation preserves it. Multiple writes may be in
flight and callbacks may arrive out of issuance order.

Drain **all** pending writes on a page before `read`, `share`, `release`,
`alloc` or `detach`. A detach also requires its destination to be clear.
Operations on unrelated pages may proceed. A successful recording must
include at least one ticket and close every ticket. Pages may still be
allocated at the end. A gap, a missing initial allocation or an otherwise
clean trace ending with pending tickets yields `incomplete` and cannot
produce a certificate.

| Finding | First rejected operation |
| --- | --- |
| `duplicate_ticket`, `unknown_ticket` | Reissuing an ID or closing an ID never issued |
| `wrong_ticket_owner`, `wrong_ticket_block`, `wrong_ticket_generation` | Callback differs from issuance in the first named field, checked in that order |
| `duplicate_complete`, `cancel_after_complete` | Completing or cancelling a completed write |
| `complete_after_cancel`, `duplicate_cancel` | Completing or cancelling a cancelled write |
| `pending_write`, `pending_target` | A page operation touches a pending source or detach target, checked in that order |

Ticket identity and the pending counts are checked before the corresponding
ownership operation. An invalid plan can still yield an ownership finding
such as `shared_write`. A failure certificate covers the first violation.
The entire input is still checked for malformed fields and step order.

## Check coverage independently

To detect an omitted plan **and** its callback, compare against an
[independent schedule](trace-proofs.md#check-an-independent-schedule).
Collect that sequence from a trusted scheduler or test fixture. Include
every event in order, including the tail after a fault. Keep ticket IDs,
aliases, steps, operations, block IDs and generations identical to the
intended schedule. For a detach, include `target`, `target_generation` and
the expected `words`. Omit only `before`, `retained` and `copied`. A plan
derived from the recording itself cannot reveal missing events.

```sh
triton-guard prove recorded.jsonl --model tickets --coverage scheduler.jsonl --out checked
triton-guard check-proof checked --against recorded.jsonl \
  --coverage scheduler.jsonl --require-coverage \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal
```

## What is verified

[Rattle](../rattle/src/lib.rt) checks each scalar transition. `ticket_link`
binds each plan to its zero-based event index in the full file. An accepted
callback must supply the original ticket ID and refer to a strictly earlier
plan in the issued phase. The function returns that plan's index. In the
[example](../examples/tickets.jsonl), the cancel and complete callbacks at
step 2 refer to events 2 and 1 respectively. Swapping their ticket IDs
would produce a different valid history, requiring different evidence.

`ticket_span` combines `ticket_link` and `ticket_step` inside Rattle.
For each new ID it starts at zero and returns a 64-bit receipt containing
the **one-based** plan position and the ticket ID. Adding one to the raw
event index reserves zero for unseen IDs. The terminal callback consumes
the receipt and returns 1. A second callback cannot consume a spent
receipt. The maximum 64-bit word denotes a rejected transition.

In parallel, [`page_chain`](ownership-model.md#follow-a-physical-block-across-events)
tracks the generation and outstanding count on that block. The example's
page counts progress from 0 to 1 to 2, then back to 1 and 0. Releasing
after only the cancellation would still leave one write in flight. The
replay requires the page state to reject that release.

`ticket_step` checks the request, block, generation and terminal state.
`ticket_count` updates page and pool counters with an out-of-range result
on underflow or overflow. `ticket_fence` requires zero pending counts for
the touched pages and at pool closure. Ownership and copy transitions
reuse the [page contracts](ownership-model.md#scope). AnTT checks the
recording's arithmetic claims. The separate [inductive proofs](../rattle/theory/README.md)
cover balance and terminal states over arbitrary finite histories. The
[independent replay](../src/triton_guard/_ticket_binding.py) reads identity
from the original plan at the returned index. It tracks sets of outstanding
IDs and checks the counts and first result against those transitions.

Python still selects each ticket and page by ID and orders the calls.
A complete ledger assumes truthful instrumentation, including device
completion and cancellation. The model does not establish device ordering
between in-flight writes, absence of overlapping stores or the correctness
of their values.
