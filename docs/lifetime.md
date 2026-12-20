# Catch a late KV write after page reuse

Request A schedules a write to block 5. It releases the page, and request
B receives the same block. If A's write reaches memory now, the slot can
still be in bounds and agree with A's old block table. The **allocation
generation** distinguishes the two uses of block 5.

```sh
triton-guard lifetime examples/lifetime.jsonl
```

The [example](../examples/lifetime.jsonl) is synthetic. It reports
`stale_write` for request `r0` at step 3 on block 5. The write carries
generation 1 and the current allocation has generation 2. Use
[paged KV checks](paged.md) separately to check the particular token
slots within each batch.

## Record a write when its generation is known

Use one `LifetimeTrace` per physical pool and one request ID per request
lifetime. Call `plan_write` **when scheduling** the write, before the block
can be recycled. Pass its ticket to `complete` at the observed write point.
Creating the ticket at completion would substitute the new generation and
can hide a late write.

```python
from triton_guard import LifetimeTrace, check_lifetime

trace = LifetimeTrace()
trace.allocate(0, "request-A", 5)
pending = trace.plan_write("request-A", 5)
trace.allocate(0, "request-B", 2)
trace.release(1, "request-A", 5)
trace.allocate(2, "request-B", 5)
trace.complete(2, trace.plan_write("request-B", 5))
check_lifetime(trace.events).require_ok()
trace.complete(3, pending)
print(check_lifetime(trace.events))
```

The recorder accepts serialized host callbacks and keeps the trace in
memory. Its `events` property returns copies with request IDs replaced by
`r0`, `r1`, etc. For offline replay, write one JSON object per line.

```python
import json

with open("pages.jsonl", "x", encoding="utf-8") as stream:
    for event in trace.events:
        print(json.dumps(event), file=stream)
```

## Event contract

Normal events require exactly `step`, `op`, `request`, `block` and
`generation`, plus two destination fields for `detach`. The request is
`r` followed by decimal digits. All indices and generations are
nonnegative integers. Steps increase or stay the same. File order breaks
ties. Skipping unused step numbers is fine.

| Operation | Meaning |
| --- | --- |
| `alloc` | Give the request an exclusive page. The first observed allocation establishes this block's generation. Each reuse after the last release increments it by one. |
| `share` | Add the named request as a reader of a live prefix. All holders must now treat this generation as immutable, even after only one remains. |
| `read`, `write` | Access a live page held by this request. A write also requires a private page. |
| `release` | Remove one holder. A page with no remaining references is available for reuse. |
| `detach` | Model copy-on-write. Allocate a private page at `target` with `target_generation` and drop this request's reference to the old block. |
| `gap` | Use only `step` and `op`. Record known event loss with `trace.gap(step)`. |

For example, after `trace.allocate(0, "A", 5)` and `trace.share(1, "B", 5)`,
both requests can read block 5. Call `trace.detach(2, "B", 5, 7)` before B
writes to its own new block 7. A can still read block 5.

## Interpret a result

- `stale_write` identifies an older write. `stale_generation` identifies a
  different use of an old generation. Compare `expected` with `actual`.
- `busy` means the allocator attempted to reuse a live page. `released`
  identifies an access or release after the last reference was dropped.
- `not_holder`, `duplicate_share` and `shared_write` report ownership errors.
- `incomplete` means the trace lacks evidence. A missing initial allocation,
  an unseen future generation or an explicit gap prevents a passing result.
  The caller must mark lost events that cannot be inferred from the stamps.

The checker keeps the first diagnostic and validates the structure of
the rest of the stream. Malformed input raises an exception. Requests
may still hold pages when the trace ends. This checks the ordering you
supply. A delayed host notification alone cannot establish when a GPU
store occurred. Record a known order from the scheduler or synchronized
test harness. The checker does not inspect CUDA streams, page contents
or the success of the underlying copy.
