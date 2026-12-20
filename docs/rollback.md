# Reusing a speculative state slot after rollback

Two rounds can copy from the same slot and get different results. Consider
a request using row 1 of an eight-slot cache. The producer saves candidate
2 in slot 10 during generation 7. The scheduler rejects the entire draft.
Generation 8 accepts the path `[0, 2]`. Slot 10 is the correct source again,
but the state produced in generation 7 is stale.

```sh
triton-guard rollback examples/rollback.jsonl
```

The [trace](../examples/rollback.jsonl) deliberately copies the old snapshot.
Expect exit code 1 and `stale_source` at step 5, row 1, slot 10. Changing
the final `source_generation` to 8 gives the passing control. A single-round
[path and slot check](speculative.md) accepts both because the indices agree.

## Capture a verify round

The adapter follows the [pinned SGLang Mamba operator](../examples/README.md#run-the-sglang-mamba-kernel).
Use host copies of the arguments already passed to the kernel. Assign
request aliases locally and never include real IDs, prompt text or state
data. Moving GPU metadata to the host may synchronize the device.

```python
from triton_guard import check_rollback, sglang_verify_events

events = sglang_verify_events(
    step=5,
    requests=["r0"],
    generations=[8],
    state_batch_indices=[0],
    intermediate_state_indices=[1],
    retrieve_parent_token=[[-1, 0, 0, 2]],
    capacity=8,
    steps=4,
)
key = dict(step=5, request="r0", row=1, generation=8)
events.append(dict(**key, op="resolve", accepted=[0, 2]))
events.append(dict(**key, op="copy", slot=10, source_generation=8))
check_rollback(events).require_ok()
```

Use `x.shape[1]` for the active step count of a four-dimensional input and
`intermediate_states_buffer.shape[1]` for capacity. The adapter takes
`intermediate_state_indices` when present, otherwise `state_batch_indices`.
It skips padded state IDs and requires distinct active cache rows. With no
parent tensor it builds a linear chain. The pinned operator ignores the
first parent entry. A negative entry later in a row continues from the
previous state.

**Record the actual producer tag.** Assign an increasing generation per
physical row when launching a verify round. Preserve that tag alongside
each snapshot or queued copy. At copy time, read the retained tag of the
selected source. Filling in the expected generation unconditionally hides
the very failure the trace should catch.

## Event contract

Use one JSON object per line, in observed order, for one fixed-capacity
pool. Every record includes a nondecreasing integer `step`, `op`, the
request alias `request` matching `r[0-9]+`, and nonnegative integers `row`
and `generation`. Steps and generations may skip numbers.

| Operation | Additional fields | Meaning |
| --- | --- | --- |
| `verify` | `capacity`, `parents` | Open a newer generation. Each live candidate has parent −1 or the index of an earlier candidate. |
| `resolve` | `accepted` | Select a path from a root. All other nodes are discarded. An empty path closes the round without a copy. |
| `copy` | `slot`, `source_generation` | Copy the final accepted state once. Slot numbers count whole states. Use JSON `null` for an unknown source tag. |

Rows can interleave. A pending verification or missing source tag yields
`incomplete`. A late event from an earlier round gives
`stale_generation`. A copy from a discarded live candidate gives
`rolled_back`. If the selected address is correct but the source tag is
older or newer than expected, the result is `stale_source` or
`future_source`. Unknown fields and malformed metadata raise an exception.
No trace can establish whether the recorded tags match GPU memory or
whether a model should have chosen a different valid path.

## Run two rounds on CPU with the SGLang kernel

Follow the [SGLang setup](../examples/README.md#run-the-sglang-mamba-kernel)
to obtain the pinned `after.py`. From the same shell, run

```sh
python examples/sglang_rollback.py "$sources"
```

The [driver](../examples/sglang_rollback.py) uses the Triton interpreter.
It executes two verification calls on one physical row and keeps tagged
snapshots of candidate 2. The harness deliberately selects the stale
snapshot for one continuation and the fresh snapshot for the other.
The producer outputs are checked before either copy. This is a controlled
fault injection in the harness. It makes no claim about an upstream
scheduler bug.

| Source generation | State per channel | Next output component | Verdict |
| ---: | ---: | ---: | --- |
| 7 | 1 + 3 = 4 | 4 × (4 + 1) = 20 | `stale_source` |
| 8 | 5 + 7 = 12 | 4 × (12 + 1) = 52 | `ok` |

See the [recorded CPU run](results/rollback-cpu.json). The driver exits
successfully when both controlled outcomes match the predictions.
