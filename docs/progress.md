# Check bounded FIFO service

`progress` checks whether a scheduler drains a recorded queue in arrival
order and meets a service deadline for each admission. One ID represents
one unit of work. Use fresh IDs for repeated scheduling of the same user
request. Time is measured in scheduler ticks.

```sh
triton-guard progress --example --json
triton-guard progress --example --require-formal --json
```

The first command needs only the Python package. The second uses the
[installed proof tools](tools.md). Alternatively, supply both absolute
paths with `--antt "$ANTT_BIN" --rattle "$RATTLE_BIN"`.

## Record a closed window

Start with an empty queue. Save one UTF-8 JSON object, for example
`window.json` below. Include every idle tick.

```json
{
  "period": 2,
  "events": [
    {"arrivals": [41], "selected": 0},
    {"arrivals": [7],  "selected": 41},
    {"arrivals": [],   "selected": 0},
    {"arrivals": [],   "selected": 7}
  ]
}
```

```sh
triton-guard progress window.json --json
```

Each tick appends all arrivals in list order, then selects the oldest
pending ID or idles with `selected: 0`. An empty queue must idle. A busy
queue may idle for at most `period - 1` consecutive ticks. A successful
selection or an empty queue resets the idle streak. New arrivals leave
it unchanged. With `period: 1`, every busy tick must serve the head.

IDs and `period` must be positive unsigned 32-bit integers. Each ID may
arrive only once. All admitted work must finish by the end of the file.
The checker accepts 1–4,096 ticks, at least one service, at most 1 MiB
and exactly the fields shown. Supply `--expected-sha256 "$DIGEST"` with a
separately saved digest to bind the original bytes. Exit 0 means all
requested checks passed. Invalid windows and unavailable required tools
exit 2.

## Interpret the bound

Ticks start at 0. At admission, `ahead` counts pending IDs in front of
the new ID, including earlier arrivals in that tick. `age` is the busy
idle streak before selection. The remaining budget and exclusive deadline
are

```text
budget   = (ahead + 1) * period - age
deadline = arrival + budget
elapsed  = selected - arrival + 1
```

In the report, `services[].selected` is the selection **tick**. It must
be less than `deadline`. In the example, ID 7 arrives at tick 1 behind
ID 41. The queue has already idled for one tick. ID 7 therefore has
`2 × 2 − 1 = 3` ticks left. Its deadline is 4 and its selection at tick 3
uses the full budget.

Later arrivals join the tail and cannot overtake existing work. An idle
tick reduces each waiting budget by one. A dequeue reduces each surviving
budget by `period - age`, which is positive. The replay checks the tail's
decrease in constant time per busy tick, records each deadline once and
checks it at service. It never scans the pending queue on every tick.

Rattle evaluates the queue-head policy, wide budget arithmetic and strict
order checks. AnTT checks concrete budget identities, decrements and
completion bounds. The guarantee depends on FIFO selection and the
nonempty idle limit. A passing finite trace cannot establish those
assumptions for future executions, detect unrecorded work, or imply a
wall-clock latency bound.
