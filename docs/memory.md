# Check memory visibility across streams or threads

Use `memory` to answer two questions about an instrumented history. Can two
agents touch the same word without an ordering edge when at least one writes?
When the accesses are ordered, does each read return the most recent visible
producer and its bits?

## Replay on a CPU

```sh
triton-guard memory --example --json
triton-guard memory --example --require-formal --json
```

The first command uses the installed Python package alone. The second
requires the [formal tools](tools.md). You can supply both trusted
executables with `--antt "$ANTT_BIN" --rattle "$RATTLE_BIN"`.

In the built-in example, two streams write disjoint halves of an eight-word
buffer. Stream 2 waits for stream 1, reads both halves and overwrites words
2 through 5. Stream 1 waits for stream 2 before its final read. Nine of the
ten same-space access pairs are ordered. The remaining pair is disjoint.

| Read sequence | Expected source ranges, in words |
| --- | --- |
| 4 | `[0,4)` from 0 and `[4,8)` from 1 |
| 8 | `[0,2)` from 0, `[2,6)` from 5 and `[6,8)` from 1 |

## Collect an isolated CUDA sample

The [capture script](../examples/capture_memory.py) needs CUDA PyTorch and
one allocated, idle GPU. Set `FREE_GPU` to its index or UUID and use a new
output directory. It allocates private synthetic tensors and uses two
non-default streams. The only unordered writes are disjoint.

```sh
CUDA_VISIBLE_DEVICES="$FREE_GPU" python examples/capture_memory.py --out streams
triton-guard memory streams/trace.jsonl --require-formal --json
```

The script stores each logical word as two int64 columns containing a
producer tag and a u32 value. Each read clones both columns in its own
stream. Host readback follows synchronization of both streams. Keep the
printed SHA-256 separately and pass it as `--sha256 "$DIGEST"` to pin
the raw bytes during replay. The companion `capture.json` describes the
runtime and layout. A file digest cannot establish capture completeness.

## Supply an access trace

Use one UTF-8 JSON object per line. Integer fields and vector elements
are unsigned 32-bit values. Each event has a consecutive zero-based
`seq`, a positive `stream` and an `op`. Include exactly the additional
fields listed below.

| Operation | Extra fields | Meaning |
| --- | --- | --- |
| `write` | `space`, `start`, `end`, `values` | One payload per word in the nonempty half-open range `[start,end)` |
| `read` | Same fields plus `sources` | Observed payloads and observed write sequence numbers, one of each per word |
| `record` | `event` | Publish the issuing agent's history under a fresh positive ID |
| `wait` | `event` | Acquire an earlier record's history. Several agents may wait on one ID. |

Use one positive `space` per underlying allocation. Normalize aliases and
view offsets to the same physical coordinates. Initial contents require an
explicit write. Collect source tags together with the data. Computing tags
from the intended schedule would hide a stale read with identical bits.
The limits are 2 MiB, 128 events and 8,192 accessed words in total.

File order is a topological serialization. Only program order within an
agent and explicit record-to-wait edges establish happens-before. Recording
an event captures the issuing stream's past. Its later writes need another
handoff. Model threads inside one kernel with distinct logical stream IDs
and per-thread ranges. A barrier requires all participants' releases and
the corresponding acquires. The CUDA example observes stream-level copies.
It does not instrument instructions within the copy kernels.

## Reproduce a race without executing one

Save these two lines as `race.jsonl`. The two logical threads write the
same bits to word 3. The overlap still constitutes a race.

```jsonl
{"seq":0,"stream":11,"op":"write","space":1,"start":2,"end":4,"values":[9,9]}
{"seq":1,"stream":12,"op":"write","space":1,"start":3,"end":5,"values":[9,9]}
```

```sh
triton-guard memory race.jsonl --expect race --require-formal --json
```

The checker tests all same-space pairs first. A `race` takes priority and
sets `reads_checked` to false because there may be no unique last writer.
Otherwise the first bad word in read order determines the finding.
`uninitialized` means no preceding visible writer, `stale_read` means a
producer tag mismatch, and `value_mismatch` means the tag matched but the
bits differed. The `sources` spans describe expected producers. Exit 0 means
the requested verdict matched (default `ok`), 1 means a different finding,
and 2 indicates invalid evidence, invocation or checker failure.

Python builds predecessor sets and vector clocks and cross-checks their
order decisions. It compares a per-word writer map with a reverse scan of
visible write ranges. Rattle evaluates the supplied clock comparisons,
range-conflict decisions and tag and value comparisons. AnTT checks concrete
order, interval and equality claims. These checks assume the trace faithfully
describes all relevant accesses and synchronization. They cannot infer
missing fences, atomic semantics, hidden aliases or unrecorded accesses,
nor establish hardware overlap or safety for other launches.
