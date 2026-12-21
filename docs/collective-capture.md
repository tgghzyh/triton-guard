# Capture asynchronous all-reduce SUM in PyTorch

Use this recorder to check whether ranks issued the same sequence of
in-place SUM operations and whether each rank waited before reusing a
buffer. It runs the PyTorch operations itself. It records small integer
identifiers, counts, dtypes and observed completions. No tensor values,
memory addresses or process-group credentials are written.

## Run the two-rank example

Install this checkout and a PyTorch build with distributed support.
For a CPU run, use Gloo and a new output directory.

```sh
python examples/capture_collectives.py --out cpu-sum --world-size 2 --backend gloo
triton-guard collectives cpu-sum --world-size 2 --json
```

For a GPU run, provide one exclusively available CUDA device per local
rank. Limit visibility to the assigned devices before launching. Use
a PyTorch build with NCCL.

```sh
python examples/capture_collectives.py --out cuda-sum --world-size 2 --backend nccl
triton-guard collectives cuda-sum --world-size 2 --require-formal --json
```

The last command uses the [installed verification tools](tools.md).
Explicit `--antt` and `--rattle` paths can also select a trusted build.
The example spawns local workers using a temporary file rendezvous,
so run it directly once. It writes `rank-0.jsonl` and `rank-1.jsonl`
after every worker has checked its results. The expected finding is `ok`.

Each rank launches a SUM for keys 77 and 78 on different 64-element
float32 buffers before waiting for either. Even and odd ranks wait in
opposite orders. Key 79 reuses the first buffer after completion. The
example checks every element against a CPU formula. The recording shows
two outstanding handles. Actual overlap on the wire depends on the
backend and hardware.

## Instrument an existing process group

Run the same block on each rank with an initialized Gloo or NCCL process
group. Create the destination directory before entering the capture.
Use an independent request or schedule identifier for each key and agree
on those values across ranks.

```python
from pathlib import Path

import torch.distributed as dist
from triton_guard.distributed_capture import AllReduceCapture


def reduce_pair(group, left, right, directory: Path):
    rank = dist.get_rank(group)
    path = directory / f"rank-{rank}.jsonl"
    with AllReduceCapture(path, group=7, process_group=group) as trace:
        first = trace.enqueue(left, key=77)
        second = trace.enqueue(right, key=78)
        first.wait()
        second.wait()
    return left, right
```

Each `enqueue` calls `dist.all_reduce(tensor, op=dist.ReduceOp.SUM,
async_op=True, group=process_group)`. Replace the corresponding
application call with it. Use the returned handle's `wait()` exactly once
before reading, resizing, writing or recycling the tensor. The recorder
keeps the tensor alive through that wait. On CUDA it waits on the work,
records an event on the current stream and synchronizes that event
on the host before emitting `complete`. This extra synchronization can
change timing. Capture a short diagnostic interval away from performance
measurements.

## Inputs and limits

* Open one context per rank and process group. Use the same unsigned
  32-bit `group` identifier on all ranks. The default process group is
  used when `process_group` is omitted. Use group-local rank numbers.
* Submit and wait on the thread that opened the context. Use a single
  CPU device with Gloo or a single CUDA device with NCCL. Prepare input
  data and establish any producer-stream dependencies before submission.
* Use nonempty contiguous dense tensors with gradients disabled. Supported
  recording dtypes are float32, float16, bfloat16, int32, int64 and
  float64. The selected backend must also support the dtype.
* The recorder tracks exact byte ranges on one device. A new range gets
  a rank-local buffer number. A matching range can be reused after a
  wait. Partially overlapping ranges are rejected for the entire capture.
  Do not modify pending tensors through other views or unrecorded calls.
* Use 2 to 128 ranks and at most 8,192 events in the group. A SUM emits
  two events per rank. Distinct logical keys and all counts must fit
  unsigned 32-bit integers. Capture a new window before exhausting the
  event budget.
* The output directory must support hard links. A rank publishes a new
  file only on a clean context exit with at least one SUM and no pending
  handles. A failed worker can leave an incomplete group. Discard that
  capture and use a fresh directory.

## Verify an archived group

```sh
triton-guard collectives docs/results/gloo/real2 --world-size 2 --require-formal --json
```

Set the world size independently. Missing rank files, repeated logical keys
or inconsistent headers are input errors. The Rattle `joined` contract
checks nonempty enqueue counts. `collective` compares sequence, logical key,
element count and dtype against the rank-zero schedule. `flight` carries the
buffer epoch and outstanding sequence through issue, completion and final
drain. An independent reader consumes these calls, the first finding and
the arithmetic facts against the original files before replay. Use
`--expect collective_mismatch` only when testing that particular fault.

## Read the recording

The first line identifies the schema, local rank, world size and group.
Sequence numbers count enqueues from zero. Buffer epochs start at zero
and advance on the matching completion. Other ranks can assign different
buffer numbers and observe completions in a different order.

```jsonl
{"schema":"all_reduce_sum/v1","rank":0,"world_size":2,"group":0}
{"op":"enqueue","seq":0,"key":77,"words":64,"dtype":"float32","buffer":0,"epoch":0}
{"op":"complete","seq":0,"buffer":0,"epoch":0}
```

Agreement checks operate on the supplied recordings. They cannot detect
a call omitted by every rank, an incorrect shared key, an unrecorded
write or a numerical error. A mismatched live collective may stall or
fail inside PyTorch before a trace can be published. Test fault cases by
changing a copy of a recording offline.
