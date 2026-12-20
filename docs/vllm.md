# Capture vLLM slot mappings and replay them offline

Use this adapter inside a worker test with an initialized vLLM v1
`GPUModelRunner`. It observes one runner's
[`prepare_attn`](https://github.com/vllm-project/vllm/blob/96ffb1458167c439633d63d7b8b1f4cb39029997/vllm/v1/worker/gpu/model_runner.py#L1774-L1795)
calls. It records the physical slots prepared for a batch before the
attention kernels run. It does not change class methods or other workers.

## Record a run

Wrap the worker loop that already drives your runner. Use a new file
per worker. The context must be active in the runner process.

```python
from triton_guard import TraceWriter, capture_vllm

with TraceWriter("trace.jsonl") as writer, capture_vllm(runner, writer.capture):
    for batch in input_batches:
        block_tables, slots = runner.prepare_attn(batch)
        # Continue the normal test with the same tensors.
```

If the test already calls `execute_model`, keep that call inside the
context. It invokes `prepare_attn` itself for real batches. Do not run
preparation twice. Step numbers count observed calls, starting at zero
unless you pass `start_step`. Exceptions propagate and the method is
restored when the context exits. Use a single caller and a short capture
window. Reading device tensors on the host can synchronize CUDA and
change timing. Avoid graph capture and latency measurements.

If you already have the return value, use the explicit adapter instead.
Read the snapshot before the next batch reuses the buffers.

```python
from triton_guard import TraceWriter, capture_vllm_batch

with TraceWriter("one-batch.jsonl") as writer:
    prepared = runner.prepare_attn(batch)
    result = capture_vllm_batch(runner, batch, prepared, step=17, emit=writer.capture)
    result.require_ok()
```

The callback receives the original request IDs in memory. `TraceWriter`
assigns aliases such as `r0` within one recording. It saves only alias
lists, step numbers, page IDs, lengths, block geometry and write slots.
It does not save token IDs, prompts, model weights or KV values. Review
traces before sharing. Lengths and allocation patterns can be sensitive.

## Reproduce a failure on a CPU

This optional example uses the **original** `prepare_attn` method at
`vllm-project/vllm@96ffb1458167c439633d63d7b8b1f4cb39029997`. The
[driver](../examples/vllm_capture.py) checks the file digest and executes
only that method definition. Two small PyTorch CPU routines stand in for
the GPU operations that gather the table and compute the mappings.
The driver injects a stale page on the second call. This exercises the
adapter interface without loading a model or executing a CUDA kernel.

From the repository root, use an environment with PyTorch installed.
Review the linked upstream source before running the example.

```sh
python -m pip install .
work=$(mktemp -d)
rev=96ffb1458167c439633d63d7b8b1f4cb39029997
curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/$rev/vllm/v1/worker/gpu/model_runner.py" -o "$work/model_runner.py"
python examples/vllm_capture.py "$work/model_runner.py" --out "$work/trace.jsonl"
triton-guard replay "$work/trace.jsonl"
```

The last command needs only Triton Guard. It exits 1 for the injected
failure. The batch uses four slots per page. Request `r1` should start on
page 3 at slot 12. Its stale mapping still targets page 4 at slot 16.

```text
step 1  request r1  SLOT  row 1, token 0, slot_mapping[3]  expected slot 12, got 16
```

## Supported inputs

For an offline exercise, the [recorded fixture](../examples/vllm-trace.jsonl)
contains both calls from the CPU example. Run
`triton-guard replay examples/vllm-trace.jsonl --json`. A separate
[synthetic trace](../examples/trace.jsonl) shows a wrong slot hitting the
same request's cached prefix. The optional `failures_only=True` argument to
`TraceWriter` omits matching batches. An empty file cannot establish that
the observer ran, so replay rejects empty input.

The adapter targets the revision above. It accepts a single device
KV group managed by `FullAttentionManager`, with a contiguous append per
request. It rejects context parallelism, sliding windows, fast KV-sharing
prefill, dummy requests in live rows and active null blocks. Trailing
graph padding and inactive table columns are discarded.

The gathered table already follows request order. The adapter reads the
[device query boundaries and sequence lengths](https://github.com/vllm-project/vllm/blob/96ffb1458167c439633d63d7b8b1f4cb39029997/vllm/v1/worker/gpu/input_batch.py#L383-L417)
to derive the cached prefix as `seq_len - query_len`. CPU scheduling
counts can be upper bounds. A batch in which both the table and the slot
mapping refer to the same incorrect page can pass. The [paged check](paged.md)
does not independently establish page ownership or verify the final writes.
