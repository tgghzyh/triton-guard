# Capture vLLM slot mappings and replay them offline

Use this adapter inside a worker test with an initialized vLLM v1
`GPUModelRunner`. It observes one runner's
[`prepare_attn`](https://github.com/vllm-project/vllm/blob/96ffb1458167c439633d63d7b8b1f4cb39029997/vllm/v1/worker/gpu/model_runner.py#L1774-L1795)
calls. It records the physical slots prepared for a batch before the
attention kernels run. It does not change class methods or other workers.

To try the checker without installing vLLM, [audit the two archived A10
runs](vllm-runs.md#audit-the-archives) on a CPU. To measure first-token
and inter-token latency on your own engine, see the [profiler](vllm-profile.md).

## Capture an offline generation

Use a fresh Python process with Triton Guard and a compatible vLLM
installation. Set `MODEL_DIR` to a local full-attention model directory.
Disable engine multiprocessing **before** importing vLLM so the calling
process can see the runner. Choose a new trace path for every recording.

```python
import os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams

from triton_guard import capture_vllm_llm

llm = LLM(
    model=os.environ["MODEL_DIR"],
    enforce_eager=True,
    enable_prefix_caching=False,
    tensor_parallel_size=1,
)
params = SamplingParams(temperature=0.0, max_tokens=8)
with capture_vllm_llm(llm, "trace.jsonl"):
    outputs = llm.generate(["One small step", "An ocean"], params)
```

Run `triton-guard replay trace.jsonl` to check each batch independently.
For consecutive, append-only batches in one fixed pool, also run
`triton-guard continuity trace.jsonl`. It follows each request alias
through row reordering and pauses, checks that its next append starts at
the previous length and checks that existing pages stay in place. A first
observation can include cached tokens. Use replay alone for partial traces
or workloads with legitimate relocation or rollback. See
[how to export a standalone test](reproduce.md) for a diagnosed mismatch.

The helper attaches to the [in-process executor](https://github.com/vllm-project/vllm/blob/96ffb1458167c439633d63d7b8b1f4cb39029997/vllm/v1/engine/llm_engine.py#L154-L156)
of this `LLM` instance. It requires eager execution, tensor, pipeline
and data parallel sizes of one, and the [supported inputs](#supported-inputs)
below. An out-of-process server needs instrumentation in its worker.
The helper does not change process settings.

If a slot plan fails validation, the helper records the batch and reports
the first mismatch as a `ValueError` on normal context exit. Structural
errors such as a swapped state index stop capture immediately, before the
invalid batch is written. An empty recording raises `RuntimeError` on
normal exit. If generation itself raises, its exception propagates.
Treat any partial trace as a record of only the completed observations.

The CPU tests use an offline engine fixture and the pinned method
experiment below substitutes two GPU operations. The separate
[live measurements](vllm-runs.md) used Triton Guard 1.0.0 and the vLLM
build recorded there. Check compatibility on your target build.

## Measure a local engine

On an available GPU, use a compatible vLLM installation and a small local
full-attention model such as Qwen3-0.6B. The [driver](../examples/vllm_generate.py)
requires one visible device, sets a 128-token context limit and requests
a 64 MiB KV pool. The default workload uses FP16 weights, four short
prompts and no prefix caching. Engine multiprocessing is disabled for
all workloads. Run from the repository root with a new output directory.

```sh
CUDA_VISIBLE_DEVICES=0 python examples/vllm_generate.py "$MODEL_DIR" --out engine-run
triton-guard audit-run engine-run
triton-guard continuity engine-run/capture-0.jsonl --json
```

One untimed warm-up establishes a greedy reference for the chosen prompts.
Each pair alternates whether observation is enabled first or second.
The driver compares all returned token IDs, checks that all requests
appear in each recording, and writes per-call wall times, trace sizes and
the median paired overhead to `results.json`. Timings include the Python
call and synchronization. The observed path includes capture and disk I/O.
Use `--pairs` to change the sample count. See the
[workload guide](vllm-runs.md#run-the-current-driver) for page boundaries,
mixed request lengths, shared prefixes and dtype options.

Peak allocation is PyTorch's process statistic. It excludes memory held
outside its allocator. The timing field is a diagnostic cost for this
workload. It does not measure production throughput.

## Capture in a worker test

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
counts can be upper bounds.

Active rows need distinct state indices. The offline helper also compares
device indices with the runner's [live request registry](https://github.com/vllm-project/vllm/blob/96ffb1458167c439633d63d7b8b1f4cb39029997/vllm/v1/worker/gpu/model_runner.py#L1501-L1509).
This catches a swapped state index even when the gathered pages and slots
agree. The lower-level adapters perform this check when the registry is
available. The comparison happens during capture. The trace omits the
registry and raw state indices.

An incorrect registry or a page table and slot mapping that consistently
refer to the wrong page can still pass. The [paged check](paged.md) does
not independently establish scheduler ownership or verify the final writes.
