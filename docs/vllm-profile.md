# Measure first-token and inter-token latency during capture

Use [the profiler](../examples/vllm_profile.py) for a dedicated, idle,
single-GPU vLLM engine. Start from a source checkout with Triton Guard,
PyTorch, vLLM and local full-attention model weights. The
[capture requirements](vllm.md) apply. Use a new directory for each run.

```sh
CUDA_VISIBLE_DEVICES=0 python examples/vllm_profile.py "$MODEL_DIR" \
    --case short --rounds 6 --dtype float16 --out latency-run
triton-guard inspect latency-run/full-1.jsonl
```

Use `short`, `boundary`, `mixed` or `prefix` from the
[paired generation example](../examples/vllm_generate.py). The first three
disable prefix caching. The fourth primes a common 64-token prefix before
warm-up and checks for shared physical pages during file capture.
Choose `bfloat16` only on supported hardware. The engine uses eager
execution, 128-token contexts, at most four simultaneous requests and
a 64 MiB KV pool. Greedy sampling requests 12 output tokens per prompt.

## Three modes

| Mode | Work performed |
| --- | --- |
| `baseline` | Submit prompts and collect cumulative outputs from the local engine. |
| `metadata` | Also copy active attention metadata to host memory and retain it until the call ends. |
| `full` | Capture through the file adapter, check planned writes and save a JSONL trace. |

Round zero warms up each path. Its timing is excluded and its trace is
`full-0.jsonl`. Subsequent rounds rotate the starting mode. Multiples of
three give each mode the same number of turns in each position. The
driver compares every request's generated tokens with the baseline
warm-up, including the subsequent warm-up calls. The additional prefix
priming call is outside this comparison.

After timing, both capture modes check that the number of distinct
requests matches the number of prompts and that each request appears
in at least 12 attention batches. This catches a missing decode tail
even when the recorded batches are contiguous and every request is
present at prefill. Chunked prefill and asynchronous scheduling can
produce extra batches. The lower bound alone cannot detect a missing
batch if at least 12 remain for that request.

## Reading profile.json

The `samples` array follows execution order. Each entry contains a round
number, mode, synchronized elapsed time, PyTorch peak allocation and an
anonymous list of requests in submission order. Each request has one
`ttft_ms` value and 11 `itl_ms` values. The report omits prompts, request
IDs, model paths and token IDs. Review the separate metadata traces before
sharing them.

- First-token time starts immediately before each `LLMEngine.add_request`
  and ends when `step()` returns that request's first token. This includes
  remaining batch submissions and queueing.
- Inter-token latency measures the intervals between successive returns
  carrying a new token for the same request. Outputs delivered together
  use the same step timestamp. The profiler requests cumulative outputs
  directly from the engine because a high-level generation call can
  suppress intermediate outputs. A completion that delivers several new
  tokens at once, rewrites earlier tokens or ends early stops the run.
- Each mode's `summary` pools first-token times and token gaps separately
  for its medians. Output throughput divides all generated tokens by the
  sum of that mode's elapsed times. Timing includes the capture context
  and a final CUDA synchronization. Offline continuity checks run afterward.
- Peak allocated bytes include the model and other live PyTorch tensors.
  The CUDA peak counter is reset before each call. The summary reports
  the largest peak in each mode. Host storage and GPU allocations outside
  PyTorch's allocator are excluded.

These observations describe delivery to the offline Python caller. Server
latency, network streaming and kernel-only execution need separate
measurements. CPU fixtures exercise the timing logic and capture adapters.
Run the driver on the intended vLLM revision to establish compatibility
and obtain GPU numbers. An engine failure can leave partial traces.
Discard the failed engine and retry in a fresh process.
