# Verify SGLang HTTP generation on one worker

Use this probe to test whether a change to SGLang's scheduler, allocation or
KV writes preserves the prefix used by each decode step. The driver runs two
fresh HTTP servers in sequence on loopback. The first supplies a greedy
reference. The second records the worker serving the same token IDs. An
HTTP response by itself contains no physical addresses and cannot pass
this check.

## Run the probe

Use a dedicated Linux CUDA worker, a local Qwen3-0.6B checkpoint and an
SGLang installation that can serve it. The adapter targets the Python
HTTP and scheduler interfaces in SGLang revision
`dd7daa93117414b692f367a5a054ec3f9242dcbe`. The test uses FP16,
Triton attention and PyTorch sampling. The default has a 128-token
context and 1,024 token slots plus reserved slot zero. Allow space for the model,
CUDA workspaces and kernel compilation. Select a free GPU yourself.

With the 3.2 wheel installed in that environment,
choose a new directory and run

```sh
CUDA_VISIBLE_DEVICES="$FREE_GPU" triton-guard capture-sglang-service \
    "$MODEL_DIR" --out service-run
```

The script never attaches to an existing service. It uses a local model
directory with the Hugging Face hub in offline mode. It checks each new
server's identity at `/model_info` before sending the fixed
`/generate` requests. Each request must generate four tokens with greedy
sampling and EOS stopping disabled. The probe uses token IDs directly
and skips the tokenizer. It needs no remote endpoint or API key.

If startup fails, inspect `baseline.log` or `observed.log`. Use
`--startup-timeout 900` for a slow first build. Keep logs private because
SGLang may include model paths and launch settings. A failed run can leave
partial files. Use a new directory for a retry.

## Exercise real slot reuse

A short run can finish without reallocating a slot. Pass `--reuse` to
send five pairs of requests through a 64-slot pool with a 64-token
context. Each pair needs 17 allocations, so 85 total allocations require
at least 21 reuses. The worker records the actual allocation and release
order. The checker requires a new generation for each recycled slot.

```sh
CUDA_VISIBLE_DEVICES="$FREE_GPU" triton-guard capture-sglang-service \
    "$MODEL_DIR" --reuse --out service-reuse
```

Copy the digest printed at capture time and use the same mode on replay.

```sh
triton-guard check-sglang-service service-reuse --reuse \
    --expected-sha256 "$SAVED_DIGEST" --require-formal --json
```

The client and verifier must agree on the mode. A two-request capture
fails the ten-request check and vice versa. The [A10 samples](results/sglang-gpu/README.md)
include both modes for CPU replay. Each reuse run checks 40 forwards,
1,120 layer calls and 255 ownership events. `reused_allocations` counts
allocations after the first generation of each slot.

## Verify every layer

The ordinary check compares the location arguments of all layers in
Python and proves the shared prefix history and ownership history.
Add `--all-layers` to reconstruct each layer's prefix history directly
from its own observed locations. This requires both formal tools.
The original evidence stays read-only.

```sh
triton-guard check-sglang-service service-reuse --reuse --all-layers \
    --expected-sha256 "$SAVED_DIGEST" --json
```

The report includes `verified_layers`, `distinct_prefix_traces` and
`layer_proofs`. The observed 28 layers agree on one slot mapping per
step. This checks each layer's destinations, not the contents of K/V
tensors. Try `triton-guard replay-gpu sglang-reuse --all-layers` to run
the same checks with the bundled A10 recording.

## Verify offline

The default run checks both histories and their plans in Python. Save
the printed `sha256` outside the run directory. To repeat the check on
another host, copy the eight JSON Lines files and both proof directories.
The original model and GPU are unnecessary. With installed AnTT and
Rattle tools, run

```sh
triton-guard check-sglang-service service-run \
    --expected-sha256 "$SAVED_DIGEST" --require-formal --json
```

This command runs directly from an installed wheel. From the repository,
`python examples/capture_sglang_service.py --check --out service-run`
accepts the same digest and formal verification flags.

Alternatively, pass `--antt "$ANTT_BIN" --rattle "$RATTLE_BIN"` with both
absolute paths. A formal run requires a successful full check for **both**
models. The digest covers the original and derived JSON Lines files.
Both proofs are checked by reconstruction against those files. The digest
can detect a replaced bundle if the saved value came from a trusted run.
Anyone who controls both the worker and the saved value can supply
fabricated observations.

## What the checks bind

Counts below refer to one pair of requests. The reuse mode repeats the
pair five times, keeping the same allocator and generation history.

1. **HTTP workload.** The client writes `requests.jsonl` and
   `prefix-plan.jsonl` before either server starts. The prompts have
   four and seven input tokens. Each has one prefill and three decode
   appends. The last sampled token has no subsequent forward. The two
   servers' `baseline.jsonl` and `observed.jsonl` must match in request
   ID, counts and all output IDs.
2. **Scheduler and worker.** The instrumented server passes a process
   target to `launch_server(run_scheduler_process_func=...)`. Only
   its scheduler process installs hooks. In `worker.jsonl`, each
   `Scheduler.run_batch` must correspond to one eager
   `ModelRunner.forward`. The host request row, mode and sequence
   length must agree with the worker. Input IDs, positions and sampled
   tokens must agree with the HTTP experiment.
3. **Physical addresses.** The adapter reads the live
   `req_to_token` row and `ForwardBatch.out_cache_loc`, then records
   the actual location argument to every
   `MHATokenToKVPool.set_kv_buffer` call. All 28 layers must agree on
   every append. The `prefix.jsonl` trace uses the observed table and
   stores. The `prefix-proof/` check covers eight appends and the
   previously recorded prefixes.
4. **Ownership.** The adapter observes `TokenToKVPoolAllocator.alloc`
   returns and committed frees, including the final grouped release.
   The ownership plan uses the allocation results and the prescribed
   lifetime of each HTTP request. It requires one logical KV write
   per allocated slot and full release at completion. The observed
   writes come from the layer calls and releases come from the allocator.
   The 17 allocations, 17 logical writes and 17 releases yield 51 events
   in `ownership.jsonl`, checked against `ownership-plan.jsonl` by
   `ownership-proof/`. Generations count allocations per slot within
   this run. No unobserved read or release is synthesized.

The worker, allocator and HTTP records must agree before proof export.
A malformed callback, lost layer, conflicting address, missing release,
different token or unexpected request fails the run. The checks cover
the captured address and ownership histories. They cannot establish the
contents of device memory, the correctness of model arithmetic or an
independent proof that the instrumented program ran. The allocator
itself supplies the physical IDs used by the ownership plan.

This experiment requires one request at a time, page size one, a fixed
full-attention pool and one device. It disables prefix caching, chunked
prefill, overlap and CUDA graphs. Fused paths that bypass the observed
writer, sliding windows, speculative decoding and distributed execution
are outside its scope. Device reads synchronize work. Use a separate
uninstrumented experiment for performance measurements.
