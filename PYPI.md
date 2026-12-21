# Triton Guard

**Triton Guard — A Rattle-based formal verification toolkit for AI inference correctness.**

Catch an incomplete KV copy, reuse of a buffer before a pending write finishes,
a stale speculative state, or different collective schedules across ranks.
The recorder and low-level hardware remain outside the proof.

[中文指南](https://github.com/tgghzyh/triton-guard/blob/main/README.zh-CN.md) · [Rattle contracts](https://github.com/tgghzyh/triton-guard/blob/main/rattle/README.md) · [Architecture](https://github.com/tgghzyh/triton-guard/blob/main/docs/architecture.md)

## Run both tools on a CPU

On [supported Linux x86-64 systems](https://github.com/tgghzyh/triton-guard/blob/main/docs/tools.md),
install the fixed executables under your user account and check a full ticket history.

```sh
python -m pip install triton-guard==3.0.0 && triton-guard tools install
triton-guard sample tickets --out writes.jsonl
triton-guard verify-trace writes.jsonl --model tickets --json
triton-guard counterexample writes.jsonl --model tickets --out fault --require-formal
```

Expect `full_check: true` on the clean history. Open `fault/index.html` for the
generated fault. See [vLLM and SGLang capture](https://github.com/tgghzyh/triton-guard/blob/main/docs/framework-capture.md)
and [asynchronous SUM checks](https://github.com/tgghzyh/triton-guard/blob/main/docs/collective-capture.md)
to use your own recordings. A successful formal check covers the specified decisions
and arithmetic obligations on the supplied evidence.

## Check a whole recording

Python 3.10+ is sufficient for evidence reconstruction. The wheel includes
ten JSONL examples and has no required runtime dependencies.

```sh
python -m pip install triton-guard
triton-guard sample ownership --out copy.jsonl
triton-guard prove copy.jsonl --model ownership --out proof
triton-guard check-proof proof --against copy.jsonl --model ownership --json
```

A successful check requires a clean recording by default. A result with
`full_check: false` means the formal tools have not both passed. Follow the
[trace verification guide](https://github.com/tgghzyh/triton-guard/blob/main/docs/trace-proofs.md)
to build the Rattle library and run the strict gate. The four history models cover prefix retention,
shared-page ownership, speculative state selection and pending writes.
Use [layout checks](https://github.com/tgghzyh/triton-guard/blob/main/docs/layout-contracts.md)
to compare strided storage decisions with Rattle.

## Try a late write

Use Python 3.10 or newer in a virtual environment. The core package has
no third-party runtime dependencies. This built-in example needs no GPU,
model weights or source checkout. Choose a fresh output directory.

```sh
python -m pip install triton-guard
triton-guard minimize --out late-write
triton-guard verify late-write
```

```text
REPRODUCED  lifetime  stale_write  step 3  request r0
```

Request `r0` scheduled a write to block 5. Another request owned that
block by the time the write completed. The reduced report keeps four of
six events. Use `verify` to confirm a recorded failure and
`triton-guard inspect trace.jsonl` to check a fresh recording after a fix.

## Check the evidence

```sh
triton-guard certify --bundle late-write --out write-proof
triton-guard verify-proof write-proof --json
```

Python rebuilds the evidence. A result with `full_check: false` is partial.
For a formal check, supply a separate recording and trusted tools with
`--against`, `--antt`, `--rattle` and `--require-formal`.
The [build instructions](https://github.com/tgghzyh/triton-guard/blob/main/rattle/README.md)
cover the pinned compiler and checker. The wheel contains no compiler.

## Follow a paused request

```sh
triton-guard minimize --continuity --out resumed
triton-guard verify resumed
```

The built-in example reports `prefix_overwrite` at step 2. All three
batches pass individually. While one request was paused, another request
targeted a slot that the first still needed.

## Check your own workload

- Run `triton-guard audit-run --example boundary` to [recheck 140 batches](https://github.com/tgghzyh/triton-guard/blob/main/docs/vllm-runs.md) from a single A10 on your CPU. The recording ships with the wheel.
- Use [continuity](https://github.com/tgghzyh/triton-guard/blob/main/docs/continuity.md) on an append-only recording to find unexpected page changes or overwritten prefixes across steps.
- [Capture a supported vLLM worker](https://github.com/tgghzyh/triton-guard/blob/main/docs/vllm.md) in an existing single-device, in-process eager test. Recording can synchronize the GPU.
- [Inspect a trace](https://github.com/tgghzyh/triton-guard/blob/main/docs/inspect.md) and [share a reduced report](https://github.com/tgghzyh/triton-guard/blob/main/docs/reproduce.md). Review aliases, page IDs and lengths before sharing.
- [Trace page ownership](https://github.com/tgghzyh/triton-guard/blob/main/docs/lifetime.md) or [check speculative rollback](https://github.com/tgghzyh/triton-guard/blob/main/docs/rollback.md).

Slot checks compare a write plan with the recorded page table. A table
and a plan can agree on the same wrong page. Checking actual memory
contents or ownership requires additional observations.
