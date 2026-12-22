# Triton Guard

**Triton Guard — A Rattle-based formal verification toolkit for AI inference correctness.**

[中文](README.zh-CN.md) · [Quick start](#quick-start) · [What Rattle proves](#what-rattle-proves) · [Frameworks](docs/framework-capture.md) · [Verification record](docs/results/verification-3.md) · [PyPI](https://pypi.org/project/triton-guard/) · [Releases](https://github.com/tgghzyh/triton-guard/releases)

**What if every KV cache write is in bounds, but a request resumes with another request's data?**

Triton Guard helps inference engineers test changes to cache allocation,
scheduling, speculative decoding and asynchronous collectives. Capture a short
history, replay it on a CPU and turn the first conflicting step into a regression
test that a reviewer can run without your model or GPU.

[3.1 verification results](docs/results/extended.md) include a two-host,
12-GPU run. On a CPU you can [locate a redirected write](docs/results/scatter-gpu/README.md)
or [replay 21 real SGLang slot reuses](docs/results/sglang-gpu/README.md).
The 3.2 wheel includes these recordings. Run
`triton-guard replay-gpu triton-6-wrong-address` on a CPU or use
`triton-guard replay-gpu sglang-reuse --all-layers` with the
[matching proof tools](docs/tools.md#development-builds).
The quick start below uses the stable release.

## Quick start

Use Python 3.10+ in a virtual environment and a fresh working directory.
This first example is bundled with the package. No GPU, model download
or external proof tool is required.

```sh
python -m pip install triton-guard==3.2.0
triton-guard minimize --continuity --out resumed
triton-guard verify resumed
```

```text
REPRODUCED  continuity  prefix_overwrite  step 2  request r0
```

Every batch in this [three-step example](examples/prefix-overwrite.jsonl)
agrees with its own page table. The problem becomes visible when `r0` resumes.

| Step | Scheduled operation | What the history reveals |
| --- | --- | --- |
| 0 | `r0` writes slots 8 and 9, then pauses | Both slots hold a prefix that `r0` will reuse. |
| 1 | `r1` targets slot 8 | Its address is valid. It overlaps the earlier prefix. |
| 2 | `r0` resumes and appends at slot 10 | It still expects the original slot 8. Triton Guard reports the conflict. |

`verify` succeeds because it reproduced the recorded failure. Share the
[reduced case](docs/reproduce.md) after reviewing the metadata. To check a
fix, collect a new recording and require a clean result.

### Check the same history with Rattle and AnTT

On [Linux x86-64 with AVX2 and glibc 2.34+](docs/tools.md), continue in
the same directory. An [offline installer](docs/tools.md#offline-setup)
is available.

```sh
triton-guard tools install
triton-guard verify-trace resumed/trace.jsonl --model prefix --expect prefix_overwrite --json
```

The result includes `"kind": "prefix_overwrite"`, `"step": 2` and
`"full_check": true`. Rattle replayed **26 decisions** and AnTT checked **27 arithmetic claims**. Here `"ok": true` means the expected fault was found.
**Omit `--expect` in a clean-run CI check.** The same faulty trace then exits 1.

### Replay a speculative decoding change

A sampler can return the expected number of tokens and still accept a
draft past a placeholder. Run the bundled example on a CPU in the same
directory. Choose a fresh output filename.

```sh
triton-guard sample spec-decode --out draft-check.jsonl
triton-guard spec-decode draft-check.jsonl
```

Expect three records, four request instances and five compared tokens.
The [recording guide](docs/spec-decode.md) shows how to check returned
prefixes, candidate IDs and FP32 score bits, and the allocation of a
fixed draft budget. After installing the tools, add `--require-formal`
to the second command to replay the integer comparisons with Rattle and
AnTT. A passing recording covers the inputs you captured.

### Try a real recording

```sh
triton-guard audit-run --example boundary
```

Audit **140 batches and 3,160 planned writes** from a Qwen3-0.6B run on
an NVIDIA A10 using only the installed package. This is a metadata audit.
[See the 10 paired runs](docs/vllm-runs.md) and the separate
[worker-versus-scheduler experiment](docs/results/verification-3.md#check-the-worker-against-the-scheduler).

## When is it useful?

| Question | Starting point |
| --- | --- |
| Did a paused request lose its prefix after another request wrote to the same page? | [Capture a vLLM worker](docs/framework-capture.md#vllm-v1-in-process-generation) and check [prefix continuity](docs/prefix-model.md). |
| Did a delayed write finish after the block changed owners? | [Record ownership](docs/ownership-model.md) and [track write tickets](docs/ticket-model.md) through cancellation and completion. |
| Did speculative decoding copy state from a rejected path or an older round? | [Observe supported SGLang callbacks](docs/framework-capture.md) and [verify the selected source](docs/speculation-model.md). |
| Do speculative token IDs and candidate scores match the reference? Is each request's share of the draft budget correct? | [Replay fixed inputs with the bundled example](docs/spec-decode.md). |
| Did ranks disagree on an all-reduce or reuse a buffer before completion? | [Record asynchronous in-place SUMs](docs/collective-capture.md) on each rank. |
| Can another reviewer reproduce a suspected failure? | [Reduce a trace](docs/reproduce.md) or [generate and recheck a single-field counterexample](docs/counterexamples.md) with an offline HTML report. |

### How it fits alongside other tools

- Use [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
  for out-of-bounds CUDA accesses and shared-memory hazards. Use the
  [Triton interpreter](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)
  to inspect intermediate values inside a kernel.
- Use output comparisons to test model behavior. In a [controlled
  SmolLM2 experiment](docs/model-replay.md), redirecting a middle write
  changed **0 of 24 next tokens**. The slot check flagged **8 of 8 batches**.
  These faults were injected by the test driver.
- Use Triton Guard when the question depends on **who owned a slot, which
  generation supplied a value, or which operation was outstanding**.
  A separate [scheduler plan](docs/trace-proofs.md#check-an-independent-schedule)
  helps expose omissions that a self-consistent trace can hide.

## Connect a workload

In an existing [single-device, in-process eager vLLM test](docs/vllm.md),
record at least two scheduled appends for the same request.

```python
from triton_guard import capture_vllm_history

with capture_vllm_history(llm, "generation") as session:
    outputs = llm.generate(prompts, params)
print(session.report)
```

This opt-in adapter records prepared slots and the CPU schedule. It can
synchronize the GPU. Start with a short test and use a fresh output directory.
With the default Python-only capture, keep the independent plan alongside
the worker trace. Run the following on a CPU with the tools installed.

```sh
triton-guard verify-trace generation/trace.jsonl --model prefix \
  --coverage generation/scheduler.jsonl --require-coverage --json
```

### Choose the invariant you need

Run any of these examples with Python alone. Append `--require-formal`
after [installing the tools](docs/tools.md) to require both checkers.

| Command | Question |
| --- | --- |
| [`triton-guard memory --example`](docs/memory.md) | Which overlapping accesses lack a synchronization edge? Did a read see the last visible writer? |
| [`triton-guard attention --example`](docs/attention.md) | Did changing the rotary layout, window or padding change the expected output? |
| [`triton-guard quantization --example`](docs/quantization.md) | How much error can FP8 or INT4 introduce by this point in the dot product? |
| [`triton-guard recovery --example`](docs/recovery.md) | Did an old leader or a delayed acknowledgement affect a repaired replica? |
| [`triton-guard progress --example`](docs/progress.md) | Did each FIFO ticket meet its service deadline? |

[Evidence and assumptions](docs/assurance.md) separate theorems, runtime
checks and measurements. The verifier compares Python decisions with a
translation of the Rattle functions and can independently replay them
through the compiled driver.

### Framework and workload checks

| What changed? | What to record |
| --- | --- |
| A store might target the wrong slot or change another word. | [Record the actual addresses](docs/scatter-model.md) or [read back vLLM’s cache](docs/vllm-scatter-capture.md). |
| A request might inherit a previous owner's KV slot. | [Run SGLang with `--reuse`](docs/sglang-service.md#exercise-real-slot-reuse) to check the new generation, prefix and per-layer addresses. |
| A distributed asynchronous SUM might reuse a buffer too early. | [Capture both hosts](docs/multinode.md) to check every rank’s schedule and the result values. |
| A suspended request or a pending write might lose its page. | [Replay a three-request schedule](docs/schedule.md) with `triton-guard schedule --example`. |
| A rank may read a stale KV value after a broadcast. | [Check a distributed KV recording](docs/distributed-kv.md) with independent rank receipts. |
| An engine upgrade might change selected-token probabilities. | [Compare vLLM and SGLang with FP32 recomputation](docs/numerics.md). |

Run `triton-guard compatibility` to see which [recorded environments](docs/compatibility-matrix.md)
match your installation. Once a trace fails, [reduce it](docs/diagnose.md)
and open the resulting `index.html` offline.

Two short replays work without a GPU or model download. Use the 3.2
wheel and the [matching tools](docs/tools.md#development-builds).

```sh
triton-guard schedule --example --require-formal --json
triton-guard numerics example --require-formal --json
```

The first reports the producing write behind each read or share. The second
compares eight selected tokens and their log probabilities per engine across three A10 runs.

## What Rattle proves

1. **Source contracts.** The [Rattle library](rattle/README.md) specifies
   address and state transitions. The [3.0 source check](docs/results/verification-3.md)
   proved 71 contracts and rejected one deliberately incorrect implementation
   of each. The [3.1 suite](docs/results/extended.md) checks [96 contracts](docs/contract-inventory.md).
   [AnTT](rattle/theory/README.md) checks the induction arguments.
2. **One recorded execution.** Python reconstructs the events. An independent
   reader checks their binding to the recorded inputs. The compiled Rattle
   driver replays the decisions and AnTT checks the arithmetic obligations.
   [Run the strict checks in CI](docs/formal-ci.md).
3. **Assumptions.** The recorder, extraction and toolchain must be trustworthy.
   The checks cover recorded operations and specified properties. Omitted
   operations, arbitrary GPU code and model quality still need separate tests.

The 3.0 experiments cover a single eager vLLM worker, selected SGLang kernel
callbacks and single-host collective groups. Read the [test matrix](docs/results/verification-3.md)
before applying the results to other configurations.

## Learn more

[Worked examples](docs/recipes.md) · [Architecture](docs/architecture.md) · [Trace formats](docs/trace-proofs.md) · [Upgrade from 2.0](docs/compatibility.md) · [Changes](CHANGELOG.md)

To contribute a regression, start with a small recording and the expected
first failure. See [CONTRIBUTING.md](CONTRIBUTING.md) and the
[reproduction scripts](examples/README.md). Licensed under [Apache 2.0](LICENSE).
