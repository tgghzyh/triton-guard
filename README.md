# Triton Guard

**Triton Guard — A Rattle-based formal verification toolkit for AI inference correctness.**

[中文](README.zh-CN.md) · [Quick start](#quick-start) · [What Rattle proves](#what-rattle-proves) · [Frameworks](docs/framework-capture.md) · [Verification record](docs/results/verification-3.md) · [PyPI](https://pypi.org/project/triton-guard/) · [Releases](https://github.com/tgghzyh/triton-guard/releases)

**What if every KV cache write is in bounds, but a request resumes with another request's data?**

Triton Guard helps inference engineers test changes to cache allocation,
scheduling, speculative decoding and asynchronous collectives. Capture a short
history, replay it on a CPU and turn the first conflicting step into a regression
test that a reviewer can run without your model or GPU.

## Quick start

Use Python 3.10+ in a virtual environment and a fresh working directory.
This first example is bundled with the package. No GPU, model download
or external proof tool is required.

```sh
python -m pip install triton-guard==3.0.0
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

## What Rattle proves

1. **Source contracts.** The [Rattle library](rattle/README.md) specifies
   address and state transitions. The [3.0 source check](docs/results/verification-3.md)
   proved 71 contracts and rejected one deliberately incorrect implementation
   of each. [AnTT](rattle/theory/README.md) checks the induction arguments.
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
