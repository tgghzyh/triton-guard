# Triton Guard

**Triton Guard — A Rattle-based formal verification toolkit for AI inference correctness.**

A request can write to a valid slot and still corrupt another request’s KV
cache. Triton Guard checks how a slot changes hands. It can also catch a
stale speculative state, a second completion, or a rank issuing the wrong
collective. Keep the original recording and check a fix on a CPU.

[中文](README.zh-CN.md) · [Quick start](#quick-start) · [Frameworks](docs/framework-capture.md) · [Rattle contracts](rattle/README.md) · [Architecture](docs/architecture.md) · [Verification record](docs/results/verification-3.md) · [Changes](CHANGELOG.md)

[Replay a real vLLM page boundary](docs/results/verification-3.md#check-the-worker-against-the-scheduler)
· [Compare 2, 4 or 6 ranks](docs/collective-capture.md)
· [Generate a stale copy](docs/counterexamples.md)

## Quick start

Use Python 3.10+ in a virtual environment. A [Linux x86-64 machine with AVX2](docs/tools.md)
can run both precompiled tools without a GPU. Use the [offline installer](docs/tools.md#offline-setup)
for an isolated machine. With access to PyPI and GitHub, run the following commands.

```sh
python -m pip install triton-guard==3.0.0 && triton-guard tools install
triton-guard sample tickets --out writes.jsonl
triton-guard verify-trace writes.jsonl --model tickets --json
```

Look for `"kind": "ok"`, `"full_check": true` and `"ok": true`. The first
describes the observed history. The second requires both tools. The last
compares the finding with the expected outcome. Missing tools stop
`verify-trace`. Use `--out proof-dir` to keep the obligations for review.

### Find a counterexample

```sh
triton-guard counterexample writes.jsonl --model tickets --out fault --require-formal
triton-guard counterexample writes.jsonl --model tickets --check fault --require-formal
```

Inspect the [offline report](docs/counterexamples.md) to see the changed
field and the first failing step. This is a bounded search for one change.
A generated fault shows what the verifier would catch. A live regression
needs its own recording.

### Connect to a workload

| Starting point | How to use it | What is checked |
| --- | --- | --- |
| [vLLM](docs/framework-capture.md#vllm-v1-in-process-generation) | Wrap eager, single-worker generation with `capture_vllm_history` | Scheduler plan, observed slots, retained prefix across appends |
| [SGLang](docs/framework-capture.md) | Use `capture_sglang` around a supported state update and route verify, resolve and copy through it | Accepted path, source generation and recorded state selection |
| [PyTorch distributed](docs/collective-capture.md) | Use `AllReduceCapture` per rank, then `collectives --world-size N --require-formal` | Same in-place SUM sequence and no recorded buffer reuse before completion |
| [CI](docs/formal-ci.md) | Require both tools and a [separate plan](docs/trace-proofs.md#check-an-independent-schedule) when available | Fail on unexpected findings, missing coverage or checker disagreement |

**Scope.** The compiler checks 71 Rattle function contracts. AnTT checks
inductive arguments and arithmetic obligations. A successful replay covers
the specified transitions on the recorded input. It assumes faithful
instrumentation and trusted tools. It does not establish model accuracy,
GPU memory ordering or the correctness of arbitrary kernels.

### Reconstruct evidence with Python alone

From a checkout, the following also works without prebuilt tools, third-party
packages or a GPU.

```sh
python -m pip install .
triton-guard sample ownership --out copy.jsonl
triton-guard prove copy.jsonl --model ownership --out proof
triton-guard check-proof proof --against copy.jsonl --model ownership --json
```

The last command rebuilds the evidence from your original recording.
Expect `kind: ok` and `full_check: false` until you run the formal tools.
To catch a short copy, change just the second destination word from 42
to 0 using the bundled faulty recording.

```sh
triton-guard sample copy-mismatch --out short.jsonl
triton-guard prove short.jsonl --model ownership --out broken
triton-guard check-proof broken --against short.jsonl --expect copy_mismatch
```

Omit `--expect copy_mismatch` to require a clean trace. The same check then
exits 1. Use fresh output paths for each export.

### Catch missing observations

If a copy reports one word and snapshots only that word, a lost second
word is invisible. Use the scheduler's intended width as a separate
input. Try this with a [real CUDA copy](docs/results/cuda-history/cow-short.jsonl)
and a [two-word plan](examples/plans/cow.jsonl).

```sh
trace=docs/results/cuda-history/cow-short.jsonl
triton-guard prove "$trace" --model ownership --coverage examples/plans/cow.jsonl --out observed
triton-guard check-proof observed --model ownership --against "$trace" \
  --coverage examples/plans/cow.jsonl --require-coverage --expect copy_mismatch
```

The fault is at word 1 on block 2. A truncated recording cannot satisfy
the same plan. [Collect your own data](docs/trace-proofs.md#check-an-independent-schedule)
or run a [vLLM write and full readback](docs/prefix-model.md) on CUDA.

### Require formal verification

[Build the pinned tools](docs/trace-proofs.md#build-and-check-the-tools) and run

```sh
triton-guard check-proof proof --against copy.jsonl --model ownership \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal --json
```

`full_check: true` means AnTT accepted every reconstructed declaration
and the compiled Rattle driver agreed with every recorded decision and
control. The [library proofs](rattle/README.md) cover the specified
functions. The recorder, Python extraction and toolchain remain trusted.

| What to verify | Model | Try a fault with `triton-guard sample` |
| --- | --- | --- |
| [A prefix surviving multiple appends](docs/prefix-model.md) | `prefix` | `prefix-overwrite` |
| [Ownership, reuse and copied words](docs/ownership-model.md) | `ownership` | `copy-mismatch` |
| [Accepted paths and final state](docs/speculation-model.md) | `speculation` | `invalid-path` or `stale-source` |
| [Write tickets, cancellation and late callbacks](docs/ticket-model.md) | `tickets` | `duplicate-complete` or `pending-write` |

For a single tensor view, [check the layout](docs/layout-contracts.md)
with the same driver. This example finds a different row pitch at row 1.
The command exits 1 with `kind=layout` and `rattle=passed` when both
implementations identify the same fault. It does not allocate a tensor.

```sh
triton-guard check --rows 2 --cols 2 --stride 2 --kernel-stride 4 \
  --storage 5 --rattle "$RATTLE_BIN" --json
```

Use [reduced failure certificates](docs/proofs.md) to share a smaller
reproducer for a specific disagreement.

### Replay a late write with the published package

Use Python 3.10+ in a virtual environment. The core checks need no GPU,
model weights or third-party runtime dependencies.

```sh
python -m pip install triton-guard
triton-guard demo sglang-51164
triton-guard minimize --out late-write
triton-guard verify late-write
```

```text
REPRODUCED  lifetime  stale_write  step 3  request r0
```

Request `r0` scheduled a write to block 5. By the time it completed,
another request owned the same block. The demo keeps four of six events.
Use a fresh output directory on each run.

**Checking a fix?** Run `triton-guard inspect` on a fresh recording.
**Reviewing a bug report?** Run `triton-guard verify` on its directory.
The first command expects a clean trace. The second expects the exact
reported failure and reads only `report.json` and `trace.jsonl`.

## Replay a real vLLM run

Version 1.1 includes two recordings from Qwen3-0.6B on one NVIDIA A10.
The following command works from any directory after installation.

```sh
triton-guard audit-run --example boundary
```

Check **10 pairs, 140 batches and 3,160 planned writes** on a CPU. In the
original experiment each request crossed a page boundary. Recording added
a median 2.00% to paired generation time in this workload.
[Read the measurements and limits](docs/vllm-runs.md).

### When every batch passes

In this [three-step example](examples/prefix-overwrite.jsonl), request
`r0` pauses, `r1` writes slot 8, then `r0` returns expecting its original
prefix. Every address agrees with the page table in its own batch.
Export the conflicting steps from the installation and replay them locally.

```sh
triton-guard minimize --continuity --out resumed
triton-guard verify resumed
```

```text
REPRODUCED  continuity  prefix_overwrite  step 2  request r0
```

Use [continuity](docs/continuity.md) for consecutive, append-only batches
with stable page assignments. For legitimate page moves, rollback or
preemption, check [allocation events](docs/lifetime.md) separately.

## One misplaced token

```sh
triton-guard inspect examples/model-middle.jsonl
```

This [recorded example](docs/model-replay.md) intentionally exits 1. In a
two-request batch with 17 tokens each, request `r0` owns physical block 2.
Token 8 belongs at **2 × 16 + 8 = 40**. The test driver sends it to **88**,
a valid slot in a free page. A bounds check accepts both.

| Controlled prefill test | Bad batches found out of 8 | Next greedy tokens changed out of 24 |
| --- | ---: | ---: |
| Correct mapping, either model | 0 | 0 |
| Middle write redirected, SmolLM2-135M | 8 | 0 |
| Middle write redirected, Pythia-70M | 8 | 8 |
| Last write redirected, either model | 8 | 8 |
| Request rows rotated, either model | 8 | 24 |

Each row reports per-model counts. In the middle-write test, the model
scores changed in every batch. Comparing generated tokens alone missed all
eight SmolLM2 faults. We ran pretrained models with CPU tensors and two
pinned vLLM kernels under the Triton interpreter. The driver injected the
faults after checking the kernels against an independent address calculation.
[Method, exact revisions and results](docs/model-replay.md).

## From a worker to a bug report

![Worker observations, CPU checks and a portable Python test](docs/architecture.svg)

Already have an in-process, eager, single-device vLLM test? Wrap its
generation call. See [worker setup and supported configurations](docs/vllm.md)
before constructing the engine.

```python
from triton_guard import capture_vllm_llm

with capture_vllm_llm(llm, "trace.jsonl"):
    outputs = llm.generate(prompts, sampling_params)
```

The observer reads device metadata and can synchronize the GPU. Use a
short capture window. For a failure, try the recorded example below or
substitute your own trace.

```sh
triton-guard minimize examples/model-middle.jsonl --out repro
triton-guard verify repro
```

[Inspection](docs/inspect.md) reports a request, token, expected slot and
observed slot. [Reduction](docs/reproduce.md) removes unrelated rows and
tries to shorten event histories within a trial budget. Review page
IDs, lengths and aliases before sharing. A recipient without the package
can review the bundled Python and run `python -B -S repro/test_repro.py`.

## Choose a check

| Symptom | Start here |
| --- | --- |
| A paused request resumes with the wrong prefix | [Check adjacent steps and page reuse](docs/continuity.md) |
| A benchmark report disagrees with captured requests | [Audit a run](docs/vllm-runs.md) or [measure token delivery](docs/vllm-profile.md) |
| A request writes to an unexpected page or cached prefix | [vLLM capture](docs/vllm.md) or [paged KV inputs](docs/paged.md) |
| An old write completes after a page changes owners | [Record allocations, shares and writes](docs/lifetime.md) |
| Speculative decoding selects a discarded candidate | [Check one path](docs/speculative.md) or [replay multiple rounds](docs/rollback.md) |
| Changing buffer capacity breaks a Triton kernel | [Check the launch](docs/launch.md) and [compare full buffers](docs/checks.md) |
| Throughput improves but tail latency regresses | [Compare paired measurements](docs/performance.md) in [GitHub Actions](docs/ci.md) |

A trace describes observed metadata. If the table and slots agree on the
same wrong page, check ownership separately. Detecting unrecorded writes or
races requires additional instrumentation.

## A historical kernel regression

![Request B writes into the unused half of A when the kernel uses four active steps as an eight-slot stride](docs/row-pitch.svg)

In our [A10 replay of SGLang #51164](docs/evidence.md#sglang-mamba-on-cuda),
all verification outputs matched. The old kernel still wrote request B's state
into request A's spare slots. Reusing the cache gave **0 instead of 108** in
one output channel. Run `triton-guard demo` for [seven before/after pairs](docs/cases.md).

The [Rattle library](rattle/src/lib.rt) gives preconditions and
postconditions for row offsets, physical slots, prefix conflicts and state
copies. See [proof checks](docs/proof-ci.md) for the deliberate errors
used to test the checker.

## Contribute

Run `python -m unittest discover -s tests -v` and `triton-guard demo`.
See the [architecture](docs/architecture.md) to add a recorder,
[experiments](examples/README.md) to reproduce kernel tests and the
[contribution guide](CONTRIBUTING.md) to submit a regression.

[Apache License 2.0](LICENSE)
