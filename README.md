# Triton Guard

**Verify AI inference cache invariants with [Rattle](rattle/README.md).**
Two requests can use valid addresses and still corrupt each other's KV cache.
Triton Guard reduces a recorded failure to the relevant events. AnTT checks
proofs about their addresses and order. Compiled Rattle functions with
explicit contracts recheck the decisions.

[中文](README.zh-CN.md) · [Quick start](#quick-start) · [Architecture](docs/architecture.md) · [Experiments](docs/evidence.md) · [CI](docs/ci.md) · [Compatibility](docs/compatibility.md) · [Changes](CHANGELOG.md)

[Proof results](docs/results/proofs.txt) · **11 Rattle contracts** · **8 faulty implementations rejected** · [Four cache counterexamples](docs/proofs.md)

## Quick start

### Check a counterexample from this checkout

In this [three-step trace](examples/prefix-overwrite.jsonl), request `r0`
pauses, `r1` writes slot 8, then `r0` resumes expecting slots 8 and 9 to be
intact. Each batch passes its own address check. The cross-step contract
catches the overlap. Run from the repository root with Python 3.10+.
These evidence commands require version 1.2 or later.

```sh
python -m pip install .
triton-guard minimize examples/prefix-overwrite.jsonl --continuity --out paused
triton-guard certify --bundle paused --out proof
triton-guard verify-proof proof --against examples/prefix-overwrite.jsonl --json
```

This CPU check reproduces the reduction and rebuilds the evidence.
Expect `original: matched`, `antt: not_run`, `rattle: not_run` and
`full_check: false`. For formal verification, [build the pinned tools](docs/proofs.md#run-the-formal-checks)
and require all three checks.

```sh
triton-guard verify-proof proof --against examples/prefix-overwrite.jsonl \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal --json
```

A passing result establishes the reported conflict under the
[recording assumptions](docs/proofs.md#what-the-result-means).
Actual device stores and the model's output need separate observations.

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
