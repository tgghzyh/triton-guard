# Verification record for the 2.0 candidate

## What the library guarantees

The [Rattle library](../../rattle/src/lib.rt) checks 34 total functions.
For example, a successful speculative commit requires the matching
owner, phase, generation, source tag and physical slot of a live terminal
node. Reusing a page changes its tag only after its reference count
reaches zero. The [contracts](../../rattle/README.md) state the precise
domains. The [standalone theory](../../rattle/theory/src/Lib.antt) has
28 accepted declarations and zero holes. Its induction results include
reference conservation, persistent read-only state, strictly increasing
epochs, retained slots and walking the accepted path back to the root.

## Toolchain and controls

The x86-64 Linux build used
[the pinned source](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56).
The compiler was previously bootstrapped from this source with identical
stage 4 and stage 5 outputs. A fresh checkout and a new Bazel output
root reused that compiler and the external dependency downloads.
With upstream checked archives disabled, Bazel checked the standard
library, project library and executable. The final project build in
this workspace used the same standard library. Both project targets
specify `proved = True`. The argument parser and output formatting in the
driver lack a functional specification.

| Input or output | SHA-256 |
| --- | --- |
| Library source | `f94e52a882b5cde6eafd53e99476c131ac0bf092ffb941add10769cbcef92525` |
| Rattle compiler | `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0` |
| AnTT, upstream bootstrap build | `23f542f3dec39b337d6ee1651846a0eb1aef09c70cf72dfded49ebf8b9834509` |
| Compiled replay executable | `1e4290b7fc23c0cce9726778c41cdba7d226191f2b9fbdb34393d06e002a22bb` |

The compiler checked the unmodified library and rejected a separate
[incorrect implementation](../../rattle/check.sh) for each function at
its named return goal. The final mutation pass invoked the compiler
directly against 41 hash-checked logic inputs. The [theory checks](../../rattle/theory/check.sh)
rejected eleven false claims. The compiled executable matched 62 earlier
controls and [143 history controls](../../rattle/replay/model-cases.json).
The [1.2 verification record](proofs.txt) covers the earlier interface.

## Actual GPU writes

On two machines with a combined four NVIDIA A10 and eight NVIDIA GeForce
RTX 3080 GPUs, each device ran four pairs of small workloads. PyTorch was
2.14.0+cu130, Triton 3.8.0 and vLLM 0.35.0rc1.dev861+gcf8d44537.
The SGLang example loaded the hash-checked Mamba kernel at revision
`c0bdbb306b2c60557e2516b0d419eb293544a494`. The workloads used synthetic
inputs with controlled faults. No throughput or accuracy comparison is implied.

| Workload | Control | Injected fault |
| --- | --- | --- |
| [PyTorch copy](../../examples/observe_cow.py) | Source and destination both held [41, 42]. | Destination [41, 0] yielded `copy_mismatch` at word 1. |
| [PyTorch index copy](../../examples/observe_prefix.py) | Ten retained markers were unchanged. | The first change was slot 25 at step 1. Slots 8 and 9 changed at step 2. |
| [vLLM FP16 cache store](../prefix-model.md) | Readbacks matched the host reference across both 8 × 4 × 2 × 64 tensors after each of four batches. | Three previous slots were overwritten. The first was 25, in agreement with the observed `prefix_overwrite`. |
| [SGLang verify and decode](../../examples/sglang_rollback.py) | Copying generation 8 from slot 10 yielded 52. | Substituting generation 7 at that same slot yielded 20 and `stale_source`. |

All 96 recordings matched their independently specified outcomes and
[plans](../../examples/plans) in offline reconstruction, AnTT and compiled
Rattle replay. This included 3,084 ordered calls and 2,388 per-trace
arithmetic facts. Repetitions produced the same six JSONL streams across
cards. PyTorch and vLLM used identical prefix schedules. The
[archived streams](cuda-history) include each distinct trace once.

## Offline reproduction

Use the [toolchain instructions](../trace-proofs.md#build-and-check-the-tools)
to build and check the library. With both absolute tool paths exported,
run `python ci/check_models.py --all-captures --require-formal`. It checks
the following 36 recordings. Decisions count every occurrence. Claims
count distinct facts within each recording.

| Inputs | Recordings | Decisions | Claims |
| --- | ---: | ---: | ---: |
| Three models, clean and fault fixtures | 10 | 206 | 211 |
| CUDA histories with independent plans | 6 | 183 | 140 |
| A10 boundary generation workload | 10 | 6,230 | 2,850 |
| A10 short generation workload | 10 | 2,650 | 1,900 |
| Total | 36 | 9,269 | 5,101 |

All 36 results matched. The [20 A10 generation traces](../vllm-runs.md)
contain 900 nonempty resumes and record planned writes. The CUDA
experiments separately checked actual buffer values. Each proof concerns
the supplied evidence. Neither the recorder, Python extraction, driver
I/O, compiler, GPU kernel nor model as a whole is formally verified.
See the [trust assumptions](../trace-proofs.md#what-is-proved).
