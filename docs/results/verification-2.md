# Verification record for Triton Guard 2.0.0

## What the library guarantees

The [Rattle library](../../rattle/src/lib.rt) checks 62 total functions.
For example, a successful speculative commit requires the matching
owner, phase, generation, source tag and physical slot of a live terminal
node. Reusing a page changes its tag only after its reference count
reaches zero. The [contracts](../../rattle/README.md) state the precise
domains. The [standalone theory](../../rattle/theory/src/Lib.antt) has
43 accepted declarations and zero holes. Its induction results include
reference conservation, persistent read-only state, strictly increasing
epochs, retained slots, ancestry of the accepted path, disjoint packed
slices and conservation of outstanding write tickets. A terminal ticket
cannot complete a second time under the stated transition assumptions.

## Toolchain and controls

The x86-64 Linux build used
[the pinned source](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56).
A [cold build](../cold-build.md) used a new Ubuntu 24.04 environment,
Rust nightly 2026-08-15, Bazel 9.3.1, a fresh Bazel output root and 21
verified registry archives from the original AnTT lock. The independent
GNU AnTT build ran with `--release --locked --offline`, including
`mimalloc 0.1.52` and `libmimalloc-sys 0.1.49`. The upstream musl
bootstrap uses its own allocator.

The compiler started without a seed binary. Stage 1 first stopped at
the default 7,023 MiB process limit while evaluating `Ends`. The reference
script resumed in the same work directory with a 14 GiB process limit
and two jobs, using temporary swap. All 2,679 MIR batches and 418 code
pieces completed. Both the skipped paths and uncompiled functions matched
the upstream lists. Stages 4 and 5 compared equal byte for byte.
The original source checkout had no tracked changes. Compiler hashes
differ from the earlier build. The builds embed different dependency
paths for vendored and registry sources. This record establishes stage
equality within this build only.

Bazel checked the application with the upstream prechecked archives
disabled. Both project targets specify `proved = True`. The argument
parser and output formatting lack a functional specification.

| Input or output | SHA-256 |
| --- | --- |
| Library source | `e1cfda43cef97565e05eb1b281c3ef3ecfe492db10893c7388ca520733e33575` |
| Replay source | `7076de6ac41063b0a88cb9f4c24b06c76fd72ab19f0032aeff823ab250cab20f` |
| Standalone theory | `d33e8fcb2cf415fc15c161748f0419ca97cae99df20bdd2cc72af3222f56160f` |
| Rattle compiler | `d1f3a4fe775e090cf5aea9930d5a35e694679372661772f3e90e0321d9f6937f` |
| AnTT, standalone GNU build | `e744ef00f5e4636d4618052cde94434d1ac89df1df5c78fa754c0e29a6ef7176` |
| AnTT, upstream musl bootstrap | `fcdb8d256ba3168ce69c861e425fd66848540492b8bab8c12db5ea1330974799` |
| Compiled replay executable | `296de072fb8a1ef25493088fdd5fe0775c90322ec100efcc8c885f71cfcf3f50` |

The original library passed. Each of the 62 [deliberate mutations](../../rattle/check.sh)
failed at the named function's return goal. The [theory checks](../../rattle/theory/check.sh)
rejected 17 false claims, and five more mutations of generated projects
failed at the intended facts. The compiled driver matched 68 fixture and
boundary comparisons, [412 history controls](../../rattle/replay/model-cases.json)
and [73 layout controls](../../rattle/replay/layout-cases.json).
The [1.2 verification record](proofs.txt) covers the earlier interface.

## Actual GPU writes

The first check generated new proofs offline from the archived observations.
In the original experiment on two machines with a combined four NVIDIA A10 and eight NVIDIA GeForce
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
Rattle replay. This included 6,444 ordered calls and 5,388 per-trace
arithmetic facts. Repetitions produced the same six JSONL streams across
cards. PyTorch and vLLM used identical prefix schedules. The
[archived streams](cuda-history) include each distinct trace once.

### Fresh device repeat

After the cold build, the same four workload pairs ran again on all
four A10 and eight RTX 3080 devices. The second machine's first preflight
detected another workload and skipped execution. After that workload
exited, a new preflight confirmed the machine was idle. The two runs
then provided 48 recordings each. A monitor checked for competing GPU
processes and was set to withdraw only the test workers.

The 96 new recordings produced 48 clean results, 24 prefix overwrites,
12 copy mismatches and 12 stale sources. All 96 JSONL files matched
their archived counterparts byte for byte. The rebuilt tools checked
6,444 ordered decisions and 5,388 arithmetic facts against the plans
in this repeat. These are repeated measurements of the same six event
streams. The new asynchronous ticket model has separate synthetic tests.
These device runs do not establish hardware callback ordering.

## Offline reproduction

Use the [toolchain instructions](../trace-proofs.md#build-and-check-the-tools)
to build and check the library. With both absolute tool paths exported,
run `python ci/check_models.py --all-captures --require-formal`. It checks
the following 39 recordings. Decisions count every occurrence. Claims
count distinct facts within each recording.

| Inputs | Recordings | Decisions | Claims |
| --- | ---: | ---: | ---: |
| Four models, clean and fault fixtures | 13 | 567 | 374 |
| CUDA histories with independent plans | 6 | 367 | 297 |
| A10 boundary generation workload | 10 | 13,950 | 9,560 |
| A10 short generation workload | 10 | 5,340 | 3,660 |
| Total | 39 | 20,224 | 13,891 |

All 39 results matched. Of these, 27 were expected to be clean and 12
had a specific expected diagnostic. The six CUDA histories above are
also present in the 96 per-device recordings. The two counts overlap.
The [20 A10 generation traces](../vllm-runs.md)
contain 900 nonempty resumes and record planned writes. The CUDA
experiments separately checked actual buffer values. Each proof concerns
the supplied evidence. Neither the recorder, Python extraction, driver
I/O, compiler, GPU kernel nor model as a whole is formally verified.
See the [trust assumptions](../trace-proofs.md#what-is-proved).
