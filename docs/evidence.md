# Experiment record

The [3.0 verification record](results/verification-3.md) separates
Rattle proofs, generated obligations, replayed framework data and live
distributed tests. Start there for the current commands and limits.

The [2.0 verification record](results/verification-2.md) covers the Rattle
library, AnTT proofs, and synchronized cache readbacks on four A10 and
eight RTX 3080 devices. The [six distinct event streams](results/cuda-history)
can be replayed offline.

For the two pretrained models, see the [controlled KV replay](model-replay.md).
It compares a clean continuation with three injected faults in eight batch
shapes per model on Windows. The Linux runs below cover separate tests.

The CPU runs below used two x86-64 Linux hosts with Python 3.13.13,
PyTorch 2.14.0+cu130 and Triton 3.8.0. Both used the interpreter for the
Triton examples. The CUDA version in the PyTorch package identifies the
build of the library. The example's `device` and `interpreter` fields
identify the execution mode.

## vLLM generation on CUDA

The [Qwen3-0.6B capture study](vllm-runs.md) used Triton Guard 1.0.0
on one NVIDIA A10. Both workloads ran ten pairs of generation calls.
All timed outputs matched the corresponding warm-up token for token.
Median paired capture overhead was 2.27% for four short prompts and
2.00% for four inputs around a 64-token page boundary. These numbers
include recording and synchronization on that engine.

Triton Guard 1.1 can [audit both archives offline](vllm-runs.md#audit-the-archives).
They contain 260 batches and 4,050 planned writes. The timing results
belong to the original 1.0.0 runs.

## SGLang Mamba on CUDA

We ran the [pinned before and after implementations](../examples/README.md#run-the-sglang-mamba-kernel)
on one NVIDIA A10 with the Python, PyTorch and Triton versions above.
Each of the 16 runs used a two-request verification call and a one-step
call to the same SGLang operator. All verification outputs matched.
The four old, padded runs corrupted the cache. Both dtypes gave the
same results in each row of this table.

| Version | Capacity | Path | Wrong live slots | Changed spare slots | Next output for A, B | Expected |
| --- | ---: | --- | ---: | ---: | --- | --- |
| Old and fixed | 4 | Sequential | 0 | 0 | 44, 108 | 44, 108 |
| Old and fixed | 4 | Tree | 0 | 0 | 36, 84 | 36, 84 |
| Old | 8 | Sequential | 4 | 4 | 44, 0 | 44, 108 |
| Old | 8 | Tree | 4 | 4 | 36, 0 | 36, 84 |
| Fixed | 8 | Sequential | 0 | 0 | 44, 108 | 44, 108 |
| Fixed | 8 | Tree | 0 | 0 | 36, 84 | 36, 84 |

The table shows one output component per request. We set the transition
matrix and skip term to zero, with unit time step and projections. Each
of the four state channels adds the current input to its parent. Request
B sees inputs 5, 6, 7, 8. The last state in the chain is 26. The tree
visits steps 0, 2, 3 and ends at 20. After manually accepting step 3 and
adding one more unit input, summing the channels gives `4 × (26 + 1) = 108`
or `4 × (20 + 1) = 84`. The old padded kernel left B's slot at the
sentinel value of −1, giving `4 × (−1 + 1) = 0`.

The [CUDA run](results/sglang-mamba-cuda.json) checked the live and padding
error counts, the full verification output and per-request next-step
agreement. We then strengthened the negative controls to compare every
misplaced value and every next-step element to the predicted bad result.
The [CPU interpreter run](results/sglang-mamba-cpu.json) passed these
extra checks and reproduced all 16 CUDA result records. The added assertions
have only been run in interpreter mode.

The pitch supplied to the guard was derived manually from each revision.
The test disables PDL, uses controlled inputs and selects the last candidate
itself. No model weights, server or token sampling are involved. These
observations cannot quantify end-to-end accuracy or performance.

## Reduced kernels and unit tests

- An independent element-by-element reference and boundary assertions
  exercise 2,411 small or analytically bounded inputs. These include
  overlapping candidate rows, storage slack, a single row, signed 32-
  and 64-bit thresholds, and simultaneous failures.
- The [Mamba example](../examples/mamba_stride.py) writes a unique value per
  active slot and compares the entire allocation, including padding. Each
  host observed 28 mismatches among 35 two-request inputs for the packed
  pitch. Across that group 84 live slots were wrong and 50 unused slots
  changed. The corrected pitch and both 35-input one-request controls
  matched. All 140 checker decisions per host agreed with the observed writes.
- The [offset replay](../examples/replay_offsets.py) evaluates 17,722 row
  bases across seven before/after pairs per host. The Triton and PyTorch
  products agreed. The first disagreements matched the four layout cases
  and three signed-width cases. All corrected formulas passed.
- Both hosts ran the unit suite with the optional PyTorch integration.
  With `ANTT_BIN` set, all 27 tests passed. The second host passed 26 and
  skipped the one AnTT integration test.

The two reduced kernels also ran as compiled CUDA programs on the A10.
Their [140 store checks](results/stores-cuda.json) and
[17,722 products](results/products-cuda.json) matched the interpreter
reports on both hosts. These kernels isolate address calculations.

## AnTT

With the [pinned toolchain](../rattle/README.md), the [verifier reports](results/antt.json)
show 4 accepted declarations for the general stride theorem and 142 for
the 14 concrete views, with no proof holes and no reused declarations.
These counts include definitions and helper claims. The checker rejected
both the false row-zero claim and the deliberately changed expected
offset. The runs used the trusted native natural number extension.

## Additional launch replays

The [vLLM PLE and SGLang DCP replays](launch.md) use isolated original
Triton functions in the CPU interpreter. The launch guard blocked the two
historical failures and passed six controls. The driver then executed the
rejected inputs on test allocations to confirm the exact expected wrong
results. See [all eight records](results/launch-cpu.json).

## Reusing a speculative slot

The [two-round CPU test](rollback.md) uses the SGLang Mamba operator under
the Triton interpreter. The test driver selects either the current or the
rejected snapshot of slot 10. A continuation produces 52 with the current
state and 20 with the injected stale state. See the [recorded results](results/rollback-cpu.json).
The driver controls the copy. This test does not run a model or scheduler.

## Rattle

The bootstrapped Rattle compiler checked the [seven functions](../rattle/src/lib.rt)
with proofs enabled. Four deliberate errors failed their return goals.
The mutations compared pitch with active width, accepted 2³¹ in signed
32 bits, discarded the within-block slot offset or accepted a stale source.
The compiled driver matched Python on all 14 fixture variants, four
signed-width controls, six slot calculations and six copy decisions.
The driver in 0.1.0 also replayed three
inputs in `examples/views.jsonl`.
See [selected output](results/rattle.txt) and
[commands and scope](../rattle/README.md).

## Time per CPU check

Median microseconds per call for selected **before** fixtures, rounded to two
decimals. Each host ran 101 timed batches after five warmup batches. See
[method and controls](../benchmarks/README.md). The walk stops at the first
error and returns only its kind and row. The guard includes metadata
validation and allocates a full diagnostic record on every call.

| Case | Rows | Guard A | Walk A | Guard B | Walk B |
| --- | ---: | ---: | ---: | ---: | ---: |
| SGLang #51164 | 2 | 3.24 | 0.77 | 3.21 | 0.76 |
| vLLM #61938 | 257 | 3.36 | 28.62 | 3.34 | 28.50 |
| SGLang #51285 | 821 | 3.45 | 96.12 | 3.43 | 94.35 |
| vLLM #47671 | 7,769 | 3.43 | 903.76 | 3.44 | 899.77 |

The direct walk is cheaper for the two-row case. The fixed-operation check
benefits from avoiding a long scan when the first bad row occurs late.
These are Python implementation measurements on shared hosts. Raw reports
include p95 batch averages and the remaining controls.

- [Host A timings](results/cpu-a.json) · [Host B timings](results/cpu-b.json)
- [Interpreter stores](results/stores.json) · [Interpreter products](results/products.json)

## Reproduce

```sh
python benchmarks/check.py --json
python examples/mamba_stride.py --device cpu --json
python examples/replay_offsets.py --device cpu --json
```

See [the example setup](../examples/README.md) for optional dependencies.
The [AnTT and Rattle programs](../rattle/README.md) have their own scope and
toolchain. They are separate from these measurements.
