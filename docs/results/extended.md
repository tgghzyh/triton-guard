# GPU verification record for 3.1.0

The 3.1 wheel includes the GPU fixtures. Strict replay needs
[matching proof tools](../tools.md#development-builds). The [3.0.0 release](verification-3.md) predates
the scatter driver, SGLang HTTP probe and two-host checker.

Two Linux hosts each provided two A10s and four GeForce RTX 3080s.
The device tests used PyTorch 2.14.0+cu130 and Triton 3.8.0. The workers
recorded data on CUDA. We copied the evidence off the machines and ran
the strict checks on a CPU with AnTT and the compiled Rattle replay.

## Reproduce a finding without a GPU

From an empty directory with the 3.1 wheel installed, run
`triton-guard replay-gpu triton-6-wrong-address` or
`triton-guard replay-gpu sglang-reuse`. These commands use Python by
default. Pass `--require-formal` to require AnTT and Rattle. For independent
replay of every SGLang layer, pass `--all-layers` instead.

Run the [four scatter recordings](scatter-gpu/README.md) or the
[SGLang HTTP recordings](sglang-gpu/README.md). All use synthetic inputs.
From this checkout, run both sets with Python 3.10+ and absolute paths
to the two executables. The standard test suite also runs the fixtures
without the executables, in which case it only checks Python replay.

```sh
export PYTHONPATH="$PWD/src"
export ANTT_BIN="${ANTT_BIN:?set ANTT_BIN to the AnTT executable}"
export RATTLE_BIN="${RATTLE_BIN:?set RATTLE_BIN to the Rattle replay executable}"
python3 -B -m unittest discover -s tests -p test_gpu_recordings.py -v
```

The first stale write in the reuse control affects slot 1 at step 28.
The original owner released it. A later request received generation 2.
Changing that request's write to generation 1 breaks the saved plan.
Checking the modified history separately produces `stale_write`. The
unchanged service capture passes both proofs.

## What ran

| Experiment | Workload | Result |
| --- | --- | --- |
| [Triton scatter](../scatter-model.md) | Widths 2, 6, 8 and 16 on each host, three launches per recording | 8 clean, 8 missing writes, 8 wrong addresses, 8 value mismatches and 8 changes outside the intended writes. All 40 traces matched their interpreter references byte for byte. |
| [vLLM cache readback](../vllm-scatter-capture.md) | FP16 and BF16 on each GPU family per host, two launches per recording | All 8 clean. Same-precision pairs agreed across device families. All 12 offline mutations were detected. |
| [vLLM worker](verification-3.md#check-the-worker-against-the-scheduler) | Qwen3-0.6B, short and page-boundary workloads on each GPU family per host | All 256 generated token IDs matched the respective uninstrumented runs. All 8 prefix histories and plans matched the 3.0.0 fixtures after canonicalization. Losing the final event or final plan entry failed in all 16 controls. |
| [SGLang service](../sglang-service.md) | Qwen3-0.6B on an A10 and an RTX 3080. Two requests with 1,024 slots, then ten with 64 slots, on each device | All 96 output tokens agreed with greedy baselines. All 96 forwards, 2,688 observed layer calls and 612 ownership events matched the respective plans. Both 64-slot runs recycled 21 slots. |
| [SGLang Mamba](../../examples/capture_sglang_history.py) | Two generations on each GPU family. Fresh state through fused scatter, stale control through an explicit copy | Fresh copies decoded to 52. Copying the earlier snapshot produced 20 and `stale_source` at step 5 on both devices. |
| [Two-host async SUM](../multinode.md) | NCCL on GPU and Gloo on CPU. Each used 2, 6 and 12 total ranks, evenly split by host | 6 sessions and 18 SUM rounds passed with 240 events. AnTT checked 1,152 exact SUMs and 6,528 cross-rank result equalities. |

The vLLM revision was `0.35.0rc1.dev861+gcf8d44537`. The SGLang service
and fused scatter used revision `dd7daa93117414b692f367a5a054ec3f9242dcbe`.
The Mamba update kernel was pinned separately to
`c0bdbb306b2c60557e2516b0d419eb293544a494`. The fresh and stale event
streams match the earlier [CUDA fixtures](cuda-history) after parsing.

## What the checks establish

- **Cache stores.** The 48 scatter records cover 136 launches. Strict
  replay included a separate check of the tail after each of the 32
  injected faults. Together these checks used 52,496 Rattle decisions
  and 32,936 AnTT claims. The diagnostic Triton kernel records addresses.
  The vLLM probe recovers visible locations from unique markers in a
  synthetic cache. An overwritten intermediate store can escape readback.
- **Service histories.** Python checks the HTTP responses, scheduler,
  allocator and all layer locations for agreement. The service proofs
  check the resulting prefix and ownership histories. An extra offline
  audit rebuilt each of the 28 layers independently in each run. All 112
  replays passed. All layers in a run had the same address sequence.
  Each misdirected store failed the batch check. A consistent table and
  store remap invalidated the original certificate and yielded a verified
  `page_changed` counterexample on the next append. For all 42 recycled
  writes, changing the generation in a copy failed coverage and yielded
  a separately verified `stale_write`.
- **Collectives.** Rattle checked 480 decisions. AnTT checked 126
  scheduling claims in addition to the numerical equalities. Offline
  controls detected 36 schedule faults, 18 false arithmetic claims
  and 54 identity, input or file-integrity changes. The NCCL run used
  sockets with InfiniBand disabled. These small exact vectors do not
  characterize rounding, network performance or arbitrary collectives.
  Host-linked receipts and server logs are kept out of the fixtures.

These are checks on recorded inputs and transitions. They rely on the
capture process. They do not certify model semantics, every GPU memory
operation or arbitrary concurrent serving. The probes synchronize work
and should be run separately from throughput measurements.

## Stream, attention and quantization checks

Each of two hosts ran one capture per probe on an A10 and one on an
RTX 3080. Each worker saw one GPU. All 12 CUDA recordings passed CPU
replay with both checkers. Captures used PyTorch 2.14.0+cu130.

| Probe | Recordings | Work checked in each recording |
| --- | ---: | --- |
| [Memory](../memory.md) | 4 | Two CUDA streams, nine events, two cross-stream waits, 85 decisions and 59 concrete AnTT goals |
| [Attention](../attention.md) | 4 | Eight cases, 80 mask cells, two empty rows and 1,660 scalar comparisons. The largest absolute error across runs was 1.49 × 10⁻⁷ with a tolerance of 2⁻¹⁶. |
| [Quantization](../quantization.md) | 4 | Two 16-term cases, 231 decisions and 654 concrete goals. Every prefix met its propagated budget. |

[Recovery](../recovery.md) used three local CPU processes on Windows
and again on Linux. A leader exited with an uncommitted value of 22.
The rejoined replica retained only the committed value 11 and installed
the new log [11, 33]. Both recordings had the same digest. Replay
rejected a repair using 22. These runs exercised process failure, separate
from the multi-host collective and KV experiments.

The [independent finite check](../../ci/check_inference.py) matched 8,717
answers between reference calculations, Python and the Rattle executable.
The [decision checks](../assurance.md) also compared 803 fixed answers.
An additional [boundary check](../../ci/check_decisions.py) compared 32,779
direct inputs, 182 controls and 720 composite layouts against the driver.
The scheduler state explorer visited 568 states and checked 24,992
transitions, of which 1,912 were legal. Its state space is bounded.
The general waiting theorem uses the FIFO and idle assumptions described
in [progress](../progress.md).

## Toolchain and regression checks

The [Rattle library](../../rattle/README.md) has 96 checked contracts.
The source gate rejected all 96 mutated implementations. AnTT admitted
164 declarations without holes and rejected 67 false variants. The
current Rattle sources match the source-gate archive byte for byte.
The replay and AnTT binaries had these SHA-256 digests.

| Executable | SHA-256 |
| --- | --- |
| Rattle replay | `b08501707bf4de97b69987c7507f1d127c91b2e30e1b6006c1dd905e2ecf7575` |
| AnTT | `e744ef00f5e4636d4618052cde94434d1ac89df1df5c78fa754c0e29a6ef7176` |

The [model suite](../../ci/check_models.py) passed all 40 recordings
with both checkers. The scheduler [correspondence check](../../ci/check_scheduler.py)
compared 232,323 direct cases, 4,600 emitted decisions and 32 fixed
controls. All 236,955 answers matched. See the [inventory](../contract-inventory.md)
for the mapping between contracts, mutations and driver cases.

## Additional workloads

- The [preemption recording](../schedule.md) ran on CPU, two A10s and
  two RTX 3080s. Each 33-event replay had the same eight producer
  edges, 608 Rattle decisions, 106 distinct arithmetic obligations and
  four protected intervals. The GPU runs used separate CUDA streams.
- On two A10s, [vLLM and Transformers](../numerics.md) selected the same
  eight tokens. The largest absolute difference in log probability was
  0.007214 nats, rounded up. Exact equality failed at request 0, step 0.
  SGLang FP16 also matched all eight token IDs, with a maximum difference
  of 0.003253 nats, rounded up. Both the default and exact-equality
  verdicts passed formal replay. Repeating all three captures on RTX
  3080s produced the same selected tokens. The maximum absolute errors
  there were 0.007215 nats for vLLM and 0.003250 nats for SGLang.
  Each comparison used the FP32 reference recorded on its own GPU family.
- The [four vLLM variants](../vllm-runs.md#additional-experiments)
  added 40 matched generation pairs on the two GPU families. All
  captured histories passed prefix verification without scheduler
  coverage.
- Local Gloo groups of 2, 6 and 12 CPU workers exercised
  [distributed KV](../distributed-kv.md) with two simulated node identities on
  one physical host. The 12-worker run checked 576 writes, 192 SUM values
  and 2,112 broadcast equalities. The earlier two-host SUM experiments
  cover collective buffers.

### Two-host KV transfer

We repeated the three-step workload on two physical hosts. Each row
shows counts for **one** run. Both backends passed at each size. NCCL
used one GPU per rank and Gloo used CPUs.

| Ranks per host | Writes | SUM values | Broadcast equalities | Outputs checked |
| --- | ---: | ---: | ---: | ---: |
| 1 | 96 | 192 | 192 | 384 |
| 3 | 288 | 192 | 960 | 1,152 |
| 6 | 576 | 192 | 2,112 | 2,304 |

All six runs passed ownership and scatter replay per rank, collective
ordering and the numerical checks. In separate offline copies we
changed one slot map, source word, address, readback word, owner,
generation, input, output, preceding receipt or final receipt per trial.
We reissued the outer manifests for each copy. The checker rejected all
60 changes. These are injected errors. Raw rank records remain private.

### Installation

The 3.1.0 wheel passed 631 tests without skips in a Linux
environment with both formal tools, PyTorch CPU, Transformers, the Triton
interpreter and Gloo. The [Windows offline kit](../tools.md#windows-with-wsl2) was tested
on x86-64 Ubuntu in WSL2 without pip, including paths with spaces.
