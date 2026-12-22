# Changes

## 3.2.0

- [Replay speculative decoding records](docs/spec-decode.md) with
  `triton-guard spec-decode` or `check_spec_decode`. Compare returned tokens
  and candidate score bits, and check how a draft budget is allocated.
- Export the bundled example with `triton-guard sample spec-decode --out draft-check.jsonl`.
  Run `triton-guard spec-decode draft-check.jsonl` on a CPU. With the
  [matching verification tools](docs/tools.md), add `--require-formal` to
  replay the distinct integer comparisons with Rattle and AnTT.

## 3.1.0

- [Check stream visibility and races](docs/memory.md), including readbacks
  from two CUDA streams. Replay [attention](docs/attention.md) with both
  rotary layouts, window edges and fully masked rows.
- Bound each [FP8 and INT4 dot-product prefix](docs/quantization.md). Test
  [replica failover](docs/recovery.md) and [FIFO deadlines](docs/progress.md).
- Cross-check the Python verdicts against an executable translation of the
  [96 Rattle functions](docs/contract-inventory.md). CI compares syntax trees
  and independent answers, including eight new contract mutations.

- [Replay a sealed schedule](docs/schedule.md) with shared pages, preemption
  and asynchronous completions. Add thirteen Rattle contracts, finite-domain
  driver comparisons and [induction over pinned intervals](rattle/theory/README.md).
- Require a same-generation producer for every read and share. Check
  coverage of [each source contract](docs/contract-inventory.md) in CI.
- [Compare selected-token probabilities](docs/numerics.md) with FP32
  recomputation and [check distributed KV transfers](docs/distributed-kv.md).
- [Inspect local package compatibility](docs/compatibility-matrix.md)
  and [reduce a failure to an offline replay](docs/diagnose.md).

- Replay six bundled GPU captures on a CPU with `replay-gpu`. Require
  separate prefix proofs for every SGLang layer with `--all-layers`.
- Run `capture-vllm-scatter` and `capture-sglang-service` from an installed
  wheel. Development builds require a matching offline tool pair.

- Check [KV scatter](docs/scatter-model.md) addresses and readbacks, including
  a [vLLM readback probe](docs/vllm-scatter-capture.md).
- Add [two-host SUM](docs/multinode.md) and [SGLang HTTP](docs/sglang-service.md)
  recordings with offline verification. Use `--reuse` to check real slot
  recycling or replay the [A10 samples](docs/results/sglang-gpu/README.md) on a CPU.
- Run the [offline kit from Windows](docs/tools.md#windows-with-wsl2)
  using an existing WSL2 distribution, even without pip.

See the [3.1 verification record](docs/results/extended.md).

## 3.0.0

These are development milestones included in 3.0. They share one
version and one set of compatible proof tools.

- **2.1 · Installation and CI.** [Install and self-test](docs/tools.md)
  the pinned Linux executables, verify an original recording in one step,
  and run separate [source and release checks](docs/formal-ci.md).
- **2.2 · Framework capture.** [Record eager vLLM and SGLang state updates](docs/framework-capture.md)
  and verify the history on normal exit.
- **2.3 · Stateful proof obligations.** Carry block generations, pending
  writes, issued tickets, prefix progress and speculative rows across
  transitions. [Migrate history proofs](docs/compatibility.md) to schema 3.
- **2.4 · Distributed checks.** [Compare asynchronous in-place SUMs](docs/collective-capture.md)
  across ranks and reject early buffer reuse, stale epochs and missing completions.
- **2.5 · Counterexamples.** Search for a single changed value, [visualize
  the first failing event](docs/counterexamples.md) and reconstruct the
  report from independent inputs.
- **3.0 · Integrated verification.** Use the same Rattle replay, AnTT
  obligations and expected-finding policy from Python and the CLI.
  See the [verification record](docs/results/verification-3.md).

## 2.0.0

- Export evidence from an original recording with `prove`, then use [check-proof](docs/trace-proofs.md) as a CI gate. It requires a clean recording by default. Use a precise expected diagnosis to test a fault.
- Check KV reference counts and ownership, speculative paths and commits, and multi-page prefix histories with Rattle. Replay every call in order and compare every recorded prefix write with its logical slot.
- Use `--coverage` to bind an independent scheduler plan. Require it in CI with `--require-coverage`. Regenerate development trace certificates for manifest schema 2.
- Track issued writes with the [tickets model](docs/ticket-model.md). Reject stale callbacks, a second completion and page operations that cross an outstanding write.
- Verify [layouts](docs/layout-contracts.md) with `check --rattle` or `verify_layout()`. Compare the first failing row, cause, signed product limit, storage bound and witness.
- Bind the exact diagnosis and step, independently consume the schedule and require the key arithmetic facts before invoking AnTT. Re-export proofs from earlier development builds.
- Ship ten JSONL samples, a batched Rattle driver and offline checks for 39 histories. Add [CUDA examples](docs/results/verification-2.md) for vLLM cache stores, PyTorch detach copies and SGLang state reuse.
- Retain the 1.x APIs for reduced failures. See [migration](docs/compatibility.md).

### Development milestones included in 2.0

- **1.5** checks [speculative acceptance paths](docs/speculation-model.md), final copies and producer generations.
- **1.4** checks [ownership and copy-on-write](docs/ownership-model.md), including synchronized source and destination observations.
- **1.3** checks [multi-page prefixes](docs/prefix-model.md) across recorded appends.

## 1.2.0 (merged)

- Check prefix conflicts, page continuity and generation decisions with [Rattle contracts](rattle/README.md).
- Export [proof evidence](docs/proofs.md) for overwritten prefixes, changed pages, delayed writes and stale speculative copies. Rebuild it from recordings with `verify-proof`.
- Add positive and negative proof tests, a strict `--require-formal` mode and a controlled remap experiment on a copy of an A10 recording.

## 1.1.0

- Check append-only batch histories with [continuity](docs/continuity.md). Reduce cross-step failures with `minimize --continuity` and verify the resulting offline reports.
- [Audit paired generation directories](docs/vllm-runs.md) and try two included A10 recordings with `audit-run --example short` or `--example boundary`.
- Add optional mixed, shared-prefix and page-boundary generation workloads and an [offline engine profiler](docs/vllm-profile.md).
- Add both offline checks to the GitHub Action, exercise Python 3.10 through 3.14 in the package workflow and give PyPI a standalone installation guide.

## 1.0.0

- Document the 1.x compatibility policy for CPU checks, trace formats, bundles and CLI exit codes.
- Add a real-model KV replay with clean, single-token and cross-request controls. Compare two vLLM Triton kernels with an independent tensor planner on CPU.
- Provide a paired vLLM generation driver for testing output equivalence and recording costs on one device.
- Add a recorded wrong-slot example, bilingual quick starts, an architecture diagram and a guide for new trace producers.

## 0.9.0

- Inspect a captured trace with one command, including counts, the first diagnostic and a suggested next check.
- Verify reduced reports with the installed checkers without executing any code from a bundle.
- Add an opt-in context for in-process vLLM generation. Compare active device indices with the live request registry when available.

## 0.8.0

- Reduce failing batch, page and speculative traces into standalone Python tests with the original and reduced diagnostics.
- Add optional replay, lifetime and rollback checks to the GitHub Action.
- Run the standalone example without site packages in the wheel test workflow.

## 0.7.0

- Check speculative copies across rounds and report stale snapshots at the correct physical slot.
- Translate SGLang Mamba verify arguments and replay a controlled two-round failure in the CPU interpreter.
- Check the slot and producer generation together in Rattle and compare six copy decisions with Python.

## 0.6.0

- Track [KV page generations](docs/lifetime.md) through allocation,
  sharing, detachment and reuse. Flag writes from retired generations.

## 0.5.0

- Capture live block tables and slot plans from a single [vLLM v1 runner](docs/vllm.md).
- Replay pseudonymous batch records without installing PyTorch, vLLM or CUDA.

## 0.4.0

- Compare paired latency and throughput measurements with `triton-guard perf`.
- Check layouts, cache writes, state copies and performance reports with a
  [GitHub Action](docs/ci.md) that summarizes failures by group.

## 0.3.0

- Validate physical writes to a [paged KV cache](docs/paged.md), including shared prefixes.
- Check [speculative paths and final state copies](docs/speculative.md).
- Prove the within-block slot calculation in Rattle and replay it against Python.

## 0.2.0

- Wrap individual [Triton launches](docs/launch.md) to inspect or block mismatched row strides.
- Replay the vLLM PLE writeback and SGLang DCP combine kernels in isolation.
- Reject tensor-valued pitches and expose the installed version with `--version`.

## 0.1.0

- Check row pitches, signed row products and full state buffers.
- Replay seven reduced cases and run the pinned SGLang Mamba example.
- Check Rattle contracts and generate AnTT obligations for individual views.
