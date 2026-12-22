# Verify a trace in CI

For a strict one-step check with the [installed pair](tools.md), run
`triton-guard verify-trace input.jsonl --model prefix --out proof --json`.
The same arguments accept `--coverage scheduler.jsonl --require-coverage`.
Omit `--out` to leave no proof directory. In Python, call
`verify_trace(path, model="prefix")` and require both `result.ok` and
`result.full_check`. Use [collectives](collective-capture.md) when comparing
rank recordings from a process group.

Start with one question about a particular pool of cache storage. The
model determines what your recorder must observe and which guarantees
you can ask for. Use Python 3.10+ and install this checkout with
`python -m pip install .`.

| Model | Record | Assumptions | Example failure |
| --- | --- | --- | --- |
| [prefix](prefix-model.md) | Consecutive worker batches with page tables and planned slots | Requests resume in one pool with stable pages and aliases | `prefix_overwrite` |
| [ownership](ownership-model.md) | Allocation, share, detach, release and write events | Record the original ticket and complete synchronized copy snapshots | `copy_mismatch` |
| [speculation](speculation-model.md) | Candidate trees, acceptance paths and observed copies | Keep one capacity per pool and tag each source at production | `stale_source` |
| [scatter](scatter-model.md) | Slot plan, per-lane word addresses, source data and complete snapshots | Synchronized reads with one writer per physical word | `untouched_changed` |
| [tickets](ticket-model.md) | Allocation, write plans and terminal callbacks | Every ticket ID is unique and the recorder observes the complete lifetime | `duplicate_complete` |

A legal relocation can violate the prefix model. Use the ownership model
when your system moves pages. Keep the original trace and use a new
output directory on each run. An incomplete observation is an error.

## Record, export and check

The installation contains example traces. Run `triton-guard sample --help`
to see them. Replace the first command with your own capture for a real test.

```sh
triton-guard sample ownership --out copy.jsonl
triton-guard prove copy.jsonl --model ownership --out proof
triton-guard check-proof proof --against copy.jsonl --model ownership --json
```

`prove` reports the first violation or a clean result and exports
obligations. Exit 0 means the export succeeded. The **gate** is
`check-proof`. By default it requires a clean trace. For a regression
test that deliberately introduces a fault, supply its precise diagnosis
using `--expect`.

```sh
triton-guard sample copy-mismatch --out short.jsonl
triton-guard prove short.jsonl --model ownership --out broken
triton-guard check-proof broken --against short.jsonl --expect copy_mismatch
```

| Exit | Meaning for `check-proof` |
| --- | --- |
| 0 | The original recording reproduces the certificate, the result matches the requested kind and every requested tool passed. |
| 1 | The returned evidence, observed kind or a checker result did not match. |
| 2 | Missing or incomplete data, malformed input, invalid options or an unusable executable prevented the check. |

Always require exit 0. `ok` includes the expectation. `full_check` tells
you that both tools checked the evidence, even if the trace failed the
requested policy. Inspect `kind`, `step` and `detail` for the diagnosis.
A skipped tool is `not_run`. A Python-only success leaves `full_check`
false.

## Check an independent schedule

A recorder that reports just one word of a two-word copy can hide the
missing word if it also reports the wrong length. Preserve **a second
source of expectations**. This can be a scheduler log or a test plan
written before launching the workload. Supply the same independent plan
at export and verification. This example uses a captured CUDA fault.

```sh
trace=docs/results/cuda-history/cow-short.jsonl
plan=examples/plans/cow.jsonl
triton-guard prove "$trace" --model ownership --coverage "$plan" --out observed
triton-guard check-proof observed --against "$trace" --model ownership \
  --coverage "$plan" --require-coverage --expect copy_mismatch --json
```

Use JSON Lines with exactly one object per scheduled event in order.
Use the same aliases as in the recording. Preserve integer types.

| Plan | Required fields | Observations excluded from the plan |
| --- | --- | --- |
| [Prefix](../examples/plans/prefix-clean.jsonl) | `step`, `requests`, `lengths`, `prefix_lengths`, `block_size`, `num_blocks` | Physical pages, slot mapping and trace version |
| [Scatter](../examples/plans/scatter.jsonl) | Step, block count, block size, width and slot mapping | `source`, `addresses`, `before`, `after` |
| [Ownership](../examples/plans/cow.jsonl) | All event metadata including both tickets and the expected `words` for every detach | `before`, `retained`, `copied` |
| [Speculation](../examples/plans/sglang.jsonl) | All event metadata including parents, capacity, accepted nodes and scheduled copies | Copy `slot` and `source_generation` |

Python compares the schedule field by field across the file, including
the tail after a failure. The `consume_record` contract checks the cursor,
step and width of each planned event. Width counts scheduled writes,
snapshot words, draft nodes, accepted nodes or a single copy. A zero-width
release still consumes one event. The terminal cursor must equal the
number of planned events.

Use `--require-coverage` in CI to reject a missing plan. A proof generated
with a plan will not match a reconstruction without it. A null
`coverage_sha256` means no external schedule was checked. `full_check`
tracks the formal tools separately. Add `--antt "$ANTT_BIN" --rattle
"$RATTLE_BIN" --require-formal` to enforce both tools as well.

The plan and trace must be different files. A plan copied or derived
from an incomplete trace cannot establish that trace's completeness.
A matching plan does not authenticate the hardware or detect unobserved
stores between snapshots.

## Build and check the tools

The proof toolchain is a research preview. Use a trusted x86-64 Linux
machine and the [pinned checkout and build instructions](../rattle/README.md#check-the-mathematical-statement-first).
For an empty environment follow the [cold build](cold-build.md).
Bootstrap the Rattle compiler as described in [the implementation guide](../rattle/README.md#check-the-rattle-implementation).
To verify the library, negative controls, old certificates, all five
models and the bundled A10 histories together, run

```sh
export ANTT_BIN="$(realpath ../anthropics-rattle/antt/target/release/antt)"
bash ci/check_formal.sh ../anthropics-rattle
```

The script prints the hashes of the library source, proof file and tools.
It discards its temporary driver by default. To retain the checked
driver, use a fresh absolute output path in the same invocation.

```sh
export RATTLE_BIN="$PWD/kv-replay"
TRITON_GUARD_REPLAY_OUT="$RATTLE_BIN" bash ci/check_formal.sh ../anthropics-rattle
```

Require both tools when enforcing a formal check in CI. Pin the model
explicitly so a submitted manifest cannot select the policy.

```sh
triton-guard check-proof proof --against copy.jsonl --model ownership \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal --json
```

## What is proved

1. The [Rattle contracts](../rattle/src/lib.rt) specify local decisions
   on fixed-width values for every input satisfying the function's
   preconditions. The [mutation checks](../rattle/check.sh) require an
   unsatisfied return goal in each deliberately incorrect function.
2. The [general AnTT theorems](../rattle/theory/src/Lib.antt) include
   induction over a sequence. Equal adjacent page IDs preserve the
   endpoint slot at a fixed capacity and offset. Unit generation advances
   imply an exact total increase. A speculative generation can skip
   values. After n strictly increasing changes its distance from the
   first tag is at least n. With a fixed parent map and the supplied
   links, traversing n accepted edges backwards reaches the root. Further
   results cover outstanding ticket counts, terminal states and ordered,
   nonoverlapping packed slices.
3. Python extracts ordered calls. Separate [consumers](../src/triton_guard/_binding.py)
   reconstruct the expected arguments directly from raw events and earlier
   return values. The stream must end at the correct step with the same
   diagnosis and step. A [second reader](../src/triton_guard/_coverage_binding.py)
   also consumes the plan, row ranges, event order and recording tail. Every prefix write also gets a physical-slot
   comparison using the logical position and page table. The [arithmetic check](../src/triton_guard/_claim_binding.py) requires
   key facts in order, before deduplication, and emits additional obligations
   directly from the consumed inputs. AnTT checks the generated arithmetic. The Rattle driver must reproduce every predicted
   result in order, plus controls for each command. Both pass and fault
   cases can have valid proofs.

The proof does not cover the Python extractor, completeness of device
observations, compiler and runtime, actual GPU stores or generated tokens.
`--require-formal` checks the supplied executables' results. It cannot
attest how they were built. Use trusted binaries independent of submitted
evidence. The [verification record](results/verification-2.md) distinguishes
library verification, executable comparisons and experiments.

## Inspect and share the evidence

The directory contains `manifest.json` and numbered AnTT projects. The
manifest records the model, diagnosis, numeric arguments and a
[canonical event digest](proofs.md#review-someone-elses-evidence). Keep
the recording separately. Scrub private metadata **before** exporting.
Arguments may include observed buffer words. A digest cannot authenticate
a recording's origin.

The verifier reconstructs each required file in a new temporary directory
from the original trace. It compares the submitted bytes and invokes
trusted tools only on the reconstruction. Manifest schema 3 retains each
call occurrence. The ordered `claim_order` indices refer to the shared
AnTT facts in order of first appearance. Re-export all older history
certificates from the original recording. Limits are 16 MiB per file,
65,536 raw and 8,192 distinct calls or claims, and 128 claims per AnTT
project. Split larger recordings only at complete boundaries that retain
every prerequisite. Never omit an intervening event to fit a limit.

The older [failure certificate](proofs.md) uses a reduced reproducer and
`verify-proof`. Use that format when the goal is to share a small failing
test. Both interfaces remain available in 3.0.
