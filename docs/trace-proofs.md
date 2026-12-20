# Verify a trace in CI

Start with one question about a particular pool of cache storage. The
model determines what your recorder must observe and which guarantees
you can ask for. Use Python 3.10+ and install this checkout with
`python -m pip install .`.

| Model | Record | Assumptions | Example failure |
| --- | --- | --- | --- |
| [prefix](prefix-model.md) | Consecutive worker batches with page tables and planned slots | Requests resume in one pool with stable pages and aliases | `prefix_overwrite` |
| [ownership](ownership-model.md) | Allocation, share, detach, release and write events | Record the original ticket and complete synchronized copy snapshots | `copy_mismatch` |
| [speculation](speculation-model.md) | Candidate trees, acceptance paths and observed copies | Keep one capacity per pool and tag each source at production | `stale_source` |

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

## Build and check the tools

The proof toolchain is a research preview. Use a trusted x86-64 Linux
machine and the [pinned checkout and build instructions](../rattle/README.md#check-the-mathematical-statement-first).
Bootstrap the Rattle compiler as described in [the implementation guide](../rattle/README.md#check-the-rattle-implementation).
To verify the library, negative controls, old certificates, all three
models and the bundled A10 histories together, run

```sh
export ANTT_BIN="$(realpath ../anthropics-rattle/antt/target/release/antt)"
bash ci/check_formal.sh ../anthropics-rattle
```

The script prints the hashes of the library source, proof file and tools.
It discards its temporary driver at the end. To retain a driver for
your own recordings, use a new output file and check the contracts
again after any source or toolchain change.

```sh
export RATTLE_BIN="$PWD/kv-replay"
TRITON_GUARD_REPLAY_OUT="$RATTLE_BIN" bash rattle/replay.sh ../anthropics-rattle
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
   imply an exact total increase. Strictly increasing node codes bound
   the number of accepted edges. Supplying all the links remains the
   extractor's responsibility.
3. Python validates and interprets a recording, extracts those decisions
   and emits concrete arithmetic claims. AnTT checks them. The compiled
   Rattle driver replays each distinct decision plus positive and
   negative controls. Both pass and fault cases can have valid proofs.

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
trusted tools only on the reconstruction. Repeated calls and claims are
deduplicated per recording. The current limits are 16 MiB per recording,
65,536 raw and 8,192 distinct calls or claims, and 128 claims per AnTT
project. Split larger recordings only at complete boundaries that retain
every prerequisite. Never omit an intervening event to fit a limit.

The older [failure certificate](proofs.md) uses a reduced reproducer and
`verify-proof`. Use that format when the goal is to share a small failing
test. Both interfaces are available in 2.0.
