# Formal verification and release preparation

The [formal workflow](../.github/workflows/formal.yml) has two jobs.
Both use read-only repository permissions, an isolated cache and
[the same entry point](../ci/formal_ci.sh). Neither job publishes
artifacts or requires a GPU.

| Job | Trigger | Coverage |
| --- | --- | --- |
| Release | Publication of `v3.2.0`, manual `release`, or pushes to `main` after opt-in | Install the fixed pair, check positive and negative controls, replay all driver fixtures, check AnTT theory and generated proofs, run all bundled captures and the unit suite. |
| Source | Explicitly enabled manual `source` from the upstream `main` branch | Install the staged pair offline, check the trusted compiler, prove the current library, reject each mutated implementation, rebuild the replay executable, check the AnTT theory and generated proofs, run all bundled captures and the unit suite with that build. |

Both exercise `verify-trace`, `check-proof --require-formal` and
`check --installed-rattle` without explicit tool paths. The release job
runs on GitHub-hosted Ubuntu with a 120-minute limit. It tests the
pinned executable's behavior. Only the source job discharges the Rattle
proofs for the checkout. The [formal check](../ci/check_formal.sh) stops
on the first failed build, unexpected acceptance, rejection for the wrong
reason or failed replay.

## Verify the decision layer

Run `python ci/check_refinement.py` without a GPU to check all 96
functions and the driver. With a matching compiled driver, run
`python ci/check_decisions.py "$RATTLE_BIN"` for boundary inputs and
`python ci/check_inference.py "$RATTLE_BIN"` for independent oracles.
Both formal modes also replay the five [inference examples](assurance.md)
and the [speculative decoding example](spec-decode.md).

## Check the scheduler implementation

The [scheduler comparison](../ci/check_scheduler.py) calls the driver
on finite domains, including all lifecycle edges and selected integer
boundaries. It also exercises a 32-request history, checks answer order
and detects missing or extra responses. Run it independently with
`python3 -Bu ci/check_scheduler.py /absolute/path/to/replay`.
The [finite control graph](schedule.md#explore-the-bounded-control-graph)
checks transition acceptance and a path to retirement. The [inventory](contract-inventory.md)
checks the source, rejection controls, driver and fixed inputs for omissions.
The [source checks](../ci/check_formal.sh) separately run Rattle over
the full contract domains.

## Test the development build

Use `source` with matching `TG_ASSETS` for development. The release job
targets the 3.2.0 tool pair and must run on its matching
revision. A development build rejects implicit downloads. Check the
package version, binary hashes and versioned third-party notice together
when assembling the [offline kit](tools.md#offline-setup).

## Prepare the release files locally

Start with the [cold build](cold-build.md), including the full formal
check. Keep the checker and replay files from that successful run.
Review their SHA256 values and pin them, the platform and version in
[`tools.py`](../src/triton_guard/tools.py) before packaging the Python
distribution. A rebuilt executable may have a different digest even
when it passes the same checks. Keep the original reviewed binaries
throughout release preparation.

Run the following with Python 3.11 or newer and Git. `CRATES` must contain
the original `name-version.crate` files for the upstream AnTT lockfile.
`RUST_STD` must name the original
`rust-std-nightly-x86_64-unknown-linux-gnu.tar.xz` for 2026-08-15.
The upstream Git object database must contain commit
`3237c1496bb7566637d2bacf51c67d8c984d4e56`.
Choose a fresh output path.

```sh
python3 ci/package_tools.py --upstream "$TG_UPSTREAM" \
  --crates "$CRATES" --rust-std "$RUST_STD" \
  --antt "$ANTT_BIN" --replay "$RATTLE_BIN" --out release-tools
(cd release-tools && sha256sum -c SHA256SUMS)
```

The [packager](../ci/package_tools.py) reads the fixed Git blobs and
checks the archive hashes against the pinned Cargo lock and Rust std
digest. It writes two uncompressed x86-64 ELF assets, `SHA256SUMS`
and `triton-guard-THIRD-PARTY-NOTICES.txt`. The latter preserves the
project license, upstream licenses, notices and copyright files,
including those in the Rattle library, AnTT and the locked dependencies.
Its inventory is deliberately broad and includes build and test inputs.
Review the notice file against the actual linked components and their
terms before distribution. Record toolchain changes or additional
runtime dependencies. Keep all four files with the same release.
The installer checks the hashes embedded in the Python package.

## Run source verification

Provision a dedicated disposable Linux x86-64 AVX2 worker from a reviewed
image. Prepare the trusted Rattle bootstrap and Bazel dependencies in
advance, outside the job time limit. Give the job a private writable
copy of the bootstrap checkout. Keep the reviewed stage 4 and 5 outputs
and the final compiler. Install Python 3.11+, Bash, Git, GNU coreutils
and the tools listed in the [build guide](cold-build.md).

```sh
export TG_UPSTREAM=/opt/formal/rattle
export TG_ASSETS=/opt/formal/release-tools
export TG_COMPILER_SHA256="$REVIEWED_COMPILER_SHA256"
bash ci/formal_ci.sh source
```

The compiler digest must come from the reviewed bootstrap record.
The script checks the upstream commit, tracked files, stage equality
and compiler hash. The fresh replay gets its own path. Its source proof
and replay results are independent of the prebuilt package's self-test.
This job has a 340-minute budget. Run a fresh bootstrap separately when
updating the compiler, toolchain or runner image.

To enable a GitHub run, restrict the `formal-bootstrap` environment
to reviewed `main` deployments and require approval. Use an isolated
single-job runner carrying the `tg-formal-ephemeral` label. Restrict
runner access to this trusted workflow and prevent other jobs from
using the machine. Leave the job disabled if the runner cannot be
isolated. Provide no repository write credentials, production data
or access to other experiments.

| GitHub variable | Value |
| --- | --- |
| Repository `FORMAL_RUNNER_ENABLED` | `true` after preparing the isolation and approvals |
| Repository `FORMAL_RUNNER_LABEL` | `tg-formal-ephemeral` |
| Environment `FORMAL_UPSTREAM` | Absolute path to the pinned bootstrap checkout |
| Environment `FORMAL_ASSETS` | Absolute directory of both reviewed release assets |
| Environment `FORMAL_COMPILER_SHA256` | Reviewed lowercase compiler digest |

Dispatch `source` on `main`. The workflow has no pull-request trigger,
and fork repositories cannot select the source job. The job condition
is an additional guard. Runner access controls must apply independently
of workflow edits.

## Check a published release

Run `bash ci/formal_ci.sh release` on a compatible connected Linux host.
Once the release files are available, setting repository variable
`FORMAL_RELEASE` to `v3.2.0` also enables release checks on pushes
to `main`. Leave this unset before publishing or when working on an
incompatible driver protocol. Update the workflow tag and the Python
pins together for the next release.
