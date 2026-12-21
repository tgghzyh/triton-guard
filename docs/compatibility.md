# Compatibility and migration

## Upgrade from 2.0 to 3.0

Keep original JSONL recordings and independent plans. Regenerate
history proof directories with `prove`. Schema 3 records the additional
state-carrying decisions and arithmetic facts. The original 2.0 replay
executable lacks these commands. Install the [matching tools](tools.md)
or compile the driver from the same revision. Use a fresh proof directory,
then compare the new diagnosis and step with the old result.

```sh
triton-guard verify-trace trace.jsonl --model tickets --out proof-v3
triton-guard check-proof proof-v3 --model tickets --against trace.jsonl --require-formal
```

A 2.0 certificate can still be checked with the pinned 2.0 version.
`check-proof` and `verify-proof` remain Python-only by default when no tool
paths are given. Their CLI option `--require-formal` accepts either two
explicit paths or the installed pair. In Python, use `verify_trace` for
the same discovery behavior. Low-level `check_proof(require_formal=True)`
still takes both explicit tool paths. Reduced 1.x bundles and history
proofs are different formats. The 1.x reduction API remains available.

The new gate expects a clean recording by default. Set `--expect` to
a specific diagnostic only for a negative test. Exit 0 requires both a
matching finding and all requested checks. Exit 1 denotes disagreement,
and exit 2 means the check could not be performed.

## Compatibility in 1.x

Use Python 3.10 or newer. The wheel has no required runtime dependencies.
The command-line entry points are `triton-guard` and `python -m triton_guard`.
The examples that launch kernels or load model weights have separate
requirements. See [experiments](evidence.md) and [model replay](model-replay.md).

## Interfaces to build on

| Interface | Compatibility policy |
| --- | --- |
| CPU checks and result types exported by [triton_guard](../src/triton_guard/__init__.py) | Keep documented call signatures, diagnostic meanings and the meaning of `ok` across 1.x. |
| [Batch records](vllm.md), [page events](lifetime.md), [speculative events](rollback.md) | Accept the original 0.5, 0.6 and 0.7 formats respectively. Fields are strict. Keep a single format per file. |
| [Inspection](inspect.md) and the explicit checker commands | Use `--json` for automation. Read named fields. Additional report fields may appear. Human-readable wording can change. |
| [Reduced bundles](reproduce.md) | Read reports from 0.8 onward with `verify`. Keep original input when migrating a case. |
| [GitHub Action](ci.md) | Pin the reviewed commit. A job can supply just one input or a combination. |

The package version identifies the software. The `version: 1` in each batch
identifies its record format. Bundle `report.json` records the package
version that produced it. Keep aliases local to a recording. A change in
request order does not imply a change of ownership.

Version 1.1 adds [continuity](continuity.md) for complete append-only
recordings and [audit-run](vllm-runs.md) for paired generation directories.
Existing `inspect` and `replay` callers keep their per-batch behavior.
Use 1.1 or later to verify bundles created with `minimize --continuity`.
Run reports from 1.0 lack per-file checksums. Look at `hashes_checked` in
the audit summary to see how many captures had a digest to compare.

Version 1.2 adds [failure certificates](proofs.md) to `certify --bundle`.
Retain the original recording and the exact verifier version. Generated
statements are compared byte for byte and can change as templates evolve.
Regenerate evidence from the bundle when upgrading. The original layout
mode of `certify` remains available.

## Interpret the exit status

| Command | 0 | 1 | 2 |
| --- | --- | --- | --- |
| `inspect`, `replay`, `lifetime`, `rollback` | Checked observations agree | First disagreement found | Missing evidence, invalid input or read error |
| `continuity`, `audit-run` | Observations and any supplied run metadata agree | A trace, coverage, timing or token verdict disagrees | Gap, changed pool geometry, missing files or invalid input |
| `minimize` | Wrote a reproducer | — | No reproducible failure, invalid path or input |
| `verify` | The expected failure recurred | Finding changed or disappeared | Insufficient evidence, malformed or missing files |
| `verify-proof` | Requested checks passed | Evidence differs or a checker failed | Invalid input, missing required option or unusable tool |
| `demo` | Before and after match the case expectations | Unexpected result | Unknown case or invalid arguments |

A valid `incomplete` result is printed to stdout, including with `--json`.
Malformed inputs produce an error on stderr. To gate a proposed **fix**,
inspect a fresh capture and require exit code 0. Verifying the old example
only shows the original failure remains reproducible.

## Version-sensitive integrations

The [vLLM helper](vllm.md) reads worker internals. The [SGLang adapter](rollback.md)
translates specific Mamba operator arguments. Changes to an upstream engine
can require a new adapter. Test against the revisions in those guides before
using a different checkout. Neither adapter installs hooks globally.
Private modules, example scripts, optional toolchains and timing results
are outside the 1.x compatibility policy.

Keep capture out of latency benchmarks. The diagnostic reads device metadata
on the host and can synchronize the device. A clean report describes the
recorded fields only. Run an independent buffer or output comparison whenever
the physical writes or model behavior matter.
