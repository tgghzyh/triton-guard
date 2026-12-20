# Verification record for the 2.0 candidate

## Library and theory

Pinned [Rattle toolchain](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56).
The x86-64 Linux compiler checked the contracts, theorem and typing stages
for [19 functions](../../rattle/src/lib.rt). The library source SHA-256 was
`ff4e7849643f4217f7a5e4a23141af4a1497b97a0b2ad52532af2f06295b2cfa`.
Each of the 16 changes in [check.sh](../../rattle/check.sh) failed at
the named function's return goal. All 41 logic dependency hashes matched
the pinned inputs.

AnTT admitted 16 general declarations with no holes. They include induction
over retained page mappings, generation advances and increasing path codes.
Seven deliberately false claims failed at their named goals. The older
interface also passed 142 layout and 45 concrete failure declarations.
The [1.2 record](proofs.txt) describes the earlier library separately.

## Executable comparisons

The driver matched 62 existing examples and 48 additional decisions.
The local compiler ran the library proof stages directly. The separate
executable was compiled with `--unproved` for runtime comparisons.
This run did not rebuild the full Bazel workspace or prove the driver,
extractor or compiled machine code. The [reproduction procedure](../trace-proofs.md#build-and-check-the-tools)
uses an already bootstrapped, trusted compiler.

## Recording checks

For each of the 30 recordings below, the original events reproduced the
manifest, AnTT checked the arithmetic and the Rattle driver agreed with
the evidence and controls. The expected kind was chosen before checking
each example. Distinct counts are per recording and summed across the group.

| Inputs | Recordings | Decisions | Claims |
| --- | ---: | ---: | ---: |
| Three models, clean and deliberately faulty fixtures | 10 | 62 | 131 |
| A10 boundary workload | 10 | 840 | 1,610 |
| A10 short workload | 10 | 880 | 1,120 |
| Total | 30 | 1,782 | 2,861 |

The [A10 runs](../vllm-runs.md) are existing recordings of planned writes.
The CPU model checked 900 nonempty resumes. This is offline verification.
No new GPU throughput result is implied.

For [copy-on-write](../ownership-model.md#observe-a-real-buffer) a PyTorch
CPU experiment copied both observed words and then only the first one.
The second destination word was 0 instead of 42 in the faulty run.
Both outcomes matched the requested verdict. The CUDA variant remains
untested for this candidate.

For [speculation](../speculation-model.md), captured CPU interpreter
examples distinguish slot 10 at generation 7 from the current generation 8.
This is a controlled stale snapshot injection. See [state proofs](../state-proof.md).

The unit tests include 720 two-page combinations, 64 copy combinations,
54 sharing histories and 8,407 small tree and path combinations. These
finite tests exercise the mapping from events to decisions. Only the
formal statements have the generality given by their quantifiers.
