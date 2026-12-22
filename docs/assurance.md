# What a passing check establishes

The unit of verification is a decision about a recorded inference operation.
Start with an invariant you expect to survive a code change. Keep a plan or
independent digest before you collect results. Save a failing recording as
well as a passing one.

## Run five short checks

These examples have no framework dependency. Install the
[verification tools](tools.md) on a supported Linux host for strict replay.

```sh
python -m pip install triton-guard==3.1.0
triton-guard tools install
triton-guard tools doctor
for check in memory attention quantization recovery progress
do
    triton-guard "$check" --example --require-formal --json || exit 1
done
```

Omit `--require-formal` for a Python-only preview in a fresh environment.
Look for both `ok` and `full_check` in strict mode. A requested negative
finding can be a successful reproduction. For an acceptance test select
the clean verdict. A digest supplied by the producer together with its
recording can catch accidental changes. To detect omissions, capture a
separate plan or compare with an independently retained snapshot.

## Which guarantee applies?

| Question | Checked property | Assumptions and limits |
| --- | --- | --- |
| [Which writes can a GPU read see?](memory.md) | Half-open overlap and unordered write conflicts, visibility along clock edges, uniqueness of the last visible writer. The replay also compares per-word tags and values. | All relevant accesses, memory spaces and synchronization must be recorded. This model covers ordinary accesses. Atomics, weak-memory scopes and unobserved kernel instructions need separate models. |
| [Does an attention rewrite preserve the math?](attention.md) | Padding, causality and window boundaries, exact rotary-layout and radius identities, normalization and weighted sums under a common positive scaling of weights. The exponential shift identity is proved on a discrete power grid. | The exact identities have algebraic premises. PyTorch trigonometry, general real exponentials, floating-point rounding and fused kernels are checked numerically on the selected cases. |
| [How far can quantization move a dot product?](quantization.md) | The sum of operand-error terms including the cross term bounds every prefix by induction. Replay checks the byte encodings, rounding, saturation and observed partial sums. | FP8 E4M3FN and signed INT4 use a declared grid with exact accumulation. A different scale, accumulator, nonlinearity or entire network requires another analysis. |
| [Did a repaired replica lose a commit?](recovery.md) | Strict majorities intersect, terms advance, certified entries persist under prefix-preserving transitions, and repair must match the entire prefix. Replay checks votes, stale messages, failure and readback. | Fixed membership, honest logs, ordered events and an external election authority. A follower that fails mid-proposal cannot supply another vote in that proposal. This check does not establish consensus during arbitrary network partitions. |
| [Can a FIFO ticket wait forever?](progress.md) | The strictly decreasing natural budget `(ahead + 1) * period - age` bounds the waiting time for any finite queue length. A queued ticket cannot survive that many further ticks. | Arrivals join the tail. Each service removes the head. The queue can idle for at most `period - 1` consecutive busy ticks. A scheduler that bypasses old requests or stops ticking has different obligations. |
| [Does Python return the same answer?](contract-inventory.md) | The decision layer is translated from the 96 Rattle functions, including the declared preconditions. Each of the 91 named commands checks the Python answer against that translation. Strict mode also compares the actual compiled output in order. | Translation validation covers the supported integer and Boolean expressions. The event parser, trace completeness, translator, runtime, compilers and checker binaries remain trusted. |

## How the decision check works

[The Rattle library](../rattle/src/lib.rt) contains total functions with
explicit postconditions. Their proofs require valid arguments. The
[translation check](../ci/check_refinement.py) reads the same library,
accepts a restricted subset of expressions, converts unsigned casts and
division explicitly, and derives argument widths from the signatures.
Its arithmetic relies on the Rattle range proofs and nonnegative inputs.
It checks the driver's argument order, guards and response shape, including
the five-function layout path. It compares the entire syntax tree of the
[packaged module](../src/triton_guard/_decisions.py) with a fresh translation.
The ordinary Python check computes its own decisions and rejects a
disagreement before invoking external tools.

The [AnTT theory](../rattle/theory/src/Lib.antt) includes the inductive
arguments. The per-recording AnTT projects check concrete numerical facts
derived from the input. Replaying a recording does not recompile the
library or prove the extractor complete.

### Reproduce the checks from source

```sh
python -m pip install .
python ci/check_contract_inventory.py
python ci/check_refinement.py
python ci/check_inference.py "$RATTLE_BIN"
python ci/check_decisions.py "$RATTLE_BIN"
bash rattle/theory/check.sh "$ANTT_BIN"
python -m unittest discover -s tests -p 'test_refinement.py' -v
```

Use absolute executable paths. To update the translated module after
editing a contract, run `python ci/check_refinement.py --write`, then
`ruff check --fix src/triton_guard/_decisions.py` and
`ruff format src/triton_guard/_decisions.py`. Run the
[full source checks](formal-ci.md) before trusting a changed implementation.

The [3.1 experiment record](results/extended.md) separates live CUDA
observations, offline replay, finite test grids and proof checks.
