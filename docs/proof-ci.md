# Check inference evidence with AnTT

The [proof workflow](../.github/workflows/proof.yml) runs on a push to
`main` or a manual dispatch on `main`. It builds AnTT on a GitHub-hosted
Ubuntu runner from the [pinned Rattle checkout](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56)
using the upstream Cargo lockfile. The job uses read-only repository
permissions. It does not run on pull requests. A passing [regular test
workflow](../.github/workflows/test.yml) alone says nothing about whether
AnTT checked the arithmetic.

## What is checked

The [test script](../ci/check_proofs.py) runs the [standalone
theorems](../rattle/theory/src/Lib.antt) with seventeen negative controls. The workflow also runs
[the model checks](../ci/check_models.py) on thirteen fixtures, six CUDA
recordings with independent plans and twenty archived vLLM captures.
These jobs check AnTT. A local run of [the formal suite](trace-proofs.md#build-and-check-the-tools)
also builds and exercises the Rattle implementation.
It then generates projects in a temporary directory from the trusted
examples below. Each project must pass before one deliberately false
claim is substituted into the generated source.

| Input | Expected evidence | Deliberate error |
| --- | --- | --- |
| [Layout pairs](../src/triton_guard/cases.json) | The old Mamba example expects element 128 at row 1 | Substitute the packed offset 64. |
| [Paused request](../examples/prefix-overwrite.jsonl) | An append at offset 0 intersects the two cached slots | Claim that offset 2 still lies inside that prefix. |
| [Page change](../examples/page-changed.jsonl) | On page 2 with capacity 4, the original slot was 8 | Assign the new page's slot 20 to the old address. |
| [Delayed write](../examples/lifetime.jsonl) | A write from generation 1 arrives during generation 2 | Claim that generation 2 precedes itself. |
| [Speculative copy](../examples/rollback.jsonl) | The copy uses generation 7 instead of 8 | Claim that generation 8 precedes itself. |

For the four traces, the script first reduces the failure, checks the
diagnostic kind, exports the certificate and runs `verify-proof` with the
selected tools. A passing proof establishes a property of the reported
failure. For example, it confirms the overlap arithmetic even though the
recorded trace violates [prefix continuity](continuity.md).

The negative test invokes AnTT directly on the modified temporary file.
It requires exit code 1 and a failed proof for the named goal. This
prevents a changed file check, syntax error or missing compiler from
counting as a successful rejection. The original examples stay unchanged.

The workflow then runs [the model checks](../ci/check_models.py) on
ten clean and faulty fixtures and twenty recorded A10 traces. The
[full local procedure](trace-proofs.md#build-and-check-the-tools) also
checks the Rattle library, mutant rejection and compiled replay.

## Run the same checks locally

Use a trusted source checkout on an isolated x86-64 Linux machine with
Python 3.10+, Bash and a C compiler. Follow the [AnTT build
instructions](../rattle/README.md#check-the-mathematical-statement-first).
From the Triton Guard repository root, run

```sh
export ANTT_BIN="$(realpath ../anthropics-rattle/antt/target/release/antt)"
python3 -u ci/check_proofs.py
```

The script uses the Python sources in this checkout. It requires an
absolute path to the checker. The hosted workflow follows this path and
reports Rattle as `not_run`. It needs no GPU or Rattle bootstrap.

To compare the same witnesses with the compiled Rattle functions, first
[bootstrap the pinned compiler](../rattle/README.md#check-the-rattle-implementation)
in a writable upstream checkout. Choose a fresh output path and run

```sh
bash rattle/check.sh ../anthropics-rattle
TRITON_GUARD_REPLAY_OUT="$PWD/kv-replay" bash rattle/replay.sh ../anthropics-rattle
RATTLE_BIN="$PWD/kv-replay" python3 -u ci/check_proofs.py
```

With `RATTLE_BIN` supplied, each trace must report `passed` for both
tools. The binary compares concrete decisions made by the
[Rattle functions](../rattle/src/lib.rt). The separate `check.sh` run
checks their contracts and compiler rejection controls.

## Limits

Review changes to evidence templates, fixtures and the toolchain pin
before merging. Run the research tools only on trusted code. Anthropic
describes the [toolchain as a research preview](https://github.com/anthropics/rattle#rattle).
These checks assume that the recorded metadata represents the worker's
observations. They do not establish that every device event was captured,
that a GPU actually wrote the specified bytes or that the instrumentation
preserved the original schedule.
