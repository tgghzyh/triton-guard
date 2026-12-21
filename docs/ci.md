# Check traces in GitHub Actions

Use the [composite action](../action.yml) after your tests have written their
traces. It uses Python 3.10 or later and Bash. It reads local files and
writes the counts for each check to the job summary. It needs no GPU,
network service or package installation.

For [trace proof gates](trace-proofs.md), run `triton-guard check-proof`
as a separate step with the original capture and a pinned model. Use
`--require-formal` when both tools must pass. Use
`--coverage scheduler.jsonl --require-coverage` to also require an
[independent plan](trace-proofs.md#check-an-independent-schedule). The composite action runs
replay checks only. See [AnTT automation](proof-ci.md) and [full source and release workflows](formal-ci.md).

## Try it in this checkout

The [test workflow](../.github/workflows/test.yml) selects passing records
from the sample files, checks two recorded vLLM workloads and compares a
baseline with itself. To use the action in another repository, replace
`REVIEWED_COMMIT` below with a full commit ID that supports the inputs you
use. The `continuity` and `audit-run` inputs require 1.1 or later. Replace
the paths with your own artifacts.

```yaml
name: Inference checks
on: [pull_request]
permissions:
  contents: read
jobs:
  replay:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - uses: tgghzyh/triton-guard@REVIEWED_COMMIT
        with:
          layouts: reports/layouts.jsonl
          paged: reports/paged.jsonl
          speculative: reports/speculative.jsonl
          replay: reports/captured-batches.jsonl
          continuity: reports/append-only.jsonl
          audit-run: reports/engine-run
          lifetime: reports/kv-pages.jsonl
          rollback: reports/speculative-rounds.jsonl
          baseline: reports/baseline.json
          candidate: reports/candidate.json
          max-regression-pct: "5"
```

Keep just the inputs you need. Performance comparison takes both reports.
Every JSON Lines file must contain at least one record. The workflow
summary includes counts only. Use anonymous case names and avoid
sensitive data.

## Choose a check

| Inputs | Unit counted in the job summary | Diagnostics in the log |
| --- | --- | --- |
| `layouts`, `paged`, `speculative` | One independent record per line | Up to ten mismatches per file |
| [`replay`](vllm.md) | One captured batch trace from `TraceWriter` | First failing step, request and KV mapping |
| `continuity` | One consecutive batch trace | Slot errors, prefix length or page changes, gaps in evidence |
| [`audit-run`](../examples/vllm_generate.py) | One paired generation directory | Capture, coverage, timing or driver-reported token discrepancies |
| [`lifetime`](lifetime.md) | One ordered KV page history | First ownership or generation conflict |
| [`rollback`](rollback.md) | One ordered history of speculative rounds | First invalid resolution or state copy |
| `baseline` and `candidate` | One comparison per metric | All metric results |

For example, use `paged` to check a standalone block table and its
slot mapping. Use `lifetime` to catch a write issued for a previous
allocation of that same page. Preserve event order within each trace.
Reproduce the action locally with `triton-guard lifetime reports/kv-pages.jsonl`
or the corresponding `replay` or `rollback` subcommand.

## Check recorded generation on a CPU

Run these commands in the checkout with Triton Guard installed.

```sh
triton-guard continuity docs/results/vllm-short/capture-0.jsonl
triton-guard audit-run docs/results/vllm-boundary
```

Use `continuity` when a request can only append tokens and keeps its pages
in one fixed pool. Its first batch can start with a cached prefix. The
checker follows each alias across pauses and row reordering. Use `replay`
for partial traces or workloads that legitimately remap pages.

For `audit-run`, preserve `results.json` and every numbered
`capture-*.jsonl` in the same directory. Keep the original bytes, including
line endings. Each capture must pass the continuity check. The audit
recomputes counts and paired overhead and checks any recorded digests.
Token equality comes from the driver, since the traces omit token IDs.
Use `baseline` and `candidate` separately to enforce a performance budget.

## Interpret the result

A mismatch fails the step with exit code 1 after all checks finish.
Incomplete evidence, such as a skipped step in a continuity trace or a
missing capture in a run directory, is counted separately and returns 2
even if another check found a mismatch. A missing standalone trace or
malformed input stops the run immediately with exit code 2.

See [layout records](../examples/views.jsonl), [paged KV](paged.md),
[speculative copies](speculative.md) and [performance](performance.md).
The CLI accepts the same files locally. Keep reference reports under
review and compare only runs with compatible environments and workloads.
This action evaluates data supplied by the workflow. It does not generate
traces or benchmark a model.
