# Check traces in GitHub Actions

Use the [composite action](../action.yml) after your tests have written their
traces. It uses Python 3.10 or later and Bash. It reads local files and
writes the counts for each check to the job summary. It needs no GPU,
network service or package installation.

## Try it in this checkout

The [test workflow](../.github/workflows/test.yml) selects passing records
from the sample files and compares a baseline with itself. To use the action
in another repository, replace `REVIEWED_COMMIT` below with a full commit
ID that contains `action.yml`. Replace the paths with your own artifacts.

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
| [`lifetime`](lifetime.md) | One ordered KV page history | First ownership or generation conflict |
| [`rollback`](rollback.md) | One ordered history of speculative rounds | First invalid resolution or state copy |
| `baseline` and `candidate` | One comparison per metric | All metric results |

For example, use `paged` to check a standalone block table and its
slot mapping. Use `lifetime` to catch a write issued for a previous
allocation of that same page. Preserve event order within each trace.
Reproduce the action locally with `triton-guard lifetime reports/kv-pages.jsonl`
or the corresponding `replay` or `rollback` subcommand.

A mismatch fails the step with exit code 1 after all checks finish.
An incomplete trace is counted separately and returns 2, even if another
check found a mismatch. A missing file or malformed input stops the run
immediately with exit code 2.

See [layout records](../examples/views.jsonl), [paged KV](paged.md),
[speculative copies](speculative.md) and [performance](performance.md).
The CLI accepts the same files locally. Keep reference reports under
review and compare only runs with compatible environments and workloads.
This action evaluates data supplied by the workflow. It does not generate
traces or benchmark a model.
