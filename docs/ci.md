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
          baseline: reports/baseline.json
          candidate: reports/candidate.json
          max-regression-pct: "5"
```

Keep just the inputs you need. Performance comparison takes both reports.
Each trace must have at least one record. A mismatch fails the step after
the checks finish. A missing file or invalid input stops the run with
exit code 2. Logs show up to ten mismatches per trace. The workflow summary
includes counts only. Use anonymous case names and avoid sensitive data.

See [layout records](../examples/views.jsonl), [paged KV](paged.md),
[speculative copies](speculative.md) and [performance](performance.md).
The CLI accepts the same files locally. Keep reference reports under
review and compare only runs with compatible environments and workloads.
This action evaluates data supplied by the workflow. It does not generate
traces or benchmark a model.
