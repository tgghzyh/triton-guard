# Compare inference performance in CI

You change a decode kernel and see higher throughput. Did the time to first
token also go up? Compare both measurements on the same workload and fail the
build if **either** worsens by more than the allowed percentage.

## Try the synthetic reports

The [baseline](../examples/perf-before.json) and
[candidate](../examples/perf-after.json) contain invented data for testing.
Run these commands from the repository root with Triton Guard installed.

```sh
triton-guard perf examples/perf-before.json examples/perf-after.json
triton-guard perf examples/perf-before.json examples/perf-after.json --max-regression-pct 15 --json
```

The first command exits 1. Throughput improved by 5%, but the p95 time to
first token (TTFT) regressed by 10%, beyond the default 5% threshold. The
second command exits 0 with a 15% threshold. Exit 2 signals malformed or
incomparable reports. The `--json` output gives the decision and the
measurements for every metric, including those that passed.

## Collect paired runs

1. Keep the hardware, model, dtypes, parallelism, prompt set, batch size,
   output lengths, warmup and measurement method fixed. Record those details
   in the hardware and workload labels. Check output correctness separately.
2. Make repeated pairs of baseline and candidate runs on the same machine.
   Alternate which version goes first to reduce bias from drift. Collect at
   least three pairs. Use longer runs and more repetitions for tail latency.
3. For each metric, keep one value per run and preserve the pairing order.
   For example, record each run's p95 TTFT in milliseconds and total output
   tokens per second. Each array index must refer to the same trial on both
   sides. Sorting each array independently breaks the pairing.
4. Set an acceptable regression budget before the test. Compare repeated
   unchanged runs to estimate noise. Rerun unexpected failures on an idle
   device and inspect the samples before attributing them to a code change.

Each input file contains one JSON object. Include exactly these fields.

| Field | Required value |
| --- | --- |
| `hardware` | Nonempty string describing the devices and environment |
| `workload` | Nonempty string describing the workload and benchmark settings |
| `metrics` | Nonempty object keyed by metric name |
| `metrics.<name>.unit` | Nonempty string such as `ms` or `tokens/s` |
| `metrics.<name>.better` | `lower` for latency, `higher` for throughput |
| `metrics.<name>.samples` | Array of at least three finite, strictly positive numbers |

Labels, metric names, units, directions and per-metric sample counts must
match. The checker can compare the descriptions you provide. It cannot
inspect the actual devices or verify that your runs used the same settings.

## Read the decision

For each pair let `b` be the baseline and `c` the candidate. For a lower-is-better
metric, the regression percentage is `100 × (c − b) / b`. For higher-is-better
metrics, reverse the sign. Positive values mean worse performance.

The checker takes the **median of the paired percentages**. A few unusually
slow runs therefore have limited influence. Separately, it reports the
median baseline and candidate values for context. Their ratio can differ
from the paired estimate. It uses decimal representations of the input
numbers for the threshold decision, then rounds only for display. A result
exactly at the limit passes. The threshold must be finite and nonnegative.
This deterministic check provides no statistical confidence interval.

The Python API accepts dictionaries and needs only the standard library.

```python
import json
from pathlib import Path
from triton_guard import compare_performance

before = json.loads(Path("examples/perf-before.json").read_text())
after = json.loads(Path("examples/perf-after.json").read_text())
check = compare_performance(before, after, max_regression_pct=5)
print(check)
assert not check.ok  # The synthetic latency regression is intentional.
# In CI, call check.require_ok() to raise on any regression.
```

## Compare CPU layout checks

The same command accepts the [local microbenchmark](../benchmarks/README.md)
reports. Capture the first report on the baseline checkout and the second
after applying your change, keeping the host and Python environment fixed.

```sh
python benchmarks/check.py --json > /tmp/layout-before.json
# Apply the change, then benchmark again on this host.
python benchmarks/check.py --json > /tmp/layout-after.json
triton-guard perf /tmp/layout-before.json /tmp/layout-after.json
```

Here the report has only summaries. The comparator pairs cases by ID and
variant and checks each recorded median and p95 in microseconds directly
for both `check_layout` and `walk_rows`. The `samples` count is the number of
timed batches used for each summary. Calls per batch are calibrated at
runtime and may differ. Python, platform, warmup, batch count, case set and
recorded correctness results must agree. The reports omit the CPU model,
so the comparator marks hardware as unrecorded. This mode measures the
cost of Python layout checks and cannot establish model serving speed.
