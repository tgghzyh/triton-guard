# CPU cost of checking a row layout

Run from the repository root with Python 3.10 or later. The script imports
the local checkout and uses only the standard library.

```sh
python benchmarks/check.py
python benchmarks/check.py --json
```

The script checks both versions of each [reduced case](../docs/cases.md)
and three controls. It exits with an error if a label differs from the fixture,
the two methods disagree on the first bad row, or the storage check disagrees
with `all_in_bounds`.

## What the three checks tell you

- **`check_layout`** validates the arguments and computes the first failure
  and whole-view diagnostics without iterating through the rows.
- **`walk_rows`** is a simple Python reference. It assumes valid inputs,
  visits rows in order and returns the first failure kind and row. Comparing
  row starts suffices because both formulas add the same column offset.
- **`bounds_only`** checks whether the highest mathematical element offset
  fits the storage. It ignores machine width and the intended destination.
  This diagnostic runs outside the timer.

All seven original formulas pass that last check. Four put data in the wrong
place inside storage. Three have products that fit storage in exact arithmetic
but exceed signed 32-bit range. The two width controls put the second row at
exactly `2^31 - 1` and `2^31`. The separate bounds control targets element 2
in a two-element allocation. No tensor storage is allocated.

## One example run

Windows 11, Intel Core i7-1260P, Python 3.14.3. Times are microseconds per
call, shown as median / p95 of batch averages. The table includes both a
short scan and a long scan.

| Case | Rows | Diagnosis | `check_layout` | `walk_rows` |
| --- | ---: | --- | ---: | ---: |
| SGLang #51164 before | 2 | layout | 3.60 / 4.41 | 0.78 / 0.87 |
| SGLang #51164 after | 2 | ok | 3.48 / 3.94 | 0.75 / 0.81 |
| vLLM #47671 before | 7,769 | overflow | 3.97 / 4.80 | 1,242.40 / 1,283.10 |
| vLLM #47671 after | 7,769 | ok | 3.83 / 4.32 | 1,218.10 / 1,325.00 |

The short scan costs less here. On the larger example the reference visits
all 7,769 rows. A mismatch in the second row would let it stop much sooner.
These timings measure two Python functions on supplied metadata. They cannot
establish a speedup for GPU kernels, model inference or a serving workload.

## Timing method

For each input and method, `timeit` doubles the batch size until a trial
takes at least 0.5 ms or reaches 8,192 calls. Five warm-up batches precede
101 measured batches. Each sample is elapsed wall time divided by the number
of calls. The p95 is the 96th smallest sample. JSON includes the batch sizes
and timings for all 17 inputs. Interpreter, CPU scheduling and machine load
can affect the results.
