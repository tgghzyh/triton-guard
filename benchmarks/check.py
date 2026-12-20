"""Time CPU-only layout checks and compare their diagnoses on reduced cases."""

import argparse
import json
import platform
import sys
from functools import partial
from math import ceil
from pathlib import Path
from statistics import median
from timeit import Timer

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from triton_guard import check_layout  # noqa: E402

WARMUPS = 5
SAMPLES = 101


def walk_rows(*, rows, cols, stride, kernel_stride, bits, storage=None):
    """Stop at the first bad row. Both formulas advance by one within a row."""
    if storage is None:
        storage = (rows - 1) * stride + cols
    for row in range(rows):
        base = row * kernel_stride
        if base.bit_length() >= bits:
            return "overflow", row
        if base >= storage:
            return "bounds", row
        if base != row * stride:
            return "layout", row
    return "ok", None


def measure(call):
    timer = Timer(call)
    loops = 1
    while loops < 8192 and timer.timeit(loops) < 0.0005:
        loops *= 2
    timer.repeat(WARMUPS, loops)
    samples = sorted(t * 1e6 / loops for t in timer.repeat(SAMPLES, loops))
    return {
        "calls_per_sample": loops,
        "median_us": median(samples),
        "p95_us": samples[ceil(0.95 * SAMPLES) - 1],
    }


def inputs():
    cases = json.loads(
        (SRC / "triton_guard" / "cases.json").read_text(encoding="utf-8")
    )
    for case in cases:
        yield case["id"], "before", case["expected"], case["before"]
        yield case["id"], "after", "ok", case["after"]
    # Controls exercise both ends of the signed-width transition and a true miss.
    for pitch, kind in ((2**31 - 1, "ok"), (2**31, "overflow")):
        yield (
            "i32-edge",
            str(pitch),
            kind,
            dict(rows=2, cols=1, stride=pitch, kernel_stride=pitch, bits=32),
        )
    yield (
        "bounds",
        "control",
        "bounds",
        dict(rows=2, cols=1, stride=1, kernel_stride=2, bits=32),
    )


def benchmark(name, variant, expected, view):
    guard = partial(check_layout, **view)
    oracle = partial(walk_rows, **view)
    result = guard()
    rows, cols = view["rows"], view["cols"]
    size = view.get("storage", (rows - 1) * view["stride"] + cols)
    inside = (rows - 1) * view["kernel_stride"] + cols <= size
    if (
        result.kind != expected
        or (result.kind, result.row) != oracle()
        or result.all_in_bounds != inside
    ):
        raise ValueError(
            f"{name} {variant} expected {expected}, got {result}, oracle {oracle()}"
        )
    return {
        "case": name,
        "variant": variant,
        "rows": rows,
        "kind": result.kind,
        "row": result.row,
        "bounds_only": "inside" if inside else "outside",
        "check_layout": measure(guard),
        "walk_rows": measure(oracle),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "warmup_batches": WARMUPS,
        "samples": SAMPLES,
        "results": [benchmark(*item) for item in inputs()],
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print("Microseconds per call, median / p95 of batch averages")
    print(
        f"{'Case':<25} {'Result':<9} {'Bounds':<8} {'check_layout':>17} {'walk_rows':>17}"
    )
    for row in report["results"]:
        label = f"{row['case']} {row['variant']}"
        times = [
            f"{row[key]['median_us']:7.3f} / {row[key]['p95_us']:7.3f}"
            for key in ("check_layout", "walk_rows")
        ]
        print(f"{label:<25} {row['kind']:<9} {row['bounds_only']:<8} {' '.join(times)}")


if __name__ == "__main__":
    main()
