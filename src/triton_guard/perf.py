"""Compare paired inference runs or the CPU layout benchmark summaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import isfinite
from statistics import median
from typing import Any


@dataclass(frozen=True, slots=True)
class MetricComparison:
    """A positive regression percentage is worse in either direction."""

    name: str
    unit: str
    better: str
    baseline: float
    candidate: float
    regression_pct: float
    regressed: bool
    samples: int


@dataclass(frozen=True, slots=True)
class PerformanceCheck:
    """A threshold decision and all measurements, including passing controls."""

    mode: str
    hardware: str | None
    workload: str
    max_regression_pct: float
    metrics: tuple[MetricComparison, ...]

    @property
    def ok(self) -> bool:
        return not any(metric.regressed for metric in self.metrics)

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "hardware": self.hardware,
            "workload": self.workload,
            "max_regression_pct": self.max_regression_pct,
            "metrics": [asdict(metric) for metric in self.metrics],
        }

    def __str__(self) -> str:
        status = "OK" if self.ok else "REGRESSION"
        lines = [
            f"{status}  {self.workload}  {self.hardware or 'hardware unrecorded'}",
            f"{self.mode}  maximum regression {self.max_regression_pct:g}%",
        ]
        for m in self.metrics:
            lines.append(
                f"{'FAIL' if m.regressed else 'PASS'}  {m.name}  "
                f"{m.baseline:.6g} -> {m.candidate:.6g} {m.unit}  "
                f"regression {m.regression_pct:+.4g}%  n={m.samples}"
            )
        return "\n".join(lines)

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(str(self))


def _label(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"{path} must be a nonempty printable string")
    return value


def _object(value: Any, path: str, *fields: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{path} must be a nonempty object")
    for key in value:
        _label(key, f"{path} key")
    if fields and set(value) != set(fields):
        raise ValueError(f"{path} requires exactly {', '.join(fields)}")
    return value


def _same(a: Any, b: Any, path: str) -> None:
    if a != b:
        raise ValueError(f"{path} differs between reports")


def _number(value: Any, path: str, *, threshold: bool = False) -> Fraction:
    if type(value) not in (float, int):
        raise ValueError(f"{path} must be a number")
    try:
        finite = isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0 or (value == 0 and not threshold):
        sign = "nonnegative" if threshold else "positive"
        raise ValueError(f"{path} must be finite and {sign}")
    # Preserve exact decimal thresholds such as 0.30 -> 0.315 at 5%.
    return Fraction(str(value))


def _compare(
    name: str,
    unit: str,
    better: str,
    before: Sequence[Fraction],
    after: Sequence[Fraction],
    samples: int,
    limit: Fraction,
) -> MetricComparison:
    sign = 1 if better == "lower" else -1
    regression = median(
        sign * 100 * (new - old) / old for old, new in zip(before, after, strict=True)
    )
    try:
        return MetricComparison(
            name,
            unit,
            better,
            float(median(before)),
            float(median(after)),
            float(regression),
            regression > limit,
            samples,
        )
    except OverflowError:
        raise ValueError(f"{name} result is outside the finite float range") from None


def _paired_metric(
    name: str, baseline: Any, candidate: Any, limit: Fraction
) -> MetricComparison:
    groups = []
    for side, data in (("baseline", baseline), ("candidate", candidate)):
        path = f"{side}.metrics.{name}"
        metric = _object(data, path, "unit", "better", "samples")
        _label(metric["unit"], f"{path}.unit")
        if metric["better"] not in ("lower", "higher"):
            raise ValueError(f"{path}.better must be lower or higher")
        values = metric["samples"]
        if not isinstance(values, list) or len(values) < 3:
            raise ValueError(f"{path}.samples must be an array of at least 3 values")
        groups.append(
            [_number(x, f"{path}.samples[{i}]") for i, x in enumerate(values)]
        )
    for key in ("unit", "better"):
        _same(baseline[key], candidate[key], f"{name}.{key}")
    before, after = groups
    _same(len(before), len(after), f"{name} sample count")
    return _compare(
        name, baseline["unit"], baseline["better"], before, after, len(before), limit
    )


def _count(value: Any, path: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{path} must be an integer >= {minimum}")
    return value


_METHODS = ("check_layout", "walk_rows")
_SUMMARY = ("median_us", "p95_us")


def _validate_diagnostic(row: Mapping[str, Any], path: str) -> None:
    count = _count(row["rows"], f"{path}.rows")
    kind, bounds = row["kind"], row["bounds_only"]
    if kind not in ("ok", "layout", "overflow", "bounds"):
        raise ValueError(f"{path} invalid kind")
    if bounds not in ("inside", "outside"):
        raise ValueError(f"{path} invalid bounds_only")
    if kind == "ok":
        if row["row"] is not None or bounds != "inside":
            raise ValueError(f"{path} inconsistent passing result")
        return

    first = _count(row["row"], f"{path}.row")
    if first >= count:
        raise ValueError(f"{path} invalid first bad row")
    # A pitch mismatch appears at row 1. A later first error therefore
    # requires identical pitches, which keep the exact offsets in storage.
    if kind in ("layout", "bounds") and first != 1:
        raise ValueError(f"{path} {kind} must first occur at row 1")
    if kind == "bounds" and bounds != "outside":
        raise ValueError(f"{path} bounds failure requires bounds_only outside")
    if kind == "overflow" and first > 1 and bounds != "inside":
        raise ValueError(f"{path} late overflow requires bounds_only inside")


def _cpu_rows(
    report: Mapping[str, Any], side: str
) -> dict[tuple[str, str], Mapping[str, Any]]:
    _object(report, side, "python", "platform", "warmup_batches", "samples", "results")
    for key in ("python", "platform"):
        _label(report[key], f"{side}.{key}")
    _count(report["warmup_batches"], f"{side}.warmup_batches", 0)
    _count(report["samples"], f"{side}.samples", 3)
    rows = report["results"]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{side}.results must be a nonempty array")
    indexed = {}
    for i, data in enumerate(rows):
        path = f"{side}.results[{i}]"
        row = _object(
            data,
            path,
            "case",
            "variant",
            "rows",
            "kind",
            "row",
            "bounds_only",
            *_METHODS,
        )
        key_pair = (
            _label(row["case"], f"{path}.case"),
            _label(row["variant"], f"{path}.variant"),
        )
        if key_pair in indexed:
            raise ValueError(f"{path} duplicate case and variant")
        _validate_diagnostic(row, path)
        for method in _METHODS:
            info = _object(
                row[method], f"{path}.{method}", "calls_per_sample", *_SUMMARY
            )
            _count(info["calls_per_sample"], f"{path}.{method}.calls_per_sample")
        indexed[key_pair] = row
    return indexed


def _cpu_check(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], limit: Fraction
) -> PerformanceCheck:
    old = _cpu_rows(baseline, "baseline")
    new = _cpu_rows(candidate, "candidate")
    for key in ("python", "platform", "warmup_batches", "samples"):
        _same(baseline[key], candidate[key], key)
    _same(old.keys(), new.keys(), "case and variant set")
    metrics = []
    for pair in sorted(old):
        label = "/".join(pair)
        for key in ("rows", "kind", "row", "bounds_only"):
            _same(old[pair][key], new[pair][key], f"{label}.{key}")
        for method in _METHODS:
            for stat in _SUMMARY:
                name = f"{label}/{method}/{stat}"
                a = _number(old[pair][method][stat], f"baseline.{name}")
                b = _number(new[pair][method][stat], f"candidate.{name}")
                metrics.append(
                    _compare(name, "us", "lower", [a], [b], baseline["samples"], limit)
                )
            for row in (old[pair][method], new[pair][method]):
                if row["p95_us"] < row["median_us"]:
                    raise ValueError(f"{label}/{method} p95_us is below the median")
    workload = f"CPU layouts, Python {baseline['python']}, {baseline['platform']}"
    return PerformanceCheck("summary", None, workload, float(limit), tuple(metrics))


def compare_performance(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    max_regression_pct: float = 5.0,
) -> PerformanceCheck:
    """Gate matched workloads on the median percentage regression of paired runs.

    Inference reports supply hardware, workload and named metrics. Each metric
    has a unit, a better direction (lower or higher) and at least three positive
    samples in matching order. CPU reports from benchmarks/check.py contain
    only summaries, so compare each reported median and p95 directly.
    A regression equal to the threshold passes. Invalid inputs raise ValueError.
    """
    limit = _number(max_regression_pct, "max_regression_pct", threshold=True)
    _object(baseline, "baseline")
    _object(candidate, "candidate")
    if "results" in baseline or "results" in candidate:
        return _cpu_check(baseline, candidate, limit)
    for side, report in (("baseline", baseline), ("candidate", candidate)):
        _object(report, side, "hardware", "workload", "metrics")
        for key in ("hardware", "workload"):
            _label(report[key], f"{side}.{key}")
        _object(report["metrics"], f"{side}.metrics")
    for key in ("hardware", "workload"):
        _same(baseline[key], candidate[key], key)
    a, b = baseline["metrics"], candidate["metrics"]
    _same(a.keys(), b.keys(), "metric set")
    metrics = tuple(_paired_metric(name, a[name], b[name], limit) for name in sorted(a))
    return PerformanceCheck(
        "paired", baseline["hardware"], baseline["workload"], float(limit), metrics
    )
