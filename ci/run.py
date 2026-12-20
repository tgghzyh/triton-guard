"""Run the action's own checkout without installing it into the caller's venv."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triton_guard import (
    check_layout,
    check_paged_kv,
    check_speculative,
    compare_performance,
)
from triton_guard.cli import _records, _unique_fields


def report(label, total, errors):
    print(f"{label}  {total} checked  {errors} failed")
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write(f"- **{label}** checked {total}, failed {errors}\n")


def load_report(filename):
    return json.loads(
        Path(filename).read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
    )


def run():
    baseline = os.getenv("TG_BASELINE")
    candidate = os.getenv("TG_CANDIDATE")
    if bool(baseline) != bool(candidate):
        raise ValueError("performance comparison requires both baseline and candidate")
    jobs = 0
    failed = 0
    for label, checker in [
        ("layouts", check_layout),
        ("paged", check_paged_kv),
        ("speculative", check_speculative),
    ]:
        filename = os.getenv("TG_" + label.upper())
        if not filename:
            continue
        jobs += 1
        total = errors = 0
        for record in _records(str(Path(filename).resolve())):
            total += 1
            name = record.pop("name")
            try:
                result = checker(**record)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{label} line {total} {exc}") from exc
            if not result.ok:
                errors += 1
                if errors <= 10:
                    print(f"{label} line {total} {ascii(name)}  {result}")
        report(label, total, errors)
        failed += errors
    if baseline and candidate:
        jobs += 1
        result = compare_performance(
            load_report(baseline),
            load_report(candidate),
            max_regression_pct=float(os.getenv("TG_THRESHOLD", "5")),
        )
        print(result)
        errors = sum(m.regressed for m in result.metrics)
        report("performance", len(result.metrics), errors)
        failed += errors
    if not jobs:
        raise ValueError("provide at least one trace or a pair of performance reports")
    return int(bool(failed))


if __name__ == "__main__":
    try:
        sys.exit(run())
    except (ValueError, TypeError, OSError) as exc:
        print(f"Invalid input {ascii(str(exc))}", file=sys.stderr)
        sys.exit(2)
