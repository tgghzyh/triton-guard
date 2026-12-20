import json
import unittest
from copy import deepcopy
from pathlib import Path

from triton_guard.layout import check_layout
from triton_guard.perf import compare_performance

ROOT = Path(__file__).resolve().parents[1]


def report(values, better="lower"):
    return {
        "hardware": "device 1",
        "workload": "decode batch 4",
        "metrics": {"time": {"unit": "ms", "better": better, "samples": values}},
    }


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class TestPerformance(unittest.TestCase):
    def test_examples(self):
        before = read("examples/perf-before.json")
        after = read("examples/perf-after.json")
        after["metrics"] = dict(reversed(list(after["metrics"].items())))
        check = compare_performance(before, after)
        self.assertFalse(check)
        self.assertEqual(check.mode, "paired")
        self.assertEqual(
            [(m.name, m.regression_pct, m.regressed) for m in check.metrics],
            [("output_throughput", -5, False), ("p95_ttft", 10, True)],
        )
        self.assertIn("FAIL  p95_ttft", str(check))
        self.assertIn("PASS  output_throughput", str(check))
        with self.assertRaisesRegex(ValueError, "REGRESSION"):
            check.require_ok()
        payload = check.as_dict()
        self.assertFalse(payload["ok"])
        self.assertEqual(json.loads(json.dumps(payload, allow_nan=False)), payload)
        compare_performance(before, after, max_regression_pct=10).require_ok()

    def test_both_directions_and_exact_threshold(self):
        for better, at_limit, worse in [
            ("lower", 0.315, 0.315001),
            ("higher", 0.285, 0.284999),
        ]:
            before = report([0.30] * 3, better)
            check = compare_performance(before, report([at_limit] * 3, better))
            self.assertTrue(check.ok)
            self.assertEqual(check.metrics[0].regression_pct, 5)
            self.assertFalse(compare_performance(before, report([worse] * 3, better)))
        constant = report([1, 2, 3])
        self.assertTrue(compare_performance(constant, constant, max_regression_pct=0))

    def test_preserves_pairing_and_ignores_one_outlier(self):
        before = report([10, 20, 30])
        after = report([11, 2000, 33])
        check = compare_performance(before, after)
        metric = check.metrics[0]
        self.assertEqual((metric.baseline, metric.candidate), (20, 33))
        self.assertEqual(metric.regression_pct, 10)
        after = report([10, 20, 30, 40])
        check = compare_performance(report([10] * 4), after)
        self.assertEqual(check.metrics[0].regression_pct, 150)

    def test_reject_invalid_numbers(self):
        valid = report([1, 2, 3])
        invalid = [False, None, "1", -1, float("nan"), float("inf"), 10**400]
        for bad in invalid:
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                compare_performance(valid, valid, max_regression_pct=bad)
        for bad in [*invalid, 0]:
            with self.subTest(sample=bad), self.assertRaises(ValueError):
                compare_performance(valid, report([1, bad, 3]))
        with self.assertRaises(ValueError):
            compare_performance(report([1e-300] * 3), report([1e300] * 3))

    def test_reject_invalid_or_unmatched_reports(self):
        valid = report([1, 2, 3])
        for update in (
            {"hardware": "device 2"},
            {"workload": "decode batch 8"},
            {"metrics": {}},
            {"metrics": {"new": valid["metrics"]["time"]}},
            {"extra": 1},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                compare_performance(valid, valid | update)
        for update in (
            {"unit": "us"},
            {"better": "higher"},
            {"better": "faster"},
            {"samples": [1, 2, 3, 4]},
            {"samples": [1, 2]},
            {"samples": "123"},
            {"extraneous": None},
        ):
            candidate = deepcopy(valid)
            candidate["metrics"]["time"].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                compare_performance(valid, candidate)
        for bad in (None, 0, [], {}, valid | {"workload": " "}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare_performance(bad, bad)

    def test_cpu_summary_and_tail_regression(self):
        old = read("docs/results/cpu-a.json")
        new = deepcopy(old)
        new["results"].reverse()
        check = compare_performance(old, new, max_regression_pct=0)
        self.assertTrue(check)
        self.assertEqual(check.mode, "summary")
        self.assertIsNone(check.hardware)
        self.assertEqual(len(check.metrics), 4 * len(old["results"]))
        new["results"][0]["check_layout"]["p95_us"] *= 2
        check = compare_performance(old, new)
        failures = [m for m in check.metrics if m.regressed]
        self.assertEqual(len(failures), 1)
        self.assertTrue(failures[0].name.endswith("/check_layout/p95_us"))
        self.assertAlmostEqual(failures[0].regression_pct, 100)

    def test_cpu_rejects_matching_but_impossible_diagnostics(self):
        report = read("docs/results/cpu-a.json")
        report["results"] = report["results"][:1]
        for kind, row, bounds in [
            ("bounds", 1, "inside"),
            ("bounds", 2, "outside"),
            ("layout", 2, "inside"),
            ("layout", 2, "outside"),
            ("overflow", 2, "outside"),
            ("ok", None, "outside"),
        ]:
            report["results"][0].update(rows=3, kind=kind, row=row, bounds_only=bounds)
            with (
                self.subTest(kind=kind, row=row, bounds=bounds),
                self.assertRaises(ValueError),
            ):
                compare_performance(report, deepcopy(report))

    def test_cpu_allows_first_error_and_whole_view_to_differ(self):
        report = read("docs/results/cpu-a.json")
        report["results"] = report["results"][:1]
        for rows, stride, pitch in [
            (3, 1, 2),  # Row 1 fits but row 2 exceeds storage.
            (2, 1, 2**31),  # Overflow wins a tie with bounds at row 1.
            (3, 2**30, 2**30),  # First overflow at row 2, identical pitches.
        ]:
            result = check_layout(rows=rows, cols=1, stride=stride, kernel_stride=pitch)
            report["results"][0].update(
                rows=rows,
                kind=result.kind,
                row=result.row,
                bounds_only="inside" if result.all_in_bounds else "outside",
            )
            with self.subTest(result=result):
                self.assertTrue(compare_performance(report, deepcopy(report)))

    def test_cpu_mismatches_and_invalid_inputs(self):
        old = read("docs/results/cpu-a.json")
        for key, value in (
            ("samples", False),
            ("platform", "other"),
            ("results", []),
            ("results", old["results"][:-1]),
            ("results", old["results"] * 2),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_performance(old, old | {key: value})
        for field, value in (("row", True), ("rows", 0), ("bounds_only", "outside")):
            new = deepcopy(old)
            new["results"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare_performance(old, new)
        for bad in (float("nan"), 0.001, -1):
            new = deepcopy(old)
            new["results"][0]["check_layout"]["p95_us"] = bad
            with self.subTest(value=bad), self.assertRaises(ValueError):
                compare_performance(old, new)
        with self.assertRaises(ValueError):
            compare_performance(old, report([1, 2, 3]))
