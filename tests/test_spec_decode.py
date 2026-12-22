import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from unittest.mock import patch

from triton_guard import check_spec_decode
from triton_guard.cli import main


def sample():
    return [
        dict(
            kind="rejection",
            drafts=[5, 0, -1, 7],
            reference=[5, 0, 2],
            observed=[5, 0, 2],
        ),
        dict(kind="rejection", drafts=[], reference=[1], observed=[1]),
        dict(kind="budget", scores=[[6, 5], [6, 5], []], budget=3, observed=[2, 1, 0]),
        dict(
            kind="candidates",
            vocab=32,
            reference=[[4, -2147483648], [0, -1082130432]],
            observed=[[4, -2147483648], [0, -1082130432]],
        ),
    ]


class SpecDecodeTests(unittest.TestCase):
    def test_bundled_sample_and_corrupted_allocation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "draft-check.jsonl"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["sample", "spec-decode", "--out", str(path)]), 0)
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(["spec-decode", str(path)]), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(
                (report["records"], report["requests"], report["tokens"]), (3, 4, 5)
            )
            self.assertFalse(report["formal"])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[-1]["observed"] = [1, 2]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                main(["spec-decode", str(path)])
            self.assertIn(
                "record 3 request 0 allocation expected 2, observed 1", err.getvalue()
            )

    def test_stream(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            redirect_stdout(io.StringIO()) as out,
        ):
            path = Path(folder) / "spec.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in sample()))
            self.assertEqual(main(["spec-decode", str(path)]), 0)
            result = json.loads(out.getvalue())
            self.assertEqual(
                (result["requests"], result["records"], result["tokens"]), (6, 4, 6)
            )
            self.assertFalse(result["formal"])

    def test_faults(self):
        for index, changes, match in [
            (0, dict(observed=[5, 0]), "returned count"),
            (0, dict(observed=[5, 0, 9]), "output token 2"),
            (0, dict(observed=[5, 0, 7, 2], reference=[5, 0, 7, 2]), "placeholder"),
            (0, dict(observed=[5, 1, 2], reference=[5, 1, 2]), "accepted draft"),
            (0, dict(drafts=[True]), "integer"),
            (1, dict(reference=[], observed=[]), "array length"),
            (2, dict(observed=[1, 2, 0]), "request 0 allocation"),
            (2, dict(budget=5), "capacity"),
            (2, dict(scores=[[1, 2], [3], []]), "integer"),
            (2, dict(observed=[2, 2, 0]), "allocation"),
            (3, dict(observed=[[4, 0], [0, -1082130432]]), "score bits"),
            (3, dict(vocab=4), "vocabulary"),
            (3, dict(observed=[[0, 0], [0, 0]]), "token"),
            (
                3,
                dict(reference=[[1, 0], [1, 0]], observed=[[1, 0], [1, 0]]),
                "duplicate",
            ),
            (3, dict(observed=[[1, 0]]), "count"),
            (3, dict(other=1), "fields"),
        ]:
            with self.subTest(index=index, changes=changes):
                rows = sample()
                rows[index].update(changes)
                with self.assertRaisesRegex(ValueError, match):
                    check_spec_decode(rows)

    def test_empty_or_unknown(self):
        for rows in ([], [{}], [{"kind": "unknown"}]):
            with self.assertRaises(ValueError):
                check_spec_decode(rows)

    def test_no_verifier_fallback(self):
        with (
            patch(
                "triton_guard.spec_decode._formal",
                side_effect=ValueError("verifier unavailable"),
            ),
            self.assertRaisesRegex(ValueError, "unavailable"),
        ):
            check_spec_decode(sample(), require_formal=True)

    def test_bad_json(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            redirect_stderr(io.StringIO()) as err,
        ):
            path = Path(folder) / "spec.jsonl"
            path.write_text('{"kind":"budget","kind":"rejection"}')
            with self.assertRaises(SystemExit):
                main(["spec-decode", str(path)])
            self.assertIn("duplicate field", err.getvalue())

    def test_zero_and_full_budget(self):
        for b in (0, 2):
            record = dict(kind="budget", scores=[[], [0, 0]], budget=b, observed=[0, b])
            self.assertEqual(check_spec_decode([record]).requests, 2)

    def test_nan(self):
        for invalid in (0x7FC00000, 0x7F800000, -1):
            row = dict(
                kind="candidates",
                vocab=4,
                reference=[[1, invalid]],
                observed=[[1, invalid]],
            )
            with self.assertRaisesRegex(ValueError, "invalid score"):
                check_spec_decode([row])

    def test_cutoff_ties_and_unequal_survival(self):
        for scores, counts in [
            ([[7, 7], [7]], [1, 0]),
            ([[7], [7]], [1, 0]),
            ([[7], [8]], [0, 1]),
        ]:
            with self.subTest(scores=scores):
                row = dict(kind="budget", scores=scores, budget=1, observed=counts)
                self.assertEqual(check_spec_decode([row]).requests, 2)

    def test_all_small_budgets_against_stepwise_allocation(self):
        # A scheduler taking one slot at a time should match the global sort.
        half, one = 1056964608, 1065353216
        choices = [[], [0], [half], [one], [one, half], [half, half], [half, 0]]
        for requests in product(choices, repeat=3):
            counts = [0] * len(requests)
            for budget in range(sum(map(len, requests)) + 1):
                row = dict(
                    kind="budget", scores=list(requests), budget=budget, observed=counts
                )
                self.assertEqual(check_spec_decode([row]).requests, 3)
                available = [
                    i for i, scores in enumerate(requests) if counts[i] < len(scores)
                ]
                if available:
                    # max keeps the first request at equal confidence.
                    best = max(available, key=lambda i: requests[i][counts[i]])
                    counts[best] += 1

    def test_tp_four_rounding_regression(self):
        # Single captured candidate from a four-way global log-partition.
        row = dict(
            kind="candidates",
            vocab=32,
            reference=[[1, -1057229834]],
            observed=[[1, -1057229836]],
        )
        with self.assertRaisesRegex(ValueError, "record 1 candidate 0 score bits"):
            check_spec_decode([row])
