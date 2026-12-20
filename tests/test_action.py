import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestAction(unittest.TestCase):
    def invoke(self, **inputs):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step summary.md"
            env = {k: v for k, v in os.environ.items() if not k.startswith("TG_")}
            env["GITHUB_STEP_SUMMARY"] = str(path)
            env.update({"TG_" + k.upper(): v for k, v in inputs.items()})
            result = subprocess.run(
                [sys.executable, "-I", str(root / "ci/run.py")],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
            )
            summary = path.read_text(encoding="utf-8") if path.exists() else ""
            return result.returncode, result.stdout, summary

    def test_report_all_failure_groups(self):
        status, text, summary = self.invoke(
            layouts="examples/views.jsonl",
            paged="examples/paged.jsonl",
            speculative="examples/speculative.jsonl",
            baseline="examples/perf-before.json",
            candidate="examples/perf-after.json",
        )
        self.assertEqual(status, 1, text)
        self.assertIn("stale-map", text)
        self.assertIn("packed-source-stride", text)
        self.assertIn("**layouts** checked 3, failed 2", summary)
        self.assertIn("**paged** checked 4, failed 3", summary)
        self.assertIn("**speculative** checked 4, failed 2", summary)
        self.assertIn("**performance** checked 2, failed 1", summary)

    def test_pass_and_configuration_errors(self):
        baseline = "examples/perf-before.json"
        self.assertEqual(self.invoke(baseline=baseline, candidate=baseline)[0], 0)
        self.assertEqual(self.invoke()[0], 2)
        self.assertEqual(self.invoke(baseline=baseline)[0], 2)
        self.assertEqual(self.invoke(layouts="missing.jsonl")[0], 2)
