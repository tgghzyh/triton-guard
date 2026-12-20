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

    def test_replay_failures_keep_trace_history(self):
        status, text, summary = self.invoke(
            replay="examples/trace.jsonl",
            lifetime="examples/lifetime.jsonl",
            rollback="examples/rollback.jsonl",
            paged="examples/paged.jsonl",
        )
        self.assertEqual(status, 1, text)
        self.assertIn("step 8  request r2", text)
        self.assertIn("STALE_WRITE", text)
        self.assertIn("STALE_SOURCE", text)
        for label in ("replay", "lifetime", "rollback"):
            self.assertIn(f"**{label}** checked 1, failed 1", summary)
        self.assertIn("**paged** checked 4, failed 3", summary)

    def test_valid_traces_and_incomplete_evidence(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        with tempfile.TemporaryDirectory() as tmp:
            inputs = {}
            for label, name, count in [
                ("replay", "trace", 1),
                ("lifetime", "lifetime", 5),
                ("rollback", "rollback", 2),
            ]:
                lines = (
                    (examples / f"{name}.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                )
                path = Path(tmp) / f"small {name}.jsonl"
                path.write_text("\n".join(lines[:count]), encoding="utf-8")
                inputs[label] = str(path)
            status, text, summary = self.invoke(**inputs)
            self.assertEqual(status, 0, text)
            for label in inputs:
                self.assertIn(f"**{label}** checked 1, failed 0", summary)
            Path(inputs["lifetime"]).write_text(
                '{"op":"gap","step":3}', encoding="utf-8"
            )
            status, text, summary = self.invoke(**inputs)
            self.assertEqual(status, 2, text)
            self.assertIn("INCOMPLETE", text)
            self.assertIn("**lifetime** checked 1, failed 0, 1 incomplete", summary)
            self.assertIn("**rollback** checked 1, failed 0", summary)

    def test_reject_misrouted_traces(self):
        for label in ("replay", "lifetime", "rollback"):
            with self.subTest(label=label):
                status, _, _ = self.invoke(**{label: "examples/paged.jsonl"})
                self.assertEqual(status, 2)
