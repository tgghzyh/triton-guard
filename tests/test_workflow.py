"""Exercise the documented 1.x workflow without a model or framework."""

import json
import tempfile
import unittest
from pathlib import Path

from triton_guard import inspect_trace, minimize, read_events, verify_bundle

ROOT = Path(__file__).resolve().parents[1]


class TestWorkflow(unittest.TestCase):
    def test_captured_single_write_and_corrected_control(self):
        source = ROOT / "examples/model-middle.jsonl"
        inspection = inspect_trace(source)
        self.assertEqual(inspection.summary["slots"], 34)
        (record,) = read_events(source)
        # Reconstruct the intended slots without consulting the reported index.
        slots = [
            row[token // 16] * 16 + token % 16
            for row in record["block_table"]
            for token in range(17)
        ]
        self.assertEqual(
            [
                (i, a, b)
                for i, (a, b) in enumerate(
                    zip(slots, record["slot_mapping"], strict=True)
                )
                if a != b
            ],
            [(8, 40, 88)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "repro"
            report = minimize(source, out)
            self.assertEqual((report["rows_before"], report["rows_after"]), (2, 1))
            self.assertEqual(report["original"], inspection.result.as_dict())
            verify_bundle(out).require_ok()
            fixed = Path(tmp) / "control.jsonl"
            fixed.write_text(
                json.dumps(record | {"slot_mapping": slots}), encoding="utf-8"
            )
            inspect_trace(fixed).result.require_ok()

    def test_published_observations_agree_across_planners(self):
        for model in ("pythia", "smollm2"):
            path = ROOT / "docs/results"
            reference, kernels = [
                json.loads(
                    (path / f"{model}-{planner}.json").read_text(encoding="utf-8")
                )
                for planner in ("cpu", "vllm-cpu")
            ]
            self.assertEqual(reference["planner"], "torch")
            self.assertEqual(kernels["planner"], "vllm")
            self.assertEqual(reference["results"], kernels["results"])
            trials = kernels["results"]
            self.assertEqual(len(trials), 8)
            self.assertEqual(
                {(r["batch"], r["tokens_per_request"]) for r in trials},
                {(b, n) for b in (2, 4) for n in (15, 16, 17, 33)},
            )
            for run in trials:
                self.assertEqual(run["clean"]["kind"], "ok")
                self.assertEqual(run["clean"]["kv_mismatches"], 0)
                self.assertEqual(run["clean"]["max_abs_logit_delta"], 0)
                for fault in ("middle", "single", "swapped"):
                    self.assertEqual(run[fault]["kind"], "slot")
                    self.assertGreater(run[fault]["kv_mismatches"], 0)
                    self.assertGreater(run[fault]["max_abs_logit_delta"], 0)
                    self.assertNotEqual(run[fault]["expected"], run[fault]["actual"])
            changed = [
                sum(r[k]["changed_greedy_tokens"] for r in trials)
                for k in ("clean", "middle", "single", "swapped")
            ]
            self.assertEqual(changed, [0, 0 if model == "smollm2" else 8, 8, 24])
