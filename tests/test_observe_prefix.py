"""Exercise the prefix observer on a CPU with synthetic marker values."""

import runpy
import tempfile
import unittest
from pathlib import Path

from triton_guard import check_proof, read_events, replay
from triton_guard.prefix_model import analyze

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/observe_prefix.py"
PLANS = EXAMPLE.with_name("plans")


class TestObservePrefix(unittest.TestCase):
    def test_kv_oracle_checks_non_marker_lanes_and_padding(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch integration")

        def store(keys, values, k_cache, v_cache, targets, dtype, k_scale, v_scale):
            self.assertEqual(dtype, "auto")
            k_cache.flatten(0, 1).index_copy_(0, targets, keys)
            v_cache.flatten(0, 1).index_copy_(0, targets, values)

        cache = runpy.run_path(str(EXAMPLE))["_KVCache"](torch, 2, 4, "cpu", store)
        cache.write(torch.tensor([6, 3]), torch.tensor([201, 202]))
        expected = [0, 0, 0, 202, 0, 0, 201, 0]
        self.assertEqual(cache.read(expected), expected)
        for location in (cache.key[1, 2, 1, 63], cache.value[1, 3, 0, 0]):
            original = location.item()
            location.add_(1)
            with self.assertRaises(AssertionError):
                cache.read(expected)
            location.fill_(original)

    def test_vllm_requires_cuda(self):
        run = runpy.run_path(str(EXAMPLE))["run"]
        with self.assertRaisesRegex(ValueError, "cuda"):
            run(None, backend="vllm")

    def test_tool_paths_are_a_pair(self):
        run = runpy.run_path(str(EXAMPLE))["run"]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "observations"
            for args in ({"antt": Path("antt")}, {"rattle": Path("rattle")}):
                with self.assertRaisesRegex(ValueError, "supply both"):
                    run(out, **args)
                self.assertFalse(out.exists())

    def test_recorded_writes_and_marker_changes(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("optional PyTorch integration")
        run = runpy.run_path(str(EXAMPLE))["run"]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "observations"
            summary = run(out)
            self.assertEqual(summary["device"], "cpu")
            for name, kind in (("clean", "ok"), ("negative", "prefix_overwrite")):
                case = summary["cases"][name]
                self.assertTrue(case["ok"])
                self.assertFalse(case["full_check"])
                self.assertEqual(case["kind"], kind)
                self.assertEqual(len(case["coverage_sha256"]), 64)
                rows = list(read_events(out / f"{name}.jsonl"))
                self.assertTrue(replay(rows).ok)
                self.assertEqual([row["step"] for row in rows], [0, 1, 2, 3])
                self.assertEqual(rows[-1]["slot_mapping"], [26, 27, 4])
                observation = case["observation"]
                slots = [20, 21, 22, 23, 8, 9, 10, 11, 24, 25]
                self.assertEqual(observation["prefix_slots"], slots)
                self.assertEqual(rows[0]["slot_mapping"], slots)
                before, first, second, resumed = observation["snapshots"]
                self.assertEqual(before, list(range(100, 110)))
                self.assertEqual(second, resumed)
                if name == "clean":
                    self.assertEqual(first, before)
                    self.assertEqual(second, before)
                    self.assertEqual(observation["changes"], [])
                else:
                    self.assertEqual(first, before[:-1] + [200])
                    self.assertEqual(second, first[:4] + [300, 301] + first[6:])
                    self.assertEqual(
                        observation["changes"],
                        [
                            {"step": 1, "slot": 25},
                            {"step": 2, "slot": 8},
                            {"step": 2, "slot": 9},
                        ],
                    )
                    self.assertIn("slot 25", case["detail"])
                    self.assertEqual(case["step"], 3)
                self.assertEqual(
                    analyze(rows)["calls"][-1],
                    (
                        "transition",
                        [0, 3, 10, 10, 13, 0, len(observation["changes"])],
                        name == "clean",
                    ),
                )

            negative = out / "negative"
            unexpected = check_proof(
                negative,
                against=out / "negative.jsonl",
                coverage=PLANS / "prefix-negative.jsonl",
                require_coverage=True,
            )
            self.assertEqual(unexpected.binding, "matched")
            self.assertFalse(unexpected.ok)
            self.assertEqual(
                check_proof(
                    negative,
                    against=out / "clean.jsonl",
                    coverage=PLANS / "prefix-clean.jsonl",
                    require_coverage=True,
                ).binding,
                "changed",
            )
            with self.assertRaisesRegex(ValueError, "coverage mismatch at event 1"):
                check_proof(
                    negative,
                    against=out / "negative.jsonl",
                    coverage=PLANS / "prefix-clean.jsonl",
                    require_coverage=True,
                )
            with self.assertRaises(FileExistsError):
                run(out)
