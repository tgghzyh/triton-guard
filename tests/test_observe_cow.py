"""Exercise copy-on-write observation from synthetic CPU tensors."""

import runpy
import tempfile
import unittest
from pathlib import Path

from triton_guard import check_proof, read_events

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/observe_cow.py"


class TestObserveCow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("optional PyTorch integration") from None

    def test_recorded_copy_and_short_copy(self):
        run = runpy.run_path(str(EXAMPLE))["run"]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "observations"
            checks = run(out)["cases"]
            for name, kind, tail in (
                ("clean", "ok", 42),
                ("short", "copy_mismatch", 0),
            ):
                result = checks[name]
                self.assertTrue(result["ok"])
                self.assertFalse(result["full_check"])
                self.assertTrue(result["coverage_sha256"])
                self.assertEqual(result["kind"], kind)
                records = list(read_events(out / f"{name}.jsonl"))
                copy = records[-1]
                self.assertEqual(copy["op"], "detach")
                self.assertEqual((copy["block"], copy["target"]), (5, 2))
                self.assertEqual(copy["target_generation"], 2)
                self.assertEqual(copy["words"], 2)
                self.assertEqual(copy["before"], [41, 42])
                self.assertEqual(copy["retained"], [41, 42])
                self.assertEqual(copy["copied"], [41, tail])

            # A clean-trace gate must reject the injected short copy.
            short = out / "short"
            plan = EXAMPLE.with_name("plans") / "cow.jsonl"
            wrong = check_proof(short, against=out / "short.jsonl", coverage=plan)
            self.assertEqual(wrong.binding, "matched")
            self.assertFalse(wrong.ok)
            self.assertEqual(
                check_proof(short, against=out / "clean.jsonl").binding, "changed"
            )
            with self.assertRaises(FileExistsError):
                run(out)
