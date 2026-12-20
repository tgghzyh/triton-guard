import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from triton_guard.certificates import export_certificates
from triton_guard.cli import _cases


class TestCertificates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "proofs"
        self.views = [
            dict(rows=2, cols=4, stride=8, kernel_stride=4, name="input\nnot code"),
            dict(rows=2, cols=4, stride=8, kernel_stride=8),
            dict(rows=2, cols=1, stride=1, kernel_stride=3),
            dict(rows=2, cols=1, stride=2**31, kernel_stride=2**31),
            dict(rows=1, cols=1, stride=2, kernel_stride=2**31),
            dict(rows=2**63 + 1, cols=1, stride=1, kernel_stride=1, bits=64),
            dict(rows=3, cols=1, stride=2, kernel_stride=3),
        ]

    def test_serialized_goals(self):
        self.assertEqual(export_certificates(self.views, self.out), len(self.views))
        source = (self.out / "src/Lib.antt").read_text(encoding="utf-8")
        self.assertNotIn("not code", source)
        self.assertIn("v0_different", source)
        self.assertIn("v2_outside", source)
        self.assertIn("v3_overflow", source)
        self.assertNotIn("v4_live", source)
        manifest = json.loads((self.out / "views.json").read_text())
        self.assertEqual(
            [entry["result"]["kind"] for entry in manifest],
            ["layout", "ok", "bounds", "overflow", "ok", "overflow", "layout"],
        )
        with self.assertRaises(FileExistsError):
            export_certificates(self.views, self.out)

    def test_bad_record_creates_nothing(self):
        for records in ([], [*self.views, {}], [{"rows": "1"}]):
            with self.assertRaises((TypeError, ValueError)):
                export_certificates(records, self.out)
            self.assertFalse(self.out.exists())

    @unittest.skipUnless(os.getenv("ANTT_BIN"), "optional AnTT proof checker")
    def test_checker_accepts_corpus_and_rejects_false_witness(self):
        records = [case[phase] for case in _cases() for phase in ("before", "after")]
        export_certificates(self.views + records, self.out)
        cmd = [os.environ["ANTT_BIN"], "check", "--no-cache", str(self.out / "src")]
        subprocess.run(cmd, check=True, timeout=120)
        mutant = self.out.parent / "mutant"
        shutil.copytree(self.out, mutant)
        path = mutant / "src/Lib.antt"
        original = path.read_text(encoding="utf-8")
        wrong = original.replace(
            "v0_expected : Equal (1 * 8) 8", "v0_expected : Equal (1 * 8) 4"
        )
        self.assertNotEqual(original, wrong)
        path.write_text(wrong, encoding="utf-8", newline="\n")
        result = subprocess.run(
            [*cmd[:-1], str(mutant / "src")],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("v0_expected", result.stdout)
        self.assertIn("the goal does not follow", result.stdout)
