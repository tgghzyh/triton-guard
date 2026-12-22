"""No PyTorch, GPU or compiler is needed for the default attention tests."""

import argparse
import hashlib
import json
import math
import os
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from triton_guard import attention, numerics
from triton_guard.sglang_service import _encode

CAPTURE = Path(__file__).resolve().parents[1] / "examples" / "capture_attention.py"


def synthetic():
    """Round a generated case to float32 for schema and fault-injection tests."""
    record = attention._example()
    record.update(source="torch", version="synthetic", dtype="float32")
    for case in record["cases"]:
        for field in attention._FIELDS:
            case[field] = [
                [struct.unpack("!f", struct.pack("!f", x))[0] for x in row]
                for row in case[field]
            ]
    return record


def run(*args):
    parser = argparse.ArgumentParser()
    attention.register_attention(parser.add_subparsers(required=True))
    return attention.run_attention(parser.parse_args(["attention", *args]))


class AttentionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "attention.json"

    def replay(self, data, **kwargs):
        self.path.write_bytes(_encode(data))
        return attention.check_attention(self.path, **kwargs)

    def test_cli_example_and_recording_are_distinct(self):
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(run("--example", "--json"), 0)
        report = json.loads(out.getvalue())
        self.assertTrue(report["ok"])
        self.assertFalse(report["full_check"])
        self.assertEqual(report["source"], "python")
        self.assertEqual(report["empty_rows"], 2)
        self.assertEqual(report["cases"], 8)
        self.assertEqual(report["mask_decisions"], 80)
        self.assertEqual(report["antt_claims"], 0)
        self.assertEqual(report["rattle_decisions"], 0)
        with self.assertRaises(ValueError):
            self.replay(attention._example())
        data = synthetic()
        result = self.replay(data)
        self.assertTrue(result["ok"])
        self.assertEqual(result["sha256"], hashlib.sha256(_encode(data)).hexdigest())
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(
                run(str(self.path), "--expected-sha256", result["sha256"], "--json"), 0
            )
        self.assertEqual(json.loads(out.getvalue()), result)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.replay(data, expected_sha256="0" * 64)
        for args in ([], [str(self.path), "--example"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run(*args)

    def test_pinned_inputs_and_schema(self):
        for mutate in (
            lambda d: d["cases"].pop(),
            lambda d: d["cases"][1].update(plan=d["cases"][0]["plan"]),
            lambda d: d["cases"][3]["plan"].update(q0=2, k0=0),
            lambda d: d["cases"][4]["plan"]["valid"].__setitem__(0, True),
            lambda d: d["cases"][4]["plan"]["k"][0].__setitem__(1, 1.0),
            lambda d: d["cases"][-1]["mask"][0].__setitem__(0, 1),
            lambda d: d["cases"][0]["scores"][0].__setitem__(1, True),
            lambda d: d["cases"][0]["output"][0].__setitem__(0, 1.0 + 2**-40),
            lambda d: d["cases"][7]["shifted_weighted"][1].pop(),
            lambda d: d["cases"][1].pop("output"),
            lambda d: d.update(schema=True),
            lambda d: d.update(dtype="float16"),
            lambda d: d.update(atol=1.0),
            lambda d: d.update(cuda="13.0"),
        ):
            data = synthetic()
            mutate(data)
            with self.assertRaises(ValueError):
                self.replay(data)
        raw = _encode(synthetic())
        for bad in (
            raw[:-1],
            b'{"dtype":"float32",' + raw[1:],
            b"[" * 2000 + b"]" * 2000,
        ):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                attention.check_attention(self.path)
        for bad_number in (math.inf, -math.inf, math.nan):
            data = synthetic()
            data["cases"][0]["scores"][0][0] = bad_number
            self.path.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaises(ValueError):
                attention.check_attention(self.path)

    def test_future_padding_window_and_empty_mask(self):
        data = synthetic()
        masks = [case["mask"] for case in data["cases"][::2]]
        self.assertEqual(
            masks[0],
            [[True, False, True, False, False], [True, False, True, True, False]],
        )
        self.assertEqual(masks[1], masks[0])
        self.assertEqual(
            masks[2],
            [[False, True, False, True, False], [False, False, False, True, True]],
        )
        self.assertEqual(masks[3], [[False, True, False, False, False], [False] * 5])
        for index, row, col in ((0, 0, 3), (2, 0, 1), (4, 0, 0), (5, 1, 4), (7, 1, 2)):
            data = synthetic()
            case = data["cases"][index]
            case["mask"][row][col] = not case["mask"][row][col]
            result = self.replay(data)
            self.assertFalse(result["ok"])
            self.assertEqual(
                result["first_error"]["field"],
                f"mask[q={case['plan']['q0'] + row},k={case['plan']['k0'] + col}]",
            )

    def test_detect_wrong_layout_rotations_probabilities_and_sdpa(self):
        for index, key, row, col in (
            (1, "query", 0, 1),
            (5, "key", 4, 3),
            (2, "scores", 0, 2),
            (0, "probabilities", 1, 0),
            (3, "shifted_probabilities", 0, 2),
            (2, "weighted", 1, 0),
            (4, "shifted_weighted", 0, 3),
            (7, "output", 0, 1),
        ):
            data = synthetic()
            data["cases"][index][key][row][col] = 0.0
            error = self.replay(data)["first_error"]
            self.assertEqual(error["field"], f"{key}[{row},{col}]")
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(run(str(self.path)), 1)
            self.assertIn("FAIL", out.getvalue())

    def test_strict_zero_and_inclusive_tolerance(self):
        for key in (
            "probabilities",
            "shifted_probabilities",
            "weighted",
            "shifted_weighted",
            "output",
        ):
            data = synthetic()
            data["cases"][-1][key][1][0] = 2**-149
            self.assertFalse(self.replay(data)["ok"])
        data = synthetic()
        data["cases"][0]["probabilities"][0][1] = 2**-149
        self.assertFalse(self.replay(data)["ok"])
        data = synthetic()
        data["cases"][-1]["output"][0][0] = 0.625 + 2**-16
        self.assertTrue(self.replay(data)["ok"])
        data["cases"][-1]["output"][0][0] += 2**-24
        self.assertFalse(self.replay(data)["ok"])

    def test_relation_checks_tighter_than_separate_reference_checks(self):
        data = synthetic()
        for col in (0, 2):
            data["cases"][0]["probabilities"][0][col] += 5 * 2**-19
        error = self.replay(data)["first_error"]
        self.assertEqual(error["field"], "mass[0]")
        self.assertEqual(error["expected"], 1.0)
        self.assertGreater(error["actual"], 1.0 + 2**-16)
        data = synthetic()
        # Each output is within tolerance individually. The two layouts disagree.
        data["cases"][-2]["output"][0][0] += 2**-16
        data["cases"][-1]["output"][0][0] -= 2**-16
        self.assertEqual(
            self.replay(data)["first_error"]["field"], "layout_output[0,0]"
        )
        data = synthetic()
        # Each score is close to the reference, but their common rebase is wrong.
        for index in range(4):
            row = data["cases"][index]["scores"][0]
            shift = 0.000012 if index < 2 else -0.000012
            row[0] = struct.unpack("!f", struct.pack("!f", row[0] + shift))[0]
        self.assertEqual(
            self.replay(data)["first_error"]["field"], "rebase_scores[0,0]"
        )

    def test_formal_fails_closed_and_binds_evidence(self):
        tool = Path(__file__).resolve()
        with self.assertRaisesRegex(ValueError, "both"):
            attention.check_attention(example=True, antt=tool)
        for admitted, rejected in ((False, "AnTT"), (True, "Rattle")):
            with (
                patch.object(numerics, "_check_antt", return_value=(admitted, 0)),
                patch.object(numerics, "_invoke", return_value=(0, "true")),
                self.assertRaisesRegex(ValueError, rejected),
            ):
                attention.check_attention(
                    example=True, require_formal=True, antt=tool, rattle=tool
                )
        data = synthetic()
        replacement = synthetic()
        replacement["cases"][0]["scores"][0][0] = 0.0
        with (
            patch.object(
                attention,
                "_formal",
                side_effect=lambda *_: self.path.write_bytes(_encode(replacement)),
            ),
            self.assertRaisesRegex(ValueError, "changed during"),
        ):
            self.replay(data, require_formal=True)

    def test_multi_device_capture_fails_before_torch_import(self):
        if not CAPTURE.exists():
            self.skipTest("capture script requires a source checkout")
        capture = runpy.run_path(str(CAPTURE))["capture"]
        for visible in ("", "0,1", "-1", "all"):
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible),
                self.assertRaisesRegex(ValueError, "isolate"),
            ):
                capture("cuda")

    @unittest.skipUnless(
        os.environ.get("TRITON_GUARD_TEST_ATTENTION") == "1",
        "opt in to PyTorch CPU test",
    )
    def test_cpu_sdpa(self):
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(CAPTURE),
                "--device",
                "cpu",
                "--out",
                str(self.path),
            ],
            check=True,
            capture_output=True,
        )
        report = attention.check_attention(self.path)
        self.assertTrue(report["ok"])
        self.assertEqual(report["device"], "cpu")

    @unittest.skipUnless(
        os.environ.get("ANTT_BIN") and os.environ.get("RATTLE_BIN"),
        "requires both real checkers",
    )
    def test_dual_tools_verify_success_and_counterexample(self):
        tools = dict(
            antt=Path(os.environ["ANTT_BIN"]),
            rattle=Path(os.environ["RATTLE_BIN"]),
            require_formal=True,
        )
        report = attention.check_attention(example=True, **tools)
        self.assertTrue(report["ok"] and report["full_check"])
        self.assertGreater(report["antt_claims"], 100)
        self.assertGreater(report["rattle_decisions"], report["mask_decisions"])
        data = synthetic()
        data["cases"][4]["mask"][0][0] = True
        data["cases"][6]["output"][1][2] = 2**-149
        report = self.replay(data, **tools)
        self.assertTrue(report["full_check"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_error"]["field"], "mask[q=35,k=32]")
