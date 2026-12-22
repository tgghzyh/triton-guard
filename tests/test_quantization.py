"""Offline quantization regressions plus opt-in real PyTorch and proof checks."""

import argparse
import hashlib
import json
import math
import os
import runpy
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from triton_guard import quantization as q

CAPTURE = Path(__file__).resolve().parents[1] / "examples" / "capture_quantization.py"
CPU_SHA = "b2d5ba6bc3fd075711f6403b6a8bcee55cc3f47d27a2132760887bef0711cebd"


def run(*argv):
    parser = argparse.ArgumentParser()
    q.register_quantization(parser.add_subparsers(required=True))
    return q.run_quantization(parser.parse_args(["quantization", *argv]))


def one(fmt, value, code, prefix):
    return dict(
        format=fmt,
        left=[value],
        right=[value],
        left_bytes=[code],
        right_bytes=[code],
        prefix=[prefix],
    )


class QuantizationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "capture.json"

    def replay(self, data, **kwargs):
        self.path.write_bytes(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        )
        return q.check_quantization(self.path, **kwargs)

    def test_frozen_capture_and_json(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(
                run("--example", "--json", "--expected-sha256", CPU_SHA), 0
            )
        report = json.loads(output.getvalue())
        self.assertEqual(report, self.replay(q._example()))
        self.assertTrue(report["ok"])
        self.assertFalse(report["full_check"])
        self.assertEqual(report["rattle_decisions"], 0)
        self.assertEqual(report["antt_claims"], 0)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), CPU_SHA)
        self.assertEqual(report["denominator"], 1 << 24)
        for case, reference, measured in zip(
            report["cases"],
            (30277696992, -39845888),
            (13119032832, 47185920),
            strict=True,
        ):
            self.assertEqual(len(case["steps"]), 16)
            self.assertIsNone(case["first_error"])
            last = case["steps"][-1]
            self.assertEqual(
                (last["reference"], last["measured"]), (reference, measured)
            )
            self.assertEqual(last["bound"], sum(s["increment"] for s in case["steps"]))
            for s in case["steps"]:
                self.assertEqual(s["expected"], s["measured"])
                self.assertEqual(s["error"], abs(s["reference"] - s["measured"]))
                self.assertLessEqual(s["error"], s["bound"])

    def test_fp8_all_finite_encodings_and_all_midpoints(self):
        values = []
        for code in range(127):
            e, m = divmod(code, 8)
            mag = math.ldexp(m, -9) if e == 0 else math.ldexp(1 + m / 8, e - 7)
            values.append(mag)
            for sign in (0, 128):
                value = -mag if sign else mag
                raw, decoded = q._operand("fp8_e4m3fn", value, code | sign, "", [], [])
                self.assertEqual((raw, decoded), (value * 4096, value * 4096))
        self.assertEqual(
            (values[1], values[7], values[8], values[-1]),
            (1 / 512, 7 / 512, 1 / 64, 448),
        )
        for k in range(126):
            for sign in (0, 128):
                mid = (values[k] + values[k + 1]) / 2
                if sign:
                    mid = -mid
                q._operand("fp8_e4m3fn", mid, sign | (k + k % 2), "", [], [])
                with self.assertRaisesRegex(ValueError, "round-to-nearest"):
                    q._operand("fp8_e4m3fn", mid, sign | (k + 1 - k % 2), "", [], [])
        for value, code in (
            (-0.0, 0),
            (0.0, 128),
            (-1 / 4096, 0),
            (1 / 4096, 128),
            (1.0, 184),
        ):
            with self.assertRaisesRegex(ValueError, "sign"):
                q._operand("fp8_e4m3fn", value, code, "", [], [])

    def test_int4_all_codes_ties_and_low_nibble_first(self):
        for i in range(-8, 8):
            self.assertEqual(
                q._operand("int4", i / 4, i & 15, "", [], []), (i * 1024, i * 1024)
            )
            if i != 7:
                midpoint = (i + 0.5) / 4
                q._operand("int4", midpoint, (i + i % 2) & 15, "", [], [])
                with self.assertRaisesRegex(ValueError, "round-to-nearest"):
                    q._operand("int4", midpoint, (i + 1 - i % 2) & 15, "", [], [])
        self.assertEqual(q._codes("int4", [0x87, 0xF1, 0x09], 5, ""), [7, 8, 1, 15, 9])
        data = q._example()
        data["cases"][1] = one("int4", 3, 7, 1.75**2)
        self.assertTrue(self.replay(data)["ok"])
        data["cases"][1]["left_bytes"] = [23]
        with self.assertRaisesRegex(ValueError, "padding"):
            self.replay(data)

    def test_extreme_64_term_saturation_and_cancellation(self):
        data = q._example()
        for row, pc, nc, pos, neg in zip(
            data["cases"], (126, 7), (254, 8), (448, 1.75), (-448, -2), strict=True
        ):
            fp8 = row["format"] == "fp8_e4m3fn"
            row["left"] = [1024, -1024] * 32
            row["right"] = [1024] * 64
            row["left_bytes"] = [pc, nc] * 32 if fp8 else [pc + 16 * nc] * 32
            row["right_bytes"] = [pc] * 64 if fp8 else [pc + 16 * pc] * 32
            row["prefix"] = [
                (j // 2) * (pos + neg) * pos + pos * (pos if j % 2 == 0 else pos + neg)
                for j in range(64)
            ]
        report = self.replay(data)
        self.assertTrue(report["ok"])
        self.assertEqual(report["cases"][0]["steps"][-1]["error"], 0)
        self.assertGreater(report["cases"][1]["steps"][-1]["bound"], 1 << 49)

    def test_exact_cross_term_and_inclusive_boundary(self):
        data = q._example()
        data["cases"] = [one("fp8_e4m3fn", 1.1875, 58, 1.5625), one("int4", 0, 0, 0)]
        step = self.replay(data, max_error="0.15234375")["cases"][0]["steps"][0]
        self.assertEqual(step["kind"], "ok")
        self.assertEqual(step["bound"], step["error"])
        self.assertEqual(step["error"], int(0.15234375 * q.DEN))
        self.assertGreater(step["error"], 2 * 1.1875 * 0.0625 * q.DEN)
        self.assertFalse(
            self.replay(data, max_error="0.152343749999999999999999")["ok"]
        )

    def test_zero_limit_is_a_real_counterexample(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(run("--example", "--max-error", "0"), 1)
        self.assertIn("limit_exceeded at term 2", output.getvalue())
        result = q.check_quantization(max_error="0")
        self.assertFalse(result["ok"])
        for case, idx, err in zip(
            result["cases"], (2, 0), (1 / 512, 1.75), strict=True
        ):
            first = case["first_error"]
            self.assertEqual(
                (first["kind"], first["index"], first["error"]),
                ("limit_exceeded", idx, err * q.DEN),
            )
        for bad in (
            "-1",
            "1.2.3",
            "1e0",
            "nan",
            "inf",
            "1/2",
            "1" + "0" * 10,
            "0." + "1" * 25,
        ):
            with self.assertRaisesRegex(ValueError, "max-error"):
                q.check_quantization(max_error=bad)

    def test_corrupt_prefix_cannot_hide_inside_bound_or_cancel(self):
        data = q._example()
        data["cases"][0]["prefix"][0] = 1.0
        data["cases"][1]["prefix"][0] = -0.75
        report = self.replay(data)
        self.assertFalse(report["ok"])
        for case, kind in zip(
            report["cases"], ("bound_exceeded", "prefix_mismatch"), strict=True
        ):
            self.assertEqual(case["first_error"]["kind"], kind)
            self.assertEqual(case["first_error"]["index"], 0)
            self.assertEqual(case["steps"][-1]["kind"], "ok")

    def test_bad_records(self):
        for key, value in [
            ("backend", "other"),
            ("torch", ""),
            ("schema", 1),
            ("extra", False),
            ("cases", []),
            ("cases", list(reversed(q._example()["cases"]))),
        ]:
            data = q._example()
            data[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.replay(data)
        for key, value in [
            ("left", []),
            ("left", [0.0] * 65),
            ("right", None),
            ("prefix", []),
            ("format", "fp8"),
            ("unknown", 0),
            ("right_bytes", [1]),
        ]:
            data = q._example()
            data["cases"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.replay(data)
        for key, values in [
            (
                "left",
                [math.inf, -math.inf, math.nan, False, "1", {}, 1 / 8192, 1025, -1025],
            ),
            ("prefix", [None, math.nan, 1 / 2**25, 2**27]),
            ("left_bytes", [127, 255, True, 256, -1, 0.0, 1, 128]),
        ]:
            for value in values:
                data = q._example()
                data["cases"][0][key][0] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.replay(data)
        for token in (b"1e-999", b"1e999", b"1.00000000000000000001"):
            with (
                self.subTest(token=token),
                self.assertRaisesRegex(ValueError, "binary64"),
            ):
                self.path.write_bytes(
                    json.dumps(q._example()).encode().replace(b"0.0", token, 1)
                )
                q.check_quantization(self.path)

    def test_binding_file_and_tool_selection(self):
        for raw, msg in [(b'{"k":1,"k":2}', "duplicate"), (b" " * 65537, "64 KiB")]:
            self.path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, msg):
                q.check_quantization(self.path)
        with self.assertRaisesRegex(ValueError, "digest"):
            self.replay(q._example(), expected_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "regular"):
            q.check_quantization(self.path.parent)
        for tool in ("antt", "rattle"):
            with self.assertRaisesRegex(ValueError, "both"):
                q.check_quantization(**{tool: self.path})
        for argv in [[], ["--example", str(self.path)]]:
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                run(*argv)

    def test_checker_calls_bind_each_term_and_fail_closed(self):
        with patch.object(q, "_formal") as formal:
            report = q.check_quantization(require_formal=True)
        calls, goals, _, _ = formal.call_args.args
        self.assertEqual(
            (len(calls), len(goals)),
            (report["rattle_decisions"], report["antt_claims"]),
        )
        items = [(args, ans) for name, args, ans in calls if name == "quant_bound"]
        steps = [s for case in report["cases"] for s in case["steps"]]
        self.assertEqual(len(items), 32)
        for ((a, b, da, db), actual), step in zip(items, steps, strict=True):
            self.assertEqual(actual, (a + da) * (b + db) - a * b)
            self.assertEqual(actual, step["increment"])
        with (
            patch.object(q, "_formal", side_effect=ValueError("checker disagreement")),
            self.assertRaisesRegex(ValueError, "disagreement"),
        ):
            q.check_quantization(require_formal=True)

    def test_cuda_capture_requires_single_explicit_device(self):
        capture = runpy.run_path(str(CAPTURE))["capture"]
        for visible in ("", "0,1", "-1", "GPU-xyz"):
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible),
                self.assertRaisesRegex(ValueError, "assigned GPU"),
            ):
                capture("cuda")

    @unittest.skipUnless(
        os.getenv("TRITON_GUARD_TEST_QUANTIZATION") == "1",
        "optional CPU PyTorch capture",
    )
    def test_actual_cpu_capture(self):
        capture = runpy.run_path(str(CAPTURE))["capture"]
        data = capture("cpu")
        self.assertTrue(self.replay(data)["ok"])
        self.assertEqual(data["cases"], q._example()["cases"])

    @unittest.skipUnless(
        os.getenv("ANTT_BIN") and os.getenv("RATTLE_BIN"), "both proof tools required"
    )
    def test_actual_tools_including_measured_counterexample(self):
        for threshold in (None, "0"):
            report = q.check_quantization(
                require_formal=True,
                max_error=threshold,
                antt=os.environ["ANTT_BIN"],
                rattle=os.environ["RATTLE_BIN"],
            )
            self.assertTrue(report["full_check"])
            self.assertIs(report["ok"], threshold is None)
            self.assertGreater(report["rattle_decisions"], 32)
            self.assertGreater(report["antt_claims"], 32)
