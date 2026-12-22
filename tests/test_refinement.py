"""Force the translation check to see drift beyond the finite control set."""

import json
import runpy
import unittest
from pathlib import Path

from triton_guard import _decisions as image
from triton_guard._decisions import DECISIONS
from triton_guard.proof_suite import _CONTROLS, _NUMERIC, _decision

ROOT = Path(__file__).resolve().parents[1]
CHECK = runpy.run_path(str(ROOT / "ci/check_refinement.py"))
INPUTS = CHECK["INVENTORY"]["INPUTS"]


class TestDecisionRefinement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = {p: (ROOT / p).read_text("utf-8") for p in INPUTS}
        cls.actual = CHECK["TARGET"].read_text("utf-8")
        cls.expected = CHECK["render"](cls.sources)

    def test_every_command_is_bound(self):
        CHECK["check"](self.actual, self.expected)
        self.assertEqual(DECISIONS.keys(), _CONTROLS.keys() | _NUMERIC.keys())
        for path in INPUTS[4:6]:
            for command, args, answer in json.loads(self.sources[path]):
                self.assertEqual(
                    _decision(command, args, answer), (command, tuple(args), answer)
                )

    def test_wrong_python_answer_fails_even_without_tools(self):
        with self.assertRaisesRegex(ValueError, "disagrees"):
            _decision("attention_visible", [9, 7, 2, 1], True)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            _decision("quant_bound", [3, 4, 1, 2], 10)

    def test_composite_layout_boundaries(self):
        high = 2**32 - 1
        for stride in (1, 2**31 - 1, 2**31, high):
            for pitch in (1, stride, high):
                self.assertEqual(
                    image.row_one_matches(high, 1, stride, pitch), stride == pitch
                )
                last = image.wide_product(high - 1, pitch)
                self.assertEqual(last, (high - 1) * pitch)
                for bits in (32, 64):
                    self.assertEqual(
                        image.product_fits(last, bits), last < 2 ** (bits - 1)
                    )
            if stride > 1:
                self.assertEqual(image.packed_gap(2, 0, 1, stride), stride - 1)
            else:
                with self.assertRaises(ValueError):
                    image.packed_gap(2, 0, 1, stride)
            if stride < 2**31:
                self.assertEqual(image.row_offset(1, 0, 1, stride), stride)
            else:
                with self.assertRaises(ValueError):
                    image.row_offset(1, 0, 1, stride)
        _decision("copy", [2**31, 2, 0, 1, 1, 2**32], True)

    def test_frozen_controls_and_domains(self):
        for name, (positive, negative) in _CONTROLS.items():
            _decision(name, list(positive), True)
            _decision(name, list(negative), False)
        for name, cases in _NUMERIC.items():
            for values, expected in cases:
                _decision(name, list(values), expected)
        for command, args, answer in [
            ("attention_visible", [4, 4, 0, 2], True),
            ("slot", [0, 0, 0], 0),
            ("queue_budget", [4294967295, 1, 0], 4294967296),
            ("layout_last_safe", [1, 16], 9223372036854775807),
            ("quant_bound", [1073741824, 0, 0, 0], 0),
            ("memory_race", [1, 1, 0, 3, 1, 1, 0, 0], True),
        ]:
            with (
                self.subTest(command=command),
                self.assertRaisesRegex(ValueError, "preconditions"),
            ):
                _decision(command, args, answer)

    def test_driver_must_apply_the_same_domain_without_shortcuts(self):
        driver = INPUTS[2]
        for change in [
            ("assert!(valid <= 1);", ""),
            (
                "let result = rowguard::attention_visible",
                'if q == 4129171 { println!("false"); continue; } let result = rowguard::attention_visible',
            ),
            ("if stride < 2147483648", "if stride < 2147483647"),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                CHECK["render"](
                    self.sources | {driver: self.sources[driver].replace(*change)}
                )

    def test_image_drift(self):
        for old, new in [
            ("members - votes < votes", "members - votes <= votes"),
            ("x % 4294967296", "x % 2147483648"),
            ('"queue_head": queue_head', '"queue_head": attention_visible'),
            ("return pitch == stride", "return pitch == stride or pitch == 4129171"),
        ]:
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, "differ"):
                CHECK["check"](self.actual.replace(old, new), self.expected)

    def test_unsupported_operations(self):
        for expr in ["a ** 2", "a or b", "!a == b", "a < b < 3", "missing(a)", "a[1]"]:
            with self.subTest(expr=expr), self.assertRaises((ValueError, SyntaxError)):
                CHECK["_expr"](expr, {"a", "b"}, set())

    def test_all_inference_oracles(self):
        cases = runpy.run_path(str(ROOT / "ci/check_inference.py"))["cases"]
        for name, values, answer in cases():
            self.assertEqual(DECISIONS[name](*values), answer)
