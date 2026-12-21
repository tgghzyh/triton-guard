"""Independent arithmetic checks and command-level tests for layout replay."""

import json
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

from triton_guard import check_layout
from triton_guard.proof_suite import _batches, _decision

REPLAY = Path(__file__).resolve().parents[1] / "rattle" / "replay"
compare = runpy.run_path(str(REPLAY / "compare.py"))["compare"]
BINARY = Path("replay")
MAX = 2**32 - 1


def first_error(rows, stride, pitch, bits):
    """Binary-search the first bad base, with no division by the pitch."""
    low, high = 0, rows
    while low < high:
        row = (low + high) // 2
        if row * stride != row * pitch or (row * pitch).bit_length() >= bits:
            high = row
        else:
            low = row + 1
    return low if low < rows else 0


class TestLayoutControls(unittest.TestCase):
    def test_scalar_controls(self):
        seen = set()
        for name, args, answer in json.loads(
            (REPLAY / "layout-cases.json").read_text("utf-8")
        ):
            with self.subTest(name=name, args=args):
                call = _decision(name, args, answer)
                _, responses = next(_batches([call]))
                self.assertNotEqual(responses[0], responses[1])
                self.assertEqual(responses[2], str(answer).lower())
                key = (name, *args)
                self.assertNotIn(key, seen)
                seen.add(key)
                has_storage = name in ("layout_kind", "layout_inside")
                if has_storage:
                    storage = args.pop()
                    self.assertTrue(0 <= storage < 2**64)
                self.assertTrue(all(type(x) is int and 1 <= x <= MAX for x in args))
                if name == "layout_inside":
                    rows, active, pitch = args
                    last = (rows - 1) * pitch + active - 1
                    self.assertIs(answer, last < storage)
                    continue
                if name in ("layout_last_safe", "layout_boundary"):
                    pitch, bits, *candidate = args
                    self.assertIn(bits, (32, 64))
                    if name == "layout_last_safe":
                        self.assertFalse(candidate)
                        self.assertIs(type(answer), int)
                        self.assertLess((pitch * answer).bit_length(), bits)
                        self.assertGreaterEqual(
                            (pitch * (answer + 1)).bit_length(), bits
                        )
                    else:
                        (first,) = candidate
                        self.assertIs(
                            answer,
                            (pitch * (first - 1)).bit_length()
                            < bits
                            <= (pitch * first).bit_length(),
                        )
                    continue
                self.assertIn(name, ("layout_first", "layout_kind"))
                rows, stride, pitch, bits = args
                self.assertIn(bits, (32, 64))
                row = first_error(rows, stride, pitch, bits)
                self.assertIs(type(answer), int)
                if name == "layout_first":
                    self.assertEqual(answer, row)
                    continue
                self.assertGreaterEqual(storage, (rows - 1) * stride + 1)
                if not row:
                    kind = 0
                elif (row * pitch).bit_length() >= bits:
                    kind = 3
                else:
                    kind = 2 if row * pitch >= storage else 1
                self.assertEqual(answer, kind)
                check = check_layout(
                    rows=rows,
                    cols=1,
                    stride=stride,
                    kernel_stride=pitch,
                    bits=bits,
                    storage=storage,
                )
                self.assertEqual(
                    check.kind, ("ok", "layout", "bounds", "overflow")[kind]
                )
                self.assertEqual(check.row, row or None)
        self.assertEqual(
            {key[0] for key in seen},
            {
                "layout_first",
                "layout_kind",
                "layout_inside",
                "layout_last_safe",
                "layout_boundary",
            },
        )

    def test_driver_decisions_and_row_witness_are_all_required(self):
        data = dict(rows=2, cols=2, stride=2, kernel_stride=4, storage=5)
        # Row one starts inside storage. Its second element falls outside.
        commands = (
            "layout_inside 2 2 2 5 layout_inside 2 2 4 5 "
            "layout_last_safe 4 32 layout_first 2 2 4 32 layout_kind 2 2 4 32 5 "
            "layout_boundary 4 32 536870912 slot 1 2 0 slot 1 4 0 2 2 2 4 32"
        ).split()
        answers = [
            "true",
            "false",
            "536870911",
            "1",
            "1",
            "true",
            "2",
            "4",
            "false true 4 2 0",
        ]
        with patch("subprocess.run") as run, patch("builtins.print"):
            run.return_value.stdout = "\n".join(answers)
            compare(BINARY, "partial", data, "layout")
            self.assertEqual(run.call_args.args[0], [BINARY, *commands])
            for index in range(len(answers)):
                bad = answers.copy()
                bad[index] = "0"
                run.return_value.stdout = "\n".join(bad)
                with (
                    self.subTest(index=index),
                    self.assertRaisesRegex(ValueError, "partial"),
                ):
                    compare(BINARY, "partial", data)
            for bad in (answers[1:], [*answers, "true"]):
                run.return_value.stdout = "\n".join(bad)
                with self.assertRaisesRegex(ValueError, "decisions"):
                    compare(BINARY, "partial", data)

    def test_single_row_with_unreachable_overflow(self):
        data = dict(rows=1, cols=1, stride=MAX, kernel_stride=1, bits=64)
        with patch("subprocess.run") as run, patch("builtins.print"):
            run.return_value.stdout = "true\ntrue\n9223372036854775807\n0\n0\ntrue\n"
            compare(BINARY, "one", data, "ok")
            argv = run.call_args.args[0]
            self.assertNotIn("layout_boundary", argv)
            self.assertEqual(
                argv[-11:-5], ["layout_kind", "1", str(MAX), "1", "64", "1"]
            )
            self.assertEqual(argv[-5:], ["layout_inside", "1", "1", "1", str(2**63)])

    def test_failure_at_signed_64_boundary(self):
        rows = 2147483650
        data = dict(rows=rows, cols=1, stride=MAX, kernel_stride=MAX, bits=64)
        with patch("subprocess.run") as run, patch("builtins.print"):
            product = 2147483649 * MAX
            run.return_value.stdout = (
                f"true\ntrue\n2147483648\n2147483649\n3\ntrue\n{product}\n{product}\n"
                f"true false {product} {MAX} {MAX - 1}\n"
            )
            compare(BINARY, "wide", data, "overflow")
            argv = run.call_args.args[0]
            i = argv.index("layout_boundary")
            self.assertEqual(argv[i + 1 : i + 4], [str(MAX), "64", "2147483649"])

    def test_refuse_unsupported_sizes_and_inconsistent_labels(self):
        data = dict(rows=1, cols=1, stride=1, kernel_stride=1)
        with patch("subprocess.run") as run:
            for field in ("rows", "stride", "kernel_stride", "storage"):
                value = 2**64 if field == "storage" else 2**32
                with (
                    self.subTest(field=field),
                    self.assertRaisesRegex(ValueError, "u32"),
                ):
                    compare(BINARY, field, data | {field: value})
            with self.assertRaisesRegex(ValueError, "fixture"):
                compare(BINARY, "bad", data, "layout")
            run.assert_not_called()
