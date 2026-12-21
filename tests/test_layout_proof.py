"""Verify the public single-view gate and its strict replay protocol."""

import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from triton_guard import check_layout, verify_layout
from triton_guard.cli import _cases, main

TOOL = Path(sys.executable).resolve()  # Existing path for the mocked process only.
PARTIAL = dict(rows=2, cols=2, stride=2, kernel_stride=4, storage=5)
CLI = "check --rows 2 --cols 2 --stride 2 --kernel-stride 4 --storage 5".split()
# The first eight lines exercise inside, last_safe, kind and first twice each.
CONTROL = "true\nfalse\n9223372036854775807\n0\n2\n3\n0\n2\n"
BOUNDARY = "true\nfalse\n"
SLOTS = "0\n9\n"
OUTPUT = CONTROL + BOUNDARY + SLOTS + "true\nfalse\ntrue\n536870911\n1\n1\ntrue\n2\n4\n"


class TestVerifyLayout(unittest.TestCase):
    def test_binds_both_offsets_and_every_diagnostic(self):
        with patch(
            "subprocess.run", return_value=subprocess.CompletedProcess([], 0, OUTPUT)
        ) as run:
            result = verify_layout(**PARTIAL, rattle=TOOL)
        self.assertEqual(result, check_layout(**PARTIAL))
        with self.assertRaisesRegex(ValueError, "LAYOUT"):
            result.require_ok()
        self.assertEqual(run.call_count, 1)
        self.assertFalse(run.call_args.kwargs["cwd"].exists())
        argv = run.call_args.args[0]
        expected = (
            "layout_inside 2 2 2 5 layout_inside 2 2 4 5 layout_inside 2 1 4 2147483648 "
            "layout_last_safe 4 32 layout_kind 2 2 4 32 5 layout_first 2 2 4 32 "
            "layout_boundary 4 32 536870912 slot 1 2 0 slot 1 4 0"
        ).split()
        self.assertEqual(argv[-len(expected) :], expected)

    def test_every_line_matters_even_on_successful_exit(self):
        lines = OUTPUT.splitlines()
        with patch("subprocess.run") as run:
            run.return_value.returncode = 0
            for i, answer in enumerate(lines):
                changed = lines.copy()
                changed[i] = {"true": "false", "false": "true", "0": "1"}.get(
                    answer, "0"
                )
                run.return_value.stdout = "\n".join(changed)
                with self.subTest(i=i), self.assertRaisesRegex(ValueError, "disagrees"):
                    verify_layout(**PARTIAL, rattle=TOOL)
            for output in (
                "",
                "true\n" * len(lines),
                OUTPUT + "\n",
                " " + OUTPUT,
                OUTPUT + "warning",
                OUTPUT[:-3],
                OUTPUT.replace("true", "True"),
            ):
                run.return_value.stdout = output
                with (
                    self.subTest(output=output),
                    self.assertRaisesRegex(ValueError, "disagrees"),
                ):
                    verify_layout(**PARTIAL, rattle=TOOL)
            run.return_value.returncode = 7
            run.return_value.stdout = OUTPUT
            with self.assertRaisesRegex(ValueError, "exit 7"):
                verify_layout(**PARTIAL, rattle=TOOL)
            run.side_effect = subprocess.TimeoutExpired("driver", 120)
            with self.assertRaisesRegex(ValueError, "timed out"):
                verify_layout(**PARTIAL, rattle=TOOL)

    def test_refuses_unsupported_inputs_before_replay(self):
        with patch("subprocess.run") as run:
            for update in [
                {"rows": 0},
                {"cols": 0},
                {"stride": 1},
                {"kernel_stride": 0},
                {"bits": 8},
                {"storage": 3},
                {"rows": 2**32},
                {"cols": 2**32},
                {"stride": 2**32},
                {"kernel_stride": 2**32},
                {"storage": 2**64},
            ]:
                with self.subTest(update=update), self.assertRaises(ValueError):
                    verify_layout(**(PARTIAL | update), rattle=TOOL)
            with self.assertRaises(TypeError):
                verify_layout(**(PARTIAL | {"rows": True}), rattle=TOOL)
            for path in ("relative", Path(__file__).resolve().parent):
                with self.assertRaisesRegex(ValueError, "absolute path"):
                    verify_layout(**PARTIAL, rattle=path)
            run.assert_not_called()

    def test_host_scalars_snapshotted_once(self):
        class Once:
            reads = 0

            def __index__(self):
                self.reads += 1
                return self.reads

        args = {
            key: Once()
            for key in ("rows", "cols", "stride", "kernel_stride", "storage")
        }
        output = CONTROL + "true\ntrue\ntrue\n9223372036854775807\n0\n0"
        with patch(
            "subprocess.run", return_value=subprocess.CompletedProcess([], 0, output)
        ) as run:
            self.assertTrue(verify_layout(**args, bits=64, rattle=str(TOOL)))
        self.assertTrue(all(v.reads == 1 for v in args.values()))
        self.assertNotIn("layout_boundary", run.call_args.args[0])

    def test_rejects_a_changed_python_report(self):
        result = check_layout(**PARTIAL)
        with patch(
            "subprocess.run", return_value=subprocess.CompletedProcess([], 0, OUTPUT)
        ):
            for update in [
                {"kind": "bounds"},
                {"expected": 4},
                {"actual": 2},
                {"col": 1},
                {"row": None},
                {"storage": 6},
                {"bits": 64},
                {"max_safe_rows": 0},
                {"product_fits": False},
                {"all_in_bounds": True},
                {"kind": "ok"},
            ]:
                with (
                    self.subTest(update=update),
                    patch(
                        "triton_guard.layout_proof.check_layout",
                        return_value=replace(result, **update),
                    ),
                    self.assertRaises(ValueError),
                ):
                    verify_layout(**PARTIAL, rattle=TOOL)

    def test_cli_opt_in_and_exit_codes(self):
        with patch("subprocess.run") as run:
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([*CLI, "--json"]), 1)
            self.assertEqual(
                json.loads(out.getvalue()), check_layout(**PARTIAL).as_dict()
            )
            run.assert_not_called()
            rattle = ["--rattle", str(TOOL)]
            run.return_value = subprocess.CompletedProcess([], 0, OUTPUT)
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([*CLI, "--json", *rattle]), 1)
            self.assertEqual(
                json.loads(out.getvalue()),
                check_layout(**PARTIAL).as_dict() | {"rattle": "passed"},
            )
            run.return_value.stdout = (
                CONTROL + "true\ntrue\ntrue\n4611686018427387903\n0\n0\n"
            )
            clean = (
                "check --rows 1 --cols 1 --stride 1 --kernel-stride 2 --bits 64".split()
            )
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([*clean, *rattle]), 0)
            self.assertIn("Rattle replay matched", out.getvalue())
            run.return_value.stdout = "true"
            with (
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit) as failed,
            ):
                main([*clean, "--json", *rattle])
            self.assertEqual(failed.exception.code, 2)
            self.assertEqual(out.getvalue(), "")
            self.assertIn("Rattle", err.getvalue())

    @unittest.skipUnless(os.getenv("RATTLE_BIN"), "compiled Rattle driver required")
    def test_compiled_driver(self):
        largest = 2**32 - 1
        views = [
            PARTIAL,
            PARTIAL | {"storage": 4},
            dict(rows=1, cols=1, stride=largest, kernel_stride=1, bits=64),
            dict(rows=2, cols=1, stride=1, kernel_stride=2**31),
            dict(
                rows=largest,
                cols=largest,
                stride=largest,
                kernel_stride=largest,
                storage=2**64 - 1,
                bits=64,
            ),
            dict(rows=largest, cols=1, stride=1, kernel_stride=2**31 + 1, bits=64),
        ]
        views.extend(case[stage] for case in _cases() for stage in ("before", "after"))
        for view in views:
            with self.subTest(view=view):
                self.assertEqual(
                    verify_layout(**view, rattle=os.environ["RATTLE_BIN"]),
                    check_layout(**view),
                )
