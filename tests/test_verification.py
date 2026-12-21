"""The single-command entry point cannot fall back to Python-only replay."""

import json
import os
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from triton_guard import check_proof, prove_trace, verify_trace
from triton_guard.cli import main
from triton_guard.tools import Toolchain

TRACE = Path(__file__).resolve().parents[1] / "examples" / "tickets.jsonl"


class TestVerification(unittest.TestCase):
    def test_strict_preflight(self):
        with patch(
            "triton_guard.verification.verified_tools",
            side_effect=ValueError("missing"),
        ) as auto:
            for kwargs in [
                dict(antt="/unused"),
                dict(rattle="/unused"),
                dict(require_coverage=True),
                dict(antt="local", rattle="local"),
            ]:
                with self.assertRaises(ValueError):
                    verify_trace(TRACE, model="tickets", **kwargs)
            auto.assert_not_called()
            with (
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as exc,
            ):
                main(["verify-trace", str(TRACE), "--model", "tickets"])
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("tools install", err.getvalue())
            auto.assert_called_once()

    def test_checker_failure_is_a_nonzero_exit(self):
        pair = Toolchain(Path(__file__).resolve(), Path(__file__).resolve())
        with (
            patch(
                "triton_guard.verification.verified_tools",
                return_value=nullcontext(pair),
            ),
            patch("triton_guard.proof_suite._check_antt", return_value=(False, 2)),
            patch("triton_guard.proof_suite._invoke", return_value=(0, "true")),
            redirect_stdout(StringIO()) as out,
        ):
            self.assertEqual(
                main(["verify-trace", str(TRACE), "--model", "tickets", "--json"]), 1
            )
        result = json.loads(out.getvalue())
        self.assertFalse(result["ok"] or result["full_check"])
        self.assertEqual(result["rattle"], "failed")

    def test_migrate_old_certificate(self):
        with tempfile.TemporaryDirectory() as folder:
            proof = Path(folder) / "proof"
            prove_trace(TRACE, proof, model="tickets")
            path = proof / "manifest.json"
            data = json.loads(path.read_bytes())
            self.assertEqual(data["schema"], 3)
            data["schema"] = 2
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Run prove"):
                check_proof(proof, against=TRACE, model="tickets")

    @unittest.skipUnless(
        os.environ.get("ANTT_BIN") and os.environ.get("RATTLE_BIN"),
        "requires both proof tools",
    )
    def test_verified_pair_and_retained_proof(self):
        pair = Toolchain(Path(os.environ["ANTT_BIN"]), Path(os.environ["RATTLE_BIN"]))
        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "triton_guard.verification.verified_tools",
                return_value=nullcontext(pair),
            ),
        ):
            proof = Path(folder) / "proof"
            result = verify_trace(TRACE, model="tickets", out=proof)
            self.assertTrue(result.ok and result.full_check, str(result))
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(
                    main(
                        [
                            "check-proof",
                            str(proof),
                            "--against",
                            str(TRACE),
                            "--require-formal",
                            "--json",
                        ]
                    ),
                    0,
                )
            self.assertEqual(json.loads(out.getvalue()), result.as_dict())
            with self.assertRaises(ValueError):
                verify_trace(TRACE, model="tickets", out=proof)
