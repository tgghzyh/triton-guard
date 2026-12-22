"""Exercise the complete recording and the separation of verification from policy."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from triton_guard import check_proof, prove_trace
from triton_guard.cli import main
from triton_guard.proof_suite import _batches, _decision

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "examples"
CASES = (
    ("prefix", "prefix-model", "ok"),
    ("ownership", "ownership-model", "ok"),
    ("speculation", "speculation-model", "ok"),
    ("prefix", "prefix-model-bad", "prefix_overwrite"),
    ("prefix", "page-changed", "page_changed"),
    ("ownership", "ownership-model-fault", "copy_mismatch"),
    ("ownership", "lifetime", "stale_write"),
    ("speculation", "speculation-model-path", "path"),
    ("speculation", "rollback", "stale_source"),
    ("tickets", "tickets", "ok"),
    ("tickets", "tickets-reuse", "pending_write"),
    ("tickets", "tickets-duplicate", "duplicate_complete"),
)


class TraceSuiteTests(unittest.TestCase):
    def test_bundled_recordings(self):
        for sample, fixture in [
            ("prefix", "prefix-model"),
            ("ownership", "ownership-model"),
            ("speculation", "speculation-model"),
            ("spec-decode", "spec-decode"),
            ("copy-mismatch", "ownership-model-fault"),
            ("invalid-path", "speculation-model-path"),
            ("stale-source", "rollback"),
            ("tickets", "tickets"),
            ("pending-write", "tickets-reuse"),
            ("duplicate-complete", "tickets-duplicate"),
            ("prefix-overwrite", "prefix-model-bad"),
        ]:
            target = self.root / sample
            command = ["sample", sample, "--out", str(target)]
            with redirect_stdout(StringIO()):
                self.assertEqual(main(command), 0)
            self.assertEqual(
                target.read_bytes(), (SAMPLES / (fixture + ".jsonl")).read_bytes()
            )
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(command)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "case"
        self.recording = SAMPLES / "prefix-model.jsonl"

    def test_expected_failure_is_not_a_clean_trace(self):
        for model, name, expected in CASES:
            with self.subTest(name=name):
                original = SAMPLES / (name + ".jsonl")
                proof = self.root / name
                report = prove_trace(original, proof, model=model)
                self.assertEqual(report.kind, expected)
                self.assertGreater(min(report.decisions, report.claims), 0)
                result = check_proof(proof, against=original)
                self.assertIs(result.ok, expected == "ok")
                self.assertFalse(result.full_check)
                self.assertEqual(result.antt, result.rattle)
                self.assertEqual(result.antt, "not_run")
                self.assertTrue(
                    check_proof(
                        proof, against=original, model=model, expect=expected
                    ).ok
                )

    def test_no_approval_for_an_unobserved_history(self):
        one = self.root / "one.jsonl"
        for model, name in [
            ("prefix", "prefix-model"),
            ("ownership", "ownership-model"),
            ("speculation", "speculation-model"),
        ]:
            one.write_text(
                (SAMPLES / (name + ".jsonl")).read_text().splitlines()[0] + "\n"
            )
            with self.subTest(model=model), self.assertRaises(ValueError):
                prove_trace(one, self.out, model=model)
            self.assertFalse(self.out.exists())

    def test_manifest_is_rebuilt_even_without_tools(self):
        prove_trace(self.recording, self.out, model="prefix")
        with self.assertRaises(ValueError):
            prove_trace(self.recording, self.out, model="prefix")
        with patch("subprocess.run", side_effect=AssertionError):
            for name in [
                "manifest.json",
                "part-000/antt-project.json",
                "part-000/src/Lib.antt",
            ]:
                path = self.out / name
                saved = path.read_bytes()
                path.write_bytes(saved + b" ")
                result = check_proof(
                    self.out, against=self.recording, model="prefix", antt="/unused"
                )
                self.assertFalse(result.ok)
                self.assertEqual(result.binding, "changed")
                path.write_bytes(saved)
            manifest = self.out / "manifest.json"
            data = json.loads(manifest.read_bytes())
            data["calls"][0][1][0] += 1
            manifest.write_text(json.dumps(data))
            self.assertFalse(check_proof(self.out, against=self.recording).ok)

    def test_modified_original_cannot_borrow_another_certificate(self):
        prove_trace(self.recording, self.out, model="prefix")
        with patch("subprocess.run", side_effect=AssertionError):
            changed = check_proof(
                self.out, against=SAMPLES / "prefix-model-bad.jsonl", rattle="/unused"
            )
            self.assertFalse(changed.ok)
            self.assertEqual(changed.binding, "changed")
            with self.assertRaises(ValueError):
                check_proof(self.out, model="ownership", against=self.recording)

    def test_cli_defaults_and_missing_tools(self):
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(
                main(
                    [
                        "prove",
                        str(self.recording),
                        "--out",
                        str(self.out),
                        "--model",
                        "prefix",
                        "--json",
                    ]
                ),
                0,
            )
        self.assertGreater(json.loads(out.getvalue())["claims"], 0)
        command = [
            "check-proof",
            str(self.out),
            "--against",
            str(self.recording),
            "--json",
        ]
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main(command), 0)
            self.assertFalse(json.loads(out.getvalue())["full_check"])
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main([*command, "--expect", "prefix_overwrite"]), 1)
            self.assertFalse(json.loads(out.getvalue())["ok"])
        with (
            redirect_stderr(StringIO()) as err,
            self.assertRaises(SystemExit) as raised,
            patch(
                "triton_guard.verification.verified_tools",
                side_effect=ValueError("missing"),
            ),
        ):
            main([*command, "--require-formal"])
        self.assertEqual(raised.exception.code, 2)
        for hint in ("--require-formal", "tools install", "--antt", "--rattle"):
            self.assertIn(hint, err.getvalue())

    def test_strict_requires_each_implementation(self):
        prove_trace(self.recording, self.out, model="prefix")
        for kwargs in ({}, {"antt": "/tool"}, {"rattle": "/tool"}):
            with self.assertRaisesRegex(ValueError, "--require-formal"):
                check_proof(
                    self.out, against=self.recording, require_formal=True, **kwargs
                )

    def test_partial_batch_extra_output_or_failure_is_rejected(self):
        prove_trace(self.recording, self.out, model="prefix")
        for code, text in [
            (0, "true"),
            (0, "false"),
            (0, ""),
            (0, "true\nwarning"),
            (1, "true"),
        ]:
            with patch("triton_guard.proof_suite._invoke", return_value=(code, text)):
                result = check_proof(self.out, against=self.recording, rattle="/tool")
            self.assertEqual(result.rattle, "failed")
            self.assertFalse(result.ok)

    def test_cross_page_recording_checks_all_projects(self):
        src = ROOT / "docs/results/vllm-boundary/capture-0.jsonl"
        report = prove_trace(src, self.out, model="prefix")
        self.assertGreater(report.claims, 128)
        with patch(
            "triton_guard.proof_suite._check_antt", side_effect=[(True, 0), (False, 1)]
        ) as checker:
            result = check_proof(self.out, against=src, antt="/tool")
        self.assertFalse(result.ok)
        self.assertIn("part-001", result.error)
        self.assertEqual(checker.call_count, 2)
        self.assertTrue(
            all(
                not call.args[1].is_relative_to(self.out)
                for call in checker.call_args_list
            )
        )

    def test_fixed_width_calls_and_batch_boundaries(self):
        for args in ([-1, 2], [2**32, 1], [False, 0], [1]):
            with self.assertRaises(ValueError):
                _decision("generation", args, True)
        calls = [_decision("generation", [i, i], True) for i in range(600)]
        chunks = list(_batches(calls))
        self.assertGreater(len(chunks), 1)
        self.assertEqual(sum(len(answers) for _, answers in chunks), 602)
        self.assertEqual(chunks[0][1][:2], ["true", "false"])
        self.assertTrue(all(len(" ".join(args)) <= 6000 for args, _ in chunks))

    @unittest.skipUnless(
        os.getenv("ANTT_BIN") and os.getenv("RATTLE_BIN"), "both formal tools required"
    )
    def test_full_verification_of_clean_and_fault_cases(self):
        for model, name, expected in CASES:
            with self.subTest(name=name):
                original = SAMPLES / (name + ".jsonl")
                proof = self.root / name
                prove_trace(original, proof, model=model)
                result = check_proof(
                    proof,
                    against=original,
                    model=model,
                    expect=expected,
                    rattle=os.environ["RATTLE_BIN"],
                    antt=os.environ["ANTT_BIN"],
                    require_formal=True,
                )
                self.assertTrue(result.full_check and result.ok, result)
