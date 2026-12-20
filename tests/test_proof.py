"""Exercise the trust boundary between a recorded example and proof tools."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from triton_guard import export_proof, minimize, verify_proof
from triton_guard.cli import main
from triton_guard.kv_proof import kv_witness
from triton_guard.trace import read_events

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "examples"
PREFIX_SUMMARY = "src/Lib.antt: 20 declaration(s) admitted, 0 rejected, 0 with holes"
CASES = (
    ("prefix-overwrite", "prefix_overwrite", "kv_overlap : 0 < 2"),
    ("page-changed", "page_changed", "kv_old : Equal (2 * 4 + 0) 8"),
    ("lifetime", "stale_write", "state_stale : 1 < 2"),
    ("rollback", "stale_source", "state_stale : 7 < 8"),
)


class ProofTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.bundle = self.root / "case"
        self.proof = self.root / "proof"

    def generate(self):
        minimize(None, self.bundle, continuity=True)
        export_proof(self.bundle, self.proof)

    def test_build_all_four_and_verify_without_tools(self):
        for name, kind, goal in CASES:
            with self.subTest(case=name):
                base = self.root / name
                base.mkdir()
                minimize(
                    SAMPLES / f"{name}.jsonl",
                    base / "case",
                    continuity=kind in {"prefix_overwrite", "page_changed"},
                )
                proof = base / "proof"
                self.assertEqual(export_proof(base / "case", proof), kind)
                self.assertIn(goal, (proof / "src/Lib.antt").read_text(encoding="utf8"))
                self.assertFalse((proof / "test_repro.py").exists())
                with patch("subprocess.run", side_effect=AssertionError):
                    check = verify_proof(proof)
                self.assertTrue(check.ok)
                self.assertEqual(check.binding, "matched")
                self.assertEqual(check.original, "not_run")
                self.assertEqual(
                    verify_proof(proof, against=SAMPLES / f"{name}.jsonl").original,
                    "matched",
                )
                self.assertEqual(check.antt, "not_run")
                self.assertFalse(check.full_check)
                self.assertEqual(check.rattle, "not_run")

    def test_wrong_slot_is_not_a_witness(self):
        self.generate()
        evidence = json.loads((self.proof / "evidence.json").read_text())
        events = list(read_events(self.proof / "trace.jsonl"))
        finding = evidence["finding"]
        self.assertEqual(kv_witness(events, finding), evidence["witness"])
        for key, wrong in (
            ("previous_step", 1),
            ("write_step", 2),
            ("other_request", "r4"),
            ("slot", 10),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                kv_witness(events, dict(finding, **{key: wrong}))
        for page, slot in ((2, 10), (3, 12)):
            events[1].update(block_table=[[page]], slot_mapping=[slot])
            with self.assertRaises(ValueError):
                kv_witness(events, finding)

    def test_valid_substitution_changes_binding(self):
        self.generate()
        # Pool geometry is absent from the original diagnostic.
        trace = self.proof / "trace.jsonl"
        records = [dict(r, num_blocks=10) for r in read_events(trace)]
        trace.write_text("".join(json.dumps(r) + "\n" for r in records))
        self.assertEqual(verify_proof(self.proof).binding, "changed")

    def test_independent_recording_must_reduce_to_the_same_rows(self):
        self.generate()
        alt = self.root / "other.jsonl"
        records = list(read_events(self.proof / "trace.jsonl"))
        for record in records:
            record["num_blocks"] += 1
        alt.write_text("".join(json.dumps(e) + "\n" for e in records))
        with patch("subprocess.run", side_effect=AssertionError):
            check = verify_proof(self.proof, against=alt, antt=sys.executable)
        self.assertFalse(check.ok)
        self.assertEqual(check.original, "changed")

    def test_original_is_a_distinct_recording(self):
        minimize(SAMPLES / "rollback.jsonl", self.bundle)
        export_proof(self.bundle, self.proof)
        trace = self.proof / "trace.jsonl"
        with self.assertRaisesRegex(ValueError, "separate original recording"):
            verify_proof(self.proof, against=trace)
        self.assertTrue(verify_proof(self.proof, against=SAMPLES / "rollback.jsonl").ok)

    def test_demo_must_match_the_builtin_events(self):
        original = SAMPLES / "rollback.jsonl"
        minimize(original, self.bundle)
        report = self.bundle / "report.json"
        report.write_text(json.dumps(dict(json.loads(report.read_text()), demo=True)))
        export_proof(self.bundle, self.proof)
        with patch("subprocess.run", side_effect=AssertionError):
            check = verify_proof(self.proof, against=original, antt=sys.executable)
        self.assertFalse(check.ok)
        self.assertEqual(check.original, "changed")

    def test_recording_includes_events_removed_by_reduction(self):
        original = SAMPLES / "lifetime.jsonl"
        records = list(read_events(original))
        records[1]["block"] = 999  # An unrelated allocation removed by reduction.
        other = self.root / "other.jsonl"
        other.write_text("".join(json.dumps(r) + "\n" for r in records))
        minimize(original, self.bundle)
        export_proof(self.bundle, self.proof)
        self.assertFalse(verify_proof(self.proof, against=other).ok)
        formatted = self.root / "formatted.jsonl"
        formatted.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in read_events(original))
        )
        self.assertTrue(verify_proof(self.proof, against=formatted).ok)
        demo = self.root / "demo"
        minimize(None, demo)
        export_proof(demo, self.root / "demo-proof")
        self.assertFalse(verify_proof(self.root / "demo-proof", against=other).ok)

    def test_legacy_replay_cannot_claim_a_full_recording_check(self):
        original = SAMPLES / "lifetime.jsonl"
        minimize(original, self.bundle)
        report = self.bundle / "report.json"
        data = json.loads(report.read_text())
        del data["recording_sha256"]
        report.write_text(json.dumps(data))
        export_proof(self.bundle, self.proof)
        self.assertTrue(verify_proof(self.proof).ok)
        with self.assertRaisesRegex(ValueError, "rerun minimize"):
            verify_proof(self.proof, against=original)
        data["recording_sha256"] = "0" * 63
        report.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "recording digest"):
            export_proof(self.bundle, self.root / "invalid")

    def test_never_run_received_sources(self):
        self.generate()
        with patch("subprocess.run", side_effect=AssertionError):
            for name in ("src/Lib.antt", "antt-project.json", "evidence.json"):
                path = self.proof / name
                raw = path.read_bytes()
                path.write_bytes(raw + b"\n")
                check = verify_proof(
                    self.proof, antt=sys.executable, rattle=sys.executable
                )
                self.assertFalse(check.ok)
                self.assertIn(name, check.detail)
                path.write_bytes(raw)

    def test_regenerate_in_private_directory(self):
        self.generate()
        (self.proof / "src/Extra.antt").write_text("ignored")
        seen = []

        def invoke(args, **kwargs):
            work = kwargs["cwd"]
            self.assertNotEqual(work, self.proof)
            self.assertEqual([f.name for f in (work / "src").iterdir()], ["Lib.antt"])
            seen.append(args[1:])
            out = {
                "check --no-cache src/Lib.antt": PREFIX_SUMMARY
                + '; native code enabled (nat: "native-extensions" in the project file):'
                + " it answered in the checks of 38 of the kernel item(s) this session admitted",
                "slot 2 4 0": "8",
                "page 2 2 4 0": "true",
                "page 2 3 4 0": "false",
                "overlap 4 0 1 2": "true",
                "overlap 4 0 1 0": "false",
                "conflict 4 0 1 2 2 2 2 0 1 0 1 2": "true",
                "conflict 4 0 1 2 2 2 2 0 0 0 1 2": "false",
            }
            return subprocess.CompletedProcess(args, 0, stdout=out[" ".join(args[1:])])

        with patch("subprocess.run", side_effect=invoke):
            check = verify_proof(
                self.proof,
                antt=sys.executable,
                rattle=sys.executable,
                against=SAMPLES / "prefix-overwrite.jsonl",
            )
        self.assertTrue(check.ok)
        self.assertEqual((check.antt, check.rattle), ("passed", "passed"))
        self.assertTrue(check.full_check)
        self.assertIn(
            ["conflict", "4", "0", "1", "2", "2", "2", "2", "0", "1", "0", "1", "2"],
            seen,
        )
        self.assertIn(["overlap", "4", "0", "1", "2"], seen)
        self.assertIn(["slot", "2", "4", "0"], seen)
        self.assertIn(["page", "2", "2", "4", "0"], seen)
        self.assertEqual(len(seen), 8)

    def test_boolean_replay_cannot_succeed_on_constant_results(self):
        outputs = {
            "slot 2 4 0": "8",
            "slot 1 8 2": "10",
            "generation 7 8": "false",
            "generation 8 8": "true",
        }
        for name, command, constant in [
            ("prefix-overwrite", "page", "true"),
            ("page-changed", "page", "false"),
            ("lifetime", "generation", "false"),
            ("rollback", "copy", "false"),
        ]:
            with self.subTest(case=name):
                base = self.root / name
                base.mkdir()
                minimize(
                    SAMPLES / f"{name}.jsonl",
                    base / "case",
                    continuity=command == "page",
                )
                export_proof(base / "case", base / "proof")

                def invoke(args, command=command, constant=constant, **kwargs):
                    output = (
                        constant if args[1] == command else outputs[" ".join(args[1:])]
                    )
                    return subprocess.CompletedProcess(args, 0, stdout=output)

                with patch("subprocess.run", side_effect=invoke):
                    check = verify_proof(base / "proof", rattle=sys.executable)
                self.assertFalse(check.ok)
                self.assertIn(f"Rattle {command}", check.detail)

    def test_requested_tools_must_pass(self):
        self.generate()
        for code, raw in [
            (0, ""),
            (1, PREFIX_SUMMARY),
            (0, PREFIX_SUMMARY.replace("20 declaration", "19 declaration")),
            (0, PREFIX_SUMMARY.replace("0 with holes", "1 with holes")),
            (0, PREFIX_SUMMARY.replace("0 rejected", "1 rejected")),
            (0, PREFIX_SUMMARY + "\n" + PREFIX_SUMMARY),
            (
                0,
                PREFIX_SUMMARY
                + "\n7 declaration(s) admitted, 1 rejected, 1 with holes",
            ),
        ]:
            with patch(
                "subprocess.run",
                return_value=subprocess.CompletedProcess([], code, raw),
            ):
                check = verify_proof(
                    self.proof, antt=sys.executable, rattle=sys.executable
                )
                self.assertFalse(check.ok)
                self.assertEqual((check.antt, check.rattle), ("failed", "failed"))
        with self.assertRaises(ValueError):
            verify_proof(self.proof, antt="relative")
        with patch(
            "subprocess.run", side_effect=subprocess.TimeoutExpired("antt", 120)
        ):
            with self.assertRaisesRegex(ValueError, "timed out"):
                verify_proof(self.proof, antt=sys.executable)

    def test_reject_unsupported_reports_and_existing_paths(self):
        minimize(SAMPLES / "vllm-trace.jsonl", self.bundle)
        with self.assertRaisesRegex(ValueError, "no proof template"):
            export_proof(self.bundle, self.proof)
        self.assertFalse(self.proof.exists())
        with self.assertRaises(ValueError):
            export_proof(self.bundle, self.bundle)

    def test_cli_demo(self):
        def cmd(*args):
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                code = main(list(map(str, args)))
            return code, out.getvalue()

        self.assertEqual(cmd("minimize", "--continuity", "--out", self.bundle)[0], 0)
        self.assertEqual(
            cmd("certify", "--bundle", self.bundle, "--out", self.proof)[0], 0
        )
        code, raw = cmd("verify-proof", self.proof, "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(raw)["antt"], "not_run")
        with self.assertRaises(SystemExit) as missing:
            cmd("verify-proof", self.proof, "--require-formal")
        self.assertEqual(missing.exception.code, 2)
        (self.proof / "evidence.json").write_text("{}")
        self.assertEqual(cmd("verify-proof", self.proof)[0], 1)
        with self.assertRaises(SystemExit) as exc:
            cmd(
                "certify",
                "--bundle",
                self.bundle,
                "extra",
                "--out",
                self.root / "other",
            )
        self.assertEqual(exc.exception.code, 2)

    @unittest.skipUnless(os.getenv("ANTT_BIN"), "optional AnTT proof checker")
    def test_actual_proof_tools(self):
        self.generate()
        check = verify_proof(
            self.proof, antt=os.environ["ANTT_BIN"], rattle=os.getenv("RATTLE_BIN")
        )
        self.assertTrue(check.ok, str(check))
        self.assertEqual(check.antt, "passed")
