"""Regressions for real failure reduction, independent replay and the offline view."""

import base64
import hashlib
import io
import json
import re
import unittest
from contextlib import redirect_stdout
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from triton_guard._diagnose_view import render
from triton_guard.cli import main
from triton_guard.diagnose import diagnose
from triton_guard.proof_suite import MODELS, check_proof
from triton_guard.trace import read_events

_ROOT = Path(__file__).resolve().parents[1]
_EX = _ROOT / "examples"
_GPU = _ROOT / "docs/results/scatter-gpu/triton-6-wrong-address"


class _Markup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.attributes = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes.extend(attrs)


class DiagnoseTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "report"

    def test_gpu_scatter_exact_projection_and_independent_recheck(self):
        source, plan = _GPU / "trace.jsonl", _GPU / "plan.jsonl"
        args = dict(model="scatter", coverage=plan, require_coverage=True)
        report = diagnose(source, **args, out=self.out)
        self.assertEqual(report["finding"]["kind"], "wrong_address")
        clues = report["finding"]["coordinates"]
        self.assertEqual(
            (clues["expected_address"], clues["observed_address"]), (24, 60)
        )
        self.assertEqual(report["search"]["lines"], [2])
        self.assertEqual(report["search"]["guarantee"], "minimum")
        self.assertFalse(report["full_check"])
        self.assertEqual(report["original"]["events"], 3)
        self.assertEqual(report["witness"]["events"], 1)
        for original, copy, projection in (
            (source, "source.jsonl", "trace.jsonl"),
            (plan, "coverage.jsonl", "projection.jsonl"),
        ):
            data = original.read_bytes()
            self.assertEqual((self.out / copy).read_bytes(), data)
            self.assertEqual(
                (self.out / projection).read_bytes(), data.splitlines(True)[1]
            )
        checked = check_proof(
            self.out / "proof",
            against=self.out / "trace.jsonl",
            model="scatter",
            coverage=self.out / "projection.jsonl",
            require_coverage=True,
            expect="wrong_address",
        )
        self.assertTrue(checked.ok, str(checked))
        self.assertEqual(diagnose(source, **args, check=self.out), report)
        with self.assertRaisesRegex(ValueError, "independent"):
            diagnose(self.out / "source.jsonl", **args, check=self.out)
        with self.assertRaisesRegex(ValueError, "independent"):
            diagnose(
                source,
                model="scatter",
                coverage=self.out / "coverage.jsonl",
                check=self.out,
            )

    def test_bad_schedule_after_first_failure_is_never_dropped(self):
        plan = self.root / "plan.jsonl"
        plan.write_bytes(
            b"".join((_GPU / "plan.jsonl").read_bytes().splitlines(True)[:2])
        )
        with self.assertRaisesRegex(ValueError, "coverage"):
            diagnose(_GPU / "trace.jsonl", model="scatter", coverage=plan, out=self.out)
        self.assertFalse(self.out.exists())

    def test_cross_launch_fault_requires_its_predecessor(self):
        rows = list(read_events(_GPU / "trace.jsonl"))
        rows[1]["before"][64] ^= 1
        trace = self.root / "input.jsonl"
        trace.write_bytes(b"\r\n".join(json.dumps(row).encode() for row in rows))
        report = diagnose(
            trace, model="scatter", coverage=_GPU / "plan.jsonl", out=self.out
        )
        self.assertEqual(report["finding"]["kind"], "state_mismatch")
        self.assertEqual(report["finding"]["related_lines"], [1])
        self.assertEqual(report["search"]["lines"], [1, 2])
        self.assertEqual((self.out / "trace.jsonl").read_bytes().count(b"\r\n"), 2)

    def test_prefix_preserves_contiguous_bridge_and_original_line_numbers(self):
        report = diagnose(_EX / "prefix-model-bad.jsonl", model="prefix", out=self.out)
        self.assertEqual(report["finding"]["related_lines"], [2, 3])
        self.assertEqual(report["search"]["lines"], [2, 3, 4, 5])
        self.assertEqual(
            [e["witness_line"] for e in report["timeline"]], [None, 1, 2, 3, 4]
        )
        self.assertEqual(report["timeline"][3]["role"], "kept")
        self.assertEqual(report["timeline"][4]["step"], 4)

    def test_equal_step_round_and_previous_producer(self):
        report = diagnose(
            _EX / "rollback.jsonl",
            model="speculation",
            out=self.out,
            coverage=_EX / "plans/sglang.jsonl",
        )
        self.assertEqual(report["finding"]["related_lines"], [1, 3, 4])
        self.assertEqual(report["finding"]["line"], 5)
        self.assertEqual(report["timeline"][0]["relation"], "Named producer")
        self.assertEqual(report["search"]["lines"], [1, 2, 3, 4, 5])
        path = diagnose(
            _EX / "speculation-model-path.jsonl",
            model="speculation",
            out=self.root / "path",
        )
        self.assertEqual(path["search"]["lines"], [1, 2])
        self.assertEqual(path["finding"]["kind"], "path")

    def test_repeated_callback_identity_despite_same_step_and_extra_events(self):
        source = self.root / "input.jsonl"
        entries = list(read_events(_EX / "tickets-duplicate.jsonl"))
        entries.insert(2, dict(entries[0], block=17))
        for event in entries:
            event["step"] = 7
            if "ticket" in event:
                event["ticket"] = 31337001
        source.write_bytes(b"\n".join(json.dumps(e).encode() for e in entries))
        report = diagnose(source, model="tickets", out=self.out)
        self.assertEqual(report["finding"]["kind"], "duplicate_complete")
        self.assertEqual(report["finding"]["line"], 5)
        self.assertEqual(report["search"]["lines"], [1, 2, 4, 5])
        self.assertFalse((self.out / "trace.jsonl").read_bytes().endswith(b"\n"))
        self.assertNotIn("31337001", json.dumps(report))

    def test_budget_does_not_claim_minimality(self):
        path = _EX / "ownership-model-fault.jsonl"
        limited = diagnose(path, model="ownership", out=self.root / "limited", budget=1)
        self.assertEqual(limited["search"]["guarantee"], "budget")
        self.assertEqual(limited["search"]["trials"], 1)
        self.assertTrue(limited["witness"]["ok"])
        exact = diagnose(path, model="ownership", out=self.out)
        self.assertEqual(exact["search"]["lines"], [1, 4, 5])
        self.assertEqual(exact["search"]["guarantee"], "minimum")
        self.assertEqual(exact["finding"]["coordinates"]["word_index"], 1)

    def test_long_trace_final_single_deletion_pass(self):
        rows = list(read_events(_EX / "ownership-model-fault.jsonl"))
        rows[1:3] = [dict(rows[0], block=n) for n in range(20, 32)]
        source = self.root / "trace.jsonl"
        source.write_bytes(b"\n".join(json.dumps(e).encode() for e in rows))
        report = diagnose(source, model="ownership", out=self.out)
        self.assertEqual(report["search"]["guarantee"], "one_minimal")
        self.assertEqual(report["search"]["lines"], [1, 14, 15])
        witness = list(read_events(self.out / "trace.jsonl"))
        for i in range(len(witness)):
            candidate = witness[:i] + witness[i + 1 :]
            self.assertNotEqual(MODELS["ownership"](candidate)["kind"], "copy_mismatch")

    def test_clean_incomplete_and_bad_invocations(self):
        for args, error in (
            (dict(budget=0), "budget"),
            (dict(budget=513), "budget"),
            (dict(budget=True), "budget"),
            (dict(require_coverage=True), "coverage"),
            (dict(coverage=_EX / "tickets.jsonl"), "separate"),
            (dict(antt="missing"), "both"),
            (dict(), "observed failure"),
        ):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, error):
                diagnose(_EX / "tickets.jsonl", model="tickets", out=self.out, **args)
        path = self.root / "short.jsonl"
        path.write_bytes((_EX / "tickets.jsonl").read_bytes().splitlines()[0])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            diagnose(path, model="tickets", out=self.out)
        with self.assertRaisesRegex(ValueError, "absolute path"):
            diagnose(
                _EX / "tickets-duplicate.jsonl",
                model="tickets",
                out=self.out,
                require_formal=True,
                antt="missing",
                rattle="missing",
            )
        self.assertFalse(self.out.exists())

    def test_tampered_bundle_is_rejected(self):
        source = _EX / "tickets-reuse.jsonl"
        report = diagnose(source, model="tickets", out=self.out)
        self.assertEqual(report["search"]["lines"], [1, 2, 3])
        self.assertEqual(report["timeline"][1]["relation"], "Outstanding write")
        with self.assertRaisesRegex(ValueError, "new output"):
            diagnose(source, model="tickets", out=self.out)
        for name in ("index.html", "report.json", "trace.jsonl", "proof/manifest.json"):
            file = self.out / name
            data = file.read_bytes()
            file.write_bytes(b"!" + data[1:])
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "changed"):
                diagnose(source, model="tickets", check=self.out)
            file.write_bytes(data)

    def test_public_report_excludes_aliases_payloads_and_paths(self):
        path = self.root / "private-file.jsonl"
        original = (_EX / "ownership-model-fault.jsonl").read_bytes()
        path.write_bytes(
            original.replace(b'"r1"', b'"r123456789"').replace(
                b"[41,0]", b"[41,3187318731]"
            )
        )
        args = [
            "diagnose",
            str(path),
            "--model",
            "ownership",
            "--out",
            str(self.out),
            "--json",
        ]
        stream = io.StringIO()
        with (
            redirect_stdout(stream),
            patch("shutil.copystat", side_effect=PermissionError),
        ):
            self.assertEqual(main(args), 0)
        report = json.loads(stream.getvalue())
        self.assertEqual(report, json.loads((self.out / "report.json").read_bytes()))
        page = (self.out / "index.html").read_text(encoding="utf-8")
        for secret in ("r123456789", "3187318731", "private-file"):
            self.assertNotIn(secret, page + stream.getvalue())
        self.assertEqual(path.read_bytes(), (self.out / "source.jsonl").read_bytes())

    def test_view_escapes_markup_and_authorizes_only_static_code(self):
        report = diagnose(
            _EX / "tickets-duplicate.jsonl", model="tickets", out=self.out
        )
        hostile = '</script><img src="https://invalid" onerror="alert(1)"><script>'
        report["timeline"][0]["description"] = hostile
        report["finding"]["summary"] = hostile
        page = render(report)
        parser = _Markup()
        parser.feed(page)
        self.assertEqual(parser.tags.count("script"), 1)
        self.assertNotIn("img", parser.tags)
        self.assertFalse(
            any(k.startswith("on") or k == "src" for k, _ in parser.attributes)
        )
        self.assertIn("default-src 'none'", page)
        self.assertNotIn("unsafe-inline", page)
        self.assertNotIn("innerHTML", page)
        self.assertIn('aria-live="polite"', page)
        for tag in ("style", "script"):
            body = re.search(f"<{tag}>(.*?)</{tag}>", page, re.S)[1].encode()
            digest = base64.b64encode(hashlib.sha256(body).digest()).decode()
            self.assertIn(f"{tag}-src 'sha256-{digest}'", page)
