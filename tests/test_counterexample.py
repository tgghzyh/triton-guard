"""Counterexample discovery, localization and independent bundle replay."""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from triton_guard.counterexample import (
    _html,
    counterexample,
    register_counterexample,
    run_counterexample,
)
from triton_guard.proof_suite import check_proof, prove_trace
from triton_guard.trace import read_events

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
PLANS = EX / "plans"
GPU = ROOT / "docs/results/cuda-history"


def changed(before, after):
    if isinstance(before, dict):
        if before.keys() != after.keys():
            raise AssertionError("event schema changed")
        return sum(changed(v, after[k]) for k, v in before.items())
    if isinstance(before, list):
        return sum(changed(x, y) for x, y in zip(before, after, strict=True))
    return int(before != after or type(before) is not type(after))


class CounterexampleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "view"

    def write(self, name, rows):
        path = self.root / name
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return path

    def test_single_scalar_edits_on_real_and_bundled_histories(self):
        for model, original, plan, kind, line in (
            (
                "prefix",
                GPU / "vllm-clean.jsonl",
                PLANS / "prefix-clean.jsonl",
                "page_changed",
                4,
            ),
            (
                "ownership",
                GPU / "cow-clean.jsonl",
                PLANS / "cow.jsonl",
                "copy_mismatch",
                5,
            ),
            (
                "speculation",
                GPU / "sglang-source-8.jsonl",
                PLANS / "sglang.jsonl",
                "stale_source",
                5,
            ),
            (
                "scatter",
                EX / "scatter.jsonl",
                PLANS / "scatter.jsonl",
                "value_mismatch",
                1,
            ),
            ("tickets", EX / "tickets.jsonl", None, "wrong_ticket_generation", 4),
        ):
            with self.subTest(model=model):
                out = self.root / model
                opts = dict(model=model, coverage=plan)
                report = counterexample(original, out=out, **opts)
                self.assertEqual(report, counterexample(original, check=out, **opts))
                self.assertEqual(report, json.loads((out / "report.json").read_bytes()))
                self.assertEqual(report["mode"], "generated")
                self.assertEqual(report["original"]["kind"], "ok")
                self.assertTrue(report["witness"]["ok"])
                self.assertFalse(report["full_check"])
                self.assertEqual(report["finding"]["kind"], kind)
                self.assertEqual(report["finding"]["line"], line)
                if line == 1:
                    self.assertEqual(report["finding"]["related_lines"], [])
                else:
                    self.assertTrue(report["finding"]["related_lines"])
                self.assertEqual(
                    report["original"]["coverage_sha256"],
                    report["witness"]["coverage_sha256"],
                )
                self.assertEqual(
                    original.read_bytes(), (out / "source.jsonl").read_bytes()
                )
                rows = list(read_events(original))
                trial = list(read_events(out / "trace.jsonl"))
                self.assertEqual(changed(rows, trial), 1)
                self.assertEqual(report["edit"]["line"], line)
                self.assertEqual(changed(rows[line - 1], trial[line - 1]), 1)
                self.assertTrue(
                    check_proof(
                        out / "proof", against=out / "trace.jsonl", expect=kind, **opts
                    ).ok
                )
                self.assertFalse(
                    check_proof(out / "proof", against=original, expect=kind, **opts).ok
                )

    def test_scatter_edits_retain_the_external_plan(self):
        original = EX / "scatter.jsonl"
        for kind in (
            "wrong_address",
            "missing_write",
            "unexpected_write",
            "untouched_changed",
            "state_mismatch",
        ):
            with self.subTest(kind=kind):
                opts = dict(
                    model="scatter", coverage=PLANS / "scatter.jsonl", kind=kind
                )
                out = self.root / kind
                report = counterexample(original, out=out, **opts)
                self.assertEqual(report, counterexample(original, check=out, **opts))
                self.assertEqual(report["witness"]["kind"], kind)
                self.assertEqual(
                    report["edit"]["line"], 2 if kind == "state_mismatch" else 1
                )
                self.assertIn("KV scatter", (out / "index.html").read_text("utf-8"))

    def test_existing_findings_identify_the_correct_line(self):
        for name, model, path, kind, line, related in (
            (
                "overwrite",
                "prefix",
                GPU / "vllm-negative.jsonl",
                "prefix_overwrite",
                4,
                [1, 2],
            ),
            (
                "detach",
                "ownership",
                GPU / "cow-short.jsonl",
                "copy_mismatch",
                5,
                [1, 3, 4],
            ),
            (
                "stale",
                "speculation",
                GPU / "sglang-source-7.jsonl",
                "stale_source",
                5,
                [1, 3, 4],
            ),
            (
                "release",
                "tickets",
                EX / "tickets-reuse.jsonl",
                "pending_write",
                3,
                [1, 2],
            ),
            (
                "dupe",
                "tickets",
                EX / "tickets-duplicate.jsonl",
                "duplicate_complete",
                4,
                [1, 2, 3],
            ),
        ):
            with self.subTest(name=name):
                out = self.root / name
                r = counterexample(path, model=model, out=out)
                self.assertEqual(r["mode"], "observed")
                self.assertEqual(r["search"]["trials"], 0)
                self.assertIsNone(r["edit"])
                self.assertEqual(r["finding"]["line"], line)
                self.assertEqual(r["finding"]["related_lines"], related)
                self.assertEqual(r["finding"]["kind"], kind)
                self.assertEqual(path.read_bytes(), (out / "trace.jsonl").read_bytes())
                self.assertFalse((out / "source-proof").exists())
        rows = [dict(r, step=0) for r in read_events(EX / "tickets-duplicate.jsonl")]
        path = self.write("tie.jsonl", [*rows, *rows[1:]])
        r = counterexample(path, model="tickets", out=self.out)
        self.assertEqual((r["finding"]["line"], r["finding"]["step"]), (4, 0))
        self.assertEqual(
            len(list(read_events(self.out / "trace.jsonl"))), len(rows) + len(rows[1:])
        )

    def test_short_decode_localizes_the_following_resume(self):
        template = next(read_events(EX / "prefix-model.jsonl"))
        path = self.write(
            "decode.jsonl",
            [
                dict(
                    template,
                    step=i,
                    prefix_lengths=[i],
                    lengths=[i + 1],
                    slot_mapping=[12 + i],
                )
                for i in range(3)
            ],
        )
        result = counterexample(path, model="prefix", out=self.out)
        self.assertEqual(result["edit"]["field"], "requests")
        self.assertEqual(result["edit"]["line"], 2)
        self.assertEqual(result["finding"]["kind"], "prefix_length")
        self.assertEqual(result["finding"]["line"], 3)
        self.assertEqual(result["finding"]["related_lines"], [1])

    def test_targeted_search_and_limits(self):
        for model, path, kinds in (
            (
                "speculation",
                EX / "speculation-model.jsonl",
                (
                    "slot",
                    "rolled_back",
                    "wrong_row",
                    "padding",
                    "future_source",
                    "path",
                    "node",
                    "wrong_request",
                ),
            ),
            (
                "tickets",
                EX / "tickets.jsonl",
                ("wrong_ticket_block", "wrong_ticket_owner", "complete_after_cancel"),
            ),
            (
                "ownership",
                EX / "ownership-model.jsonl",
                ("source_changed", "stale_write", "not_holder"),
            ),
        ):
            for kind in kinds:
                with self.subTest(kind=kind):
                    r = counterexample(
                        path, model=model, kind=kind, out=self.root / kind
                    )
                    self.assertEqual(r["finding"]["kind"], kind)
                    self.assertEqual(r["search"]["target"], kind)
        r = counterexample(
            EX / "speculation-model.jsonl",
            model="speculation",
            kind="padding",
            budget=1,
            out=self.out,
        )
        self.assertEqual(r["mode"], "no_match")
        self.assertEqual(r["search"]["stop"], "budget")
        self.assertEqual(r["search"]["trials"], 1)
        self.assertFalse((self.out / "proof").exists())
        self.assertFalse((self.out / "trace.jsonl").exists())
        self.assertTrue((self.out / "source-proof" / "manifest.json").is_file())

    def test_independent_schedule_cannot_be_changed_to_fit(self):
        path = EX / "tickets.jsonl"
        plan = self.write("schedule.jsonl", list(read_events(path)))
        r = counterexample(path, model="tickets", out=self.out, coverage=plan)
        self.assertEqual(r["mode"], "no_match")
        self.assertEqual(r["search"]["trials"], 0)
        self.assertEqual(r["search"]["stop"], "exhausted")
        self.assertEqual(plan.read_bytes(), (self.out / "coverage.jsonl").read_bytes())
        rows = list(read_events(plan))
        rows[-1]["ticket"] = 42
        self.write("schedule.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "coverage"):
            counterexample(path, model="tickets", coverage=plan, check=self.out)
        with self.assertRaisesRegex(ValueError, "independent"):
            counterexample(
                path,
                model="tickets",
                coverage=self.out / "coverage.jsonl",
                check=self.out,
            )
        with self.assertRaisesRegex(ValueError, "separate"):
            counterexample(path, model="tickets", coverage=path, out=self.root / "bad")

    def test_tampering_is_detected_including_html_and_unrelated_tail(self):
        original = EX / "speculation-model.jsonl"
        opts = dict(model="speculation", coverage=PLANS / "sglang.jsonl")
        counterexample(original, out=self.out, **opts)
        for name in (
            "trace.jsonl",
            "source.jsonl",
            "index.html",
            "report.json",
            "coverage.jsonl",
            "proof/manifest.json",
            "source-proof/manifest.json",
            "proof/part-000/src/Lib.antt",
        ):
            path = self.out / name
            before = path.read_bytes()
            path.write_bytes(b"!" + before[1:])
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "changed"):
                counterexample(original, check=self.out, **opts)
            path.write_bytes(before)
        with self.assertRaisesRegex(ValueError, "independent"):
            counterexample(self.out / "source.jsonl", check=self.out, **opts)
        (self.out / "extra.js").write_text("extra", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differ"):
            counterexample(original, check=self.out, **opts)

    def test_html_contains_no_executable_input(self):
        path = EX / "tickets.jsonl"
        r = counterexample(path, out=self.out, model="tickets")
        payload = '</code><script>alert("test")</script><img onerror="bad">'
        r["finding"]["detail"] = payload
        r["edit"]["before"] = payload
        rows = list(read_events(path))
        rows[r["finding"]["line"] - 1]["request"] = payload
        text = _html(r, rows)
        self.assertNotIn("<script", text)
        self.assertNotIn("<img", text)
        self.assertIn("&lt;script&gt;", text)
        self.assertIn("default-src 'none'", text)
        self.assertIn("Python replay only", text)
        self.assertNotIn("http://", text)
        self.assertNotIn("https://", text)

    def test_formal_mode_cannot_accept_skipped_tools(self):
        def fake(recording, *, model, out, expect, **kw):
            prove_trace(recording, out, model=model)
            return check_proof(out, against=recording, model=model, expect=expect)

        path = EX / "tickets.jsonl"
        with patch(
            "triton_guard.counterexample.verify_trace", side_effect=fake
        ) as verify:
            with self.assertRaisesRegex(ValueError, "check failed"):
                counterexample(path, model="tickets", out=self.out, require_formal=True)
            verify.assert_called_once()
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "both"):
            counterexample(path, model="tickets", out=self.out, antt="a")

    def test_reject_incomplete_unexpected_and_existing_output(self):
        path = EX / "tickets.jsonl"
        missing = self.write("open.jsonl", list(read_events(path))[:2])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            counterexample(missing, model="tickets", out=self.out)
        with self.assertRaisesRegex(ValueError, "original first"):
            counterexample(
                EX / "tickets-reuse.jsonl",
                model="tickets",
                kind="duplicate_ticket",
                out=self.out,
            )
        for options in (
            {"budget": 0},
            {"budget": 129},
            {"budget": True},
            {"require_coverage": True},
            {"kind": "ok"},
        ):
            with self.assertRaises(ValueError):
                counterexample(path, model="tickets", out=self.out, **options)
        self.assertFalse(self.out.exists())
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, "new output"):
            counterexample(path, model="tickets", out=self.out)

    def test_cli_registration_and_recheck(self):
        parser = argparse.ArgumentParser()
        register_counterexample(parser.add_subparsers())
        base = [
            "counterexample",
            str(EX / "speculation-model.jsonl"),
            "--model",
            "speculation",
            "--json",
        ]
        for command in ("--out", "--check"):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(
                    run_counterexample(
                        parser.parse_args([*base, command, str(self.out)])
                    ),
                    0,
                )
            self.assertEqual(json.loads(output.getvalue())["mode"], "generated")
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = run_counterexample(
                parser.parse_args(
                    [
                        *base,
                        "--kind",
                        "path",
                        "--budget",
                        "1",
                        "--out",
                        str(self.root / "limit"),
                    ]
                )
            )
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(output.getvalue())["found"])
