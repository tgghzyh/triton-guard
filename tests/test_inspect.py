import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from triton_guard.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def records(name):
    return [
        json.loads(line) for line in (EXAMPLES / name).read_text("utf-8").splitlines()
    ]


class TestInspect(unittest.TestCase):
    def invoke(self, *args, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            patch("sys.stdin", io.StringIO(stdin)),
        ):
            try:
                status = main(list(args))
            except SystemExit as exc:
                status = exc.code
        return status, out.getvalue(), err.getvalue()

    def inspect(self, events, expected_status):
        data = "\n".join(json.dumps(event) for event in events)
        status, out, err = self.invoke("inspect", "-", "--json", stdin=data)
        self.assertEqual((status, err), (expected_status, ""))
        return json.loads(out)

    def test_summary_and_checker_agreement(self):
        for filename, command, kind, requests, hint in [
            ("vllm-trace.jsonl", "replay", "slot", 2, "request order"),
            ("lifetime.jsonl", "lifetime", "stale_write", 2, "queued write"),
            ("rollback.jsonl", "rollback", "stale_source", 1, "old snapshot"),
        ]:
            with self.subTest(command=command):
                path = str(EXAMPLES / filename)
                status, output, err = self.invoke("inspect", path, "--json")
                self.assertEqual((status, err), (1, ""))
                report = json.loads(output)
                self.assertEqual(report["kind"], kind)
                self.assertEqual(report.pop("command"), command)
                self.assertIn(hint, report.pop("hint"))
                summary = report.pop("summary")
                events = records(filename)
                self.assertEqual(summary["requests"], requests)
                self.assertEqual(summary["records"], len(events))
                self.assertEqual(summary["first_step"], events[0]["step"])
                self.assertEqual(summary["last_step"], events[-1]["step"])
                status, output, err = self.invoke(command, path, "--json")
                self.assertEqual((status, err), (1, ""))
                self.assertEqual(report, json.loads(output))

    def test_readable_output(self):
        status, out, err = self.invoke("inspect", str(EXAMPLES / "vllm-trace.jsonl"))
        self.assertEqual((status, err), (1, ""))
        self.assertIn("steps 0..1", out)
        self.assertIn("rows 4  write slots 8  8 blocks x 4 slots", out)
        self.assertIn("expected slot 12, got 16", out)
        self.assertIn("request order", out)

    def test_clean_streams(self):
        for name, lines, command in [
            ("vllm-trace.jsonl", 1, "replay"),
            ("lifetime.jsonl", 5, "lifetime"),
            ("rollback.jsonl", 2, "rollback"),
        ]:
            with self.subTest(command=command):
                report = self.inspect(records(name)[:lines], 0)
                self.assertTrue(report["ok"])
                self.assertEqual(report["command"], command)

    def test_incomplete_evidence(self):
        gap = self.inspect([dict(op="gap", step=50)], 2)
        self.assertEqual(gap["kind"], "incomplete")
        self.assertEqual(gap["summary"]["requests"], 0)
        self.assertEqual(gap["summary"]["operations"], {"gap": 1})
        events = records("rollback.jsonl")
        for partial, hint in [
            (events[-1:], "verify"),
            (events[:1], "resolve"),
            (events[:-1], "copy"),
            (events[:-1] + [dict(events[-1], source_generation=None)], "producer tag"),
        ]:
            with self.subTest(hint=hint):
                report = self.inspect(partial, 2)
                self.assertEqual(report["kind"], "incomplete")
                self.assertIn(hint, report["hint"])

    def test_summary_includes_tail_without_changing_first_finding(self):
        events = records("rollback.jsonl")
        events.append(dict(events[0], row=7, request="r9", step=9))
        report = self.inspect(events, 1)
        self.assertEqual(report["step"], 5)
        self.assertEqual(
            report["summary"],
            dict(
                records=6,
                requests=2,
                first_step=4,
                last_step=9,
                capacity=8,
                operations=dict(verify=3, resolve=2, copy=1),
            ),
        )

    def test_duplicate_across_requests_and_varying_geometry(self):
        batch = dict(
            version=1,
            step=3,
            requests=["r5", "r8"],
            block_table=[[0], [0]],
            lengths=[1, 1],
            prefix_lengths=[0, 0],
            block_size=4,
            num_blocks=2,
            slot_mapping=[0, 0],
        )
        report = self.inspect([batch, dict(batch, step=8, num_blocks=3)], 1)
        self.assertEqual(report["kind"], "duplicate")
        self.assertEqual(report["other_request"], "r5")
        self.assertIn("r5", report["hint"])
        self.assertIsNone(report["summary"]["num_blocks"])
        self.assertEqual(report["summary"]["block_size"], 4)

    def test_invalid_streams_never_produce_partial_results(self):
        trace = (EXAMPLES / "rollback.jsonl").read_text("utf-8").strip()
        for payload, reason in [
            ("", "empty trace"),
            ("null", "line 1"),
            ('{"op":"gap","step":0,"step":1}', "duplicate field"),
            ("{}", "line 1"),
            (trace + "\n" + '{"step":7,"op":"gap"}', "line 6"),
            (trace + "\n" + '{"request":"private-id"}', "line 6"),
            (trace + "\n" + "[", "line 6"),
        ]:
            with self.subTest(payload=payload):
                status, out, err = self.invoke("inspect", "-", "--json", stdin=payload)
                self.assertEqual((status, out), (2, ""))
                self.assertIn(reason, err)
                self.assertNotIn("private-id", err)

    def test_independent_records_suggest_the_right_command(self):
        for command, name in [
            ("batch", "views"),
            ("paged", "paged"),
            ("speculative", "speculative"),
        ]:
            with self.subTest(command=command):
                status, out, err = self.invoke(
                    "inspect", str(EXAMPLES / (name + ".jsonl"))
                )
                self.assertEqual((status, out), (2, ""))
                self.assertIn(f"triton-guard {command}", err)
