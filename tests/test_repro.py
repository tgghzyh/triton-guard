import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from triton_guard import minimize, read_events
from triton_guard.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TestReproducer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "cpu replay"

    def run_bundle(self, folder, success=True):
        # The recipient has no site packages and no source checkout in PYTHONPATH.
        result = subprocess.run(
            [sys.executable, "-B", "-S", str(folder / "test_repro.py")],
            cwd=self.folder,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0 if success else 1, result.stderr)
        return result.stdout + result.stderr

    def write(self, events):
        path = self.folder / "input.jsonl"
        path.write_text("".join(json.dumps(e) + "\n" for e in events), "utf-8")
        return path

    def test_batch_coordinates_and_passing_control(self):
        info = minimize(EXAMPLES / "vllm-trace.jsonl", self.out)
        self.assertEqual(info["rows_before"], 4)
        self.assertEqual(info["rows_after"], 1)
        self.assertEqual(info["original"]["slot_index"], 3)
        self.assertEqual(info["reduced"]["slot_index"], 0)
        self.assertEqual(info["reduced"]["request"], "r1")
        self.assertEqual(info["reduced"]["expected"], 12)
        self.assertIn("got 16", self.run_bundle(self.out))
        path = self.out / "trace.jsonl"
        (batch,) = read_events(path)
        self.assertEqual(batch["requests"], ["r1"])
        batch["slot_mapping"] = [12]
        path.write_text(json.dumps(batch), "utf-8")
        self.assertIn("AssertionError", self.run_bundle(self.out, success=False))

    def test_both_owners_survive(self):
        batch = dict(
            version=1,
            step=4,
            requests=["r0", "r1", "r2"],
            block_table=[[0], [1], [1]],
            lengths=[1, 1, 1],
            prefix_lengths=[0, 0, 0],
            block_size=4,
            num_blocks=3,
            slot_mapping=[0, 4, 4],
        )
        for kind in ("duplicate", "prefix"):
            if kind == "prefix":
                batch.update(prefix_lengths=[0, 0, 1], slot_mapping=[0, 4])
            out = self.folder / kind
            info = minimize(self.write([batch]), out)
            self.assertEqual(info["reduced"]["kind"], kind)
            self.assertEqual(info["rows_after"], 2)
            self.assertEqual(
                next(read_events(out / "trace.jsonl"))["requests"], ["r1", "r2"]
            )
            self.assertEqual(
                info["original"]["other_request"], info["reduced"]["other_request"]
            )

    def test_demo_is_deterministic_and_retains_old_owner(self):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(["minimize", "--out", str(self.out), "--json"]), 0)
        info = json.loads(stdout.getvalue())
        self.assertTrue(info["demo"])
        self.assertEqual((info["events_before"], info["events_after"]), (6, 4))
        events = list(read_events(self.out / "trace.jsonl"))
        self.assertEqual(
            [e["op"] for e in events], ["alloc", "release", "alloc", "write"]
        )
        self.assertEqual(events[0]["generation"], 1)
        self.assertIn("STALE_WRITE", self.run_bundle(self.out))
        second = self.folder / "other"
        self.assertEqual(minimize(None, second), info)
        for file in self.out.rglob("*"):
            if file.is_file():
                self.assertEqual(
                    file.read_bytes(),
                    (second / file.relative_to(self.out)).read_bytes(),
                )
        self.assertIn("Apache License", (self.out / "LICENSE").read_text("utf-8"))

    def test_detached_producer(self):
        events = list(read_events(EXAMPLES / "lifetime.jsonl"))
        events[0:1] = [
            dict(step=0, op="alloc", block=4, request="r0", generation=1),
            dict(
                step=0,
                op="detach",
                block=4,
                request="r0",
                generation=1,
                target=5,
                target_generation=1,
            ),
        ]
        info = minimize(self.write(events), self.out)
        self.assertEqual(info["events_after"], 5)
        self.assertEqual(list(read_events(self.out / "trace.jsonl"))[1]["op"], "detach")

    def test_rollback_drops_unrelated_rounds_and_tail(self):
        events = list(read_events(EXAMPLES / "rollback.jsonl"))
        noise = [e | dict(row=0, request="r10", step=1) for e in events[:2]]
        tail = [e | dict(row=2, request="r3", step=8) for e in events[:2]]
        info = minimize(self.write(noise + events + tail), self.out)
        self.assertEqual(info["original"], info["reduced"])
        self.assertEqual(list(read_events(self.out / "trace.jsonl")), events)
        self.assertIn("STALE_SOURCE", self.run_bundle(self.out))

    def test_many_unrelated_paired_events_within_budget(self):
        for label, count in [("rollback", 5), ("lifetime", 4)]:
            events = list(read_events(EXAMPLES / f"{label}.jsonl"))
            if label == "lifetime":
                pair = [events[0] | {"block": 200}, events[2] | {"block": 200}]
            else:
                pair = [e | {"row": 200} for e in events[:2]]
            noise = [
                dict(e, step=0, generation=i, request="r9")
                for i in range(5000)
                for e in pair
            ]
            report = minimize(
                self.write(noise + events), self.folder / label, budget=32
            )
            self.assertFalse(report["limit_reached"])
            self.assertEqual(report["events_after"], count)
            self.assertEqual(report["reduced"], report["original"])

    def test_limit_is_explicit_and_output_verified(self):
        info = minimize(None, self.out, budget=1)
        self.assertTrue(info["limit_reached"])
        self.assertEqual(info["trials"], 1)
        self.assertEqual(info["original"], info["reduced"])
        with self.assertRaises(ValueError):
            minimize(None, self.folder / "invalid", budget=0)

    def test_invalid_clean_incomplete_or_mixed_input_leaves_no_bundle(self):
        events = list(read_events(EXAMPLES / "rollback.jsonl"))
        cases = [
            [],
            events[:1],
            events[:2],
            [dict(step=0, op="gap")],
            events + [events[-1] | {"prompt": "do not publish"}],
            events + [dict(step=5, op="gap")],
            [events[0] | {"request": "real-user-id"}] + events[1:],
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                minimize(self.write(case), self.out)
            self.assertFalse(self.out.exists())

    def test_stdin_and_no_overwrite(self):
        data = (EXAMPLES / "trace.jsonl").read_text("utf-8")
        with (
            patch("sys.stdin", io.StringIO(data)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["minimize", "-", "--out", str(self.out)]), 0)
        report = json.loads((self.out / "report.json").read_text("utf-8"))
        self.assertEqual((report["rows_before"], report["rows_after"]), (5, 1))
        with self.assertRaises(FileExistsError):
            minimize(None, self.out)
        self.assertEqual(
            json.loads((self.out / "report.json").read_text("utf-8")), report
        )
