import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from triton_guard.cli import main


class TestCLI(unittest.TestCase):
    def run_cli(self, *args, stdin=""):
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

    def test_corpus(self):
        status, out, err = self.run_cli("demo", "--json")
        self.assertEqual((status, err), (0, ""))
        records = json.loads(out)
        self.assertEqual(len(records), 7)
        self.assertEqual(len({r["id"] for r in records}), 7)
        for r in records:
            with self.subTest(case=r["id"]):
                self.assertRegex(r["commit"], r"^[0-9a-f]{40}$")
                self.assertTrue(r["passed"])
                self.assertTrue(r["observed_after"]["ok"])
                self.assertEqual(r["observed_before"]["kind"], r["expected"])
                self.assertTrue(r["observed_before"]["all_in_bounds"])
        self.assertEqual(
            [
                r["observed_before"]["row"]
                for r in records
                if r["expected"] == "overflow"
            ],
            [820, 7768, 256],
        )

    def test_paged_and_speculative_streams(self):
        for command, good, bad, kind in [
            (
                "paged",
                dict(
                    block_table=[[3]],
                    lengths=[1],
                    block_size=8,
                    num_blocks=4,
                    slot_mapping=[24],
                ),
                dict(slot_mapping=[16]),
                "slot",
            ),
            (
                "speculative",
                dict(
                    parents=[[-1, 0, 0]],
                    accepted=[[0, 2]],
                    capacity=4,
                    committed_slots=[2],
                ),
                dict(committed_slots=[3]),
                "padding",
            ),
        ]:
            with self.subTest(command=command):
                self.assertEqual(
                    self.run_cli(command, "-", stdin=json.dumps(good))[0], 0
                )
                content = "\n".join(json.dumps(row) for row in [good, good | bad])
                status, out, err = self.run_cli(command, "-", stdin=content)
                self.assertEqual((status, err), (1, ""))
                rows = [json.loads(line) for line in out.splitlines()]
                self.assertEqual([r["kind"] for r in rows], ["ok", kind])
                self.assertEqual(self.run_cli(command, "-", stdin="{}")[0], 2)

    def test_demo(self):
        status, text, _ = self.run_cli("demo", "sglang-51164")
        self.assertEqual(status, 0)
        self.assertIn("expected element 128, got 64", text)
        self.assertIn("1/1", text)
        self.assertEqual(self.run_cli("demo", "typo")[0], 2)

    def test_perf_gate(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        args = [
            "perf",
            str(examples / "perf-before.json"),
            str(examples / "perf-after.json"),
        ]
        status, text, err = self.run_cli(*args, "--json")
        self.assertEqual((status, err), (1, ""))
        decision = json.loads(text)
        self.assertFalse(decision["ok"])
        self.assertEqual(sum(m["regressed"] for m in decision["metrics"]), 1)
        self.assertEqual(self.run_cli(*args, "--max-regression-pct", "10")[0], 0)
        self.assertEqual(self.run_cli(*args, "--max-regression-pct", "nan")[0], 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('{"a":1,"a":2}', encoding="utf-8")
            status, _, err = self.run_cli("perf", str(path), args[2])
            self.assertEqual(status, 2)
            self.assertIn("duplicate field", err)

    def test_replay_and_lifetime(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        for command, path, kind in [
            ("replay", "vllm-trace.jsonl", "slot"),
            ("lifetime", "lifetime.jsonl", "stale_write"),
        ]:
            status, out, err = self.run_cli(command, str(examples / path), "--json")
            self.assertEqual((status, err), (1, ""))
            self.assertEqual(json.loads(out)["kind"], kind)
        status, out, _ = self.run_cli(
            "lifetime", "-", "--json", stdin='{"step":1,"op":"gap"}'
        )
        self.assertEqual((status, json.loads(out)["kind"]), (2, "incomplete"))

    def test_check(self):
        base = [
            "check",
            "--rows",
            "2",
            "--cols",
            "4",
            "--stride",
            "8",
            "--kernel-stride",
        ]
        self.assertEqual(self.run_cli(*base, "8")[0], 0)
        status, out, _ = self.run_cli(*base, "4", "--json")
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(out)["kind"], "layout")
        self.assertEqual(self.run_cli(*base, "0")[0], 2)

    def test_batch_retains_bad_status(self):
        case = dict(name="steps", rows=2, cols=4, stride=8, kernel_stride=4)
        data = json.dumps(case) + "\n" + json.dumps(case | {"kernel_stride": 8})
        status, out, err = self.run_cli("batch", "-", stdin=data)
        self.assertEqual((status, err), (1, ""))
        first, second = map(json.loads, out.splitlines())
        self.assertEqual((first["name"], first["kind"]), ("steps", "layout"))
        self.assertEqual((second["line"], second["ok"]), (2, True))

    def test_batch_rejects_malformed_input(self):
        status, _, err = self.run_cli("batch", "-", stdin='{"rows":1,"rows":2}')
        self.assertEqual(status, 2)
        self.assertIn("duplicate field", err)
        for data in ["", "{}", "[]", "null", ' {"name": 2}', "oops"]:
            with self.subTest(data=data):
                status, _, err = self.run_cli("batch", "-", stdin=data)
                self.assertEqual(status, 2)
                self.assertIn("error", err)
