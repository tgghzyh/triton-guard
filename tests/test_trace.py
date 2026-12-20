import json
import tempfile
import unittest
from pathlib import Path

from triton_guard import TraceWriter, read_events, replay


class TestTrace(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "my trace.jsonl"
        self.batch = dict(
            request_ids=["alice-private", "bob-private"],
            block_table=[[5, 98765], [1, 23456]],
            lengths=[2, 1],
            prefix_lengths=[1, 0],
            block_size=4,
            num_blocks=6,
            slot_mapping=[21, 4],
        )

    def test_metadata_only_and_request_reordering(self):
        with TraceWriter(self.path) as trace:
            self.assertTrue(trace.capture(step=0, **self.batch).ok)
            result = trace.capture(
                step=4,
                **(
                    self.batch
                    | {
                        "request_ids": self.batch["request_ids"][::-1],
                        "slot_mapping": [21, 9],
                    }
                ),
            )
        raw = self.path.read_text("utf-8")
        for hidden in ("alice", "bob", "98765", "23456"):
            self.assertNotIn(hidden, raw)
        self.assertEqual(list(read_events(self.path))[1]["requests"], ["r1", "r0"])
        self.assertEqual(replay(read_events(self.path)), result)
        self.assertEqual((result.step, result.request, result.kind), (4, "r0", "slot"))
        with self.assertRaisesRegex(ValueError, "step 4"):
            result.require_ok()
        with self.assertRaises(FileExistsError), TraceWriter(self.path):
            pass
        self.assertEqual(self.path.read_text("utf-8"), raw)

    def test_failure_only_and_shared_prefix(self):
        with TraceWriter(self.path, failures_only=True) as trace:
            trace.capture(step=0, **self.batch)
            self.assertEqual(self.path.stat().st_size, 0)
            result = trace.capture(step=1, **(self.batch | {"slot_mapping": [21, 20]}))
        self.assertEqual(
            (result.kind, result.request, result.other_request), ("prefix", "r1", "r0")
        )
        self.assertEqual(replay(read_events(self.path)), result)

    def test_rejects_unordered_and_binary_inputs_before_recording(self):
        fields = (
            "request_ids",
            "lengths",
            "prefix_lengths",
            "block_table",
            "slot_mapping",
        )
        invalid = ("ab", b"ab", bytearray(b"ab"), memoryview(b"ab"), {1, 2}, {1: 2})
        with TraceWriter(self.path) as trace:
            for field in fields:
                for value in (*invalid, iter(self.batch[field])):
                    with self.subTest(field=field, value=type(value)):
                        with self.assertRaisesRegex(TypeError, field):
                            trace.capture(step=0, **(self.batch | {field: value}))
            for value in (*invalid, iter([5])):
                with self.subTest(row=type(value)):
                    with self.assertRaisesRegex(TypeError, "block_table"):
                        trace.capture(
                            step=0, **(self.batch | {"block_table": [[5], value]})
                        )
            with self.assertRaisesRegex(TypeError, "slot_mapping"):
                trace.capture(
                    step=0,
                    request_ids=["secret"],
                    lengths=[7],
                    prefix_lengths=[0],
                    block_size=1,
                    num_blocks=256,
                    block_table=[list(b"private")],
                    slot_mapping=b"private",
                )
            self.assertEqual(self.path.stat().st_size, 0)
            self.assertTrue(trace.capture(step=0, **self.batch).ok)

    def test_invalid_batch_does_not_reserve_aliases(self):
        with TraceWriter(self.path) as trace:
            trace.capture(step=0, **self.batch)
            other = dict(
                self.batch, request_ids=("ignored", "bob-private"), slot_mapping=[]
            )
            with self.assertRaises(ValueError):
                trace.capture(step=1, **other)
            good = dict(
                self.batch,
                request_ids=("third", "bob-private"),
                lengths=(2, 1),
                prefix_lengths=(1, 0),
                block_table=((5,), (1,)),
                slot_mapping=(21, 4),
            )
            self.assertTrue(trace.capture(step=1, **good).ok)
        records = list(read_events(self.path))
        self.assertEqual([r["requests"] for r in records], [["r0", "r1"], ["r2", "r1"]])

    def test_strict_format_and_tail(self):
        with TraceWriter(self.path) as trace:
            trace.capture(step=5, **self.batch)
            with self.assertRaises(ValueError):
                trace.capture(step=4, **self.batch)
        data = json.loads(self.path.read_text("utf-8"))
        self.assertTrue(replay([data]).ok)
        bad = data | {"slot_mapping": [21, 9]}
        for extra in (
            {"version": True},
            {"step": 1},
            {"requests": ["r0", "r0"]},
            {"requests": ["name", "r3"]},
            {"prompt": "private"},
            {"block_table": [[5, 123], [1]]},
            {"prefix_lengths": None},
        ):
            with (
                self.subTest(extra=extra),
                self.assertRaisesRegex(ValueError, "line 2"),
            ):
                replay([bad, data | {"step": 6} | extra])
        self.path.write_text('{"step":1, "step":2}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate field"):
            replay(read_events(self.path))
        with self.assertRaisesRegex(ValueError, "empty"):
            replay([])

    def test_replay_fixture(self):
        fixture = Path(__file__).resolve().parents[1] / "examples/trace.jsonl"
        report = replay(read_events(fixture))
        self.assertEqual(
            (report.kind, report.step, report.request), ("prefix", 8, "r2")
        )
        self.assertEqual(report.other_request, "r2")
        self.assertEqual(
            (report.result.token, report.result.expected, report.result.actual),
            (5, 21, 9),
        )
