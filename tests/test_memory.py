"""Small access histories with independent range, ordering and producer oracles."""

import argparse
import hashlib
import io
import json
import os
import runpy
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from triton_guard import memory


def write(stream, start, *values, space=1):
    return dict(
        op="write",
        stream=stream,
        space=space,
        start=start,
        end=start + len(values),
        values=values,
    )


def read(stream, start, sources, *values, space=1):
    return dict(write(stream, start, *values, space=space), op="read", sources=sources)


def signal(stream, event=1):
    return dict(op="record", stream=stream, event=event)


def wait(stream, event=1):
    return dict(op="wait", stream=stream, event=event)


class MemoryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.trace = Path(tmp.name) / "history.jsonl"

    def verify(self, *events, **kwargs):
        data = "".join(
            json.dumps(dict(seq=i, **row)) + "\n" for i, row in enumerate(events)
        )
        self.trace.write_bytes(data.encode())
        return memory.check_memory(self.trace, **kwargs)

    def cli(self, *argv):
        parser = argparse.ArgumentParser()
        memory.register_memory(parser.add_subparsers())
        stream = io.StringIO()
        with redirect_stdout(stream):
            status = memory.run_memory(parser.parse_args(["memory", *argv, "--json"]))
        return status, json.loads(stream.getvalue())

    def test_builtin_read_segments_span_multiple_producers(self):
        status, report = self.cli("--example")
        self.assertEqual(status, 0)
        self.assertTrue(report["ok"])
        self.assertFalse(report["full_check"])
        self.assertEqual(
            (report["streams"], report["events"], report["sync_edges"]), (2, 9, 2)
        )
        self.assertEqual((report["pairs"], report["ordered_pairs"]), (10, 9))
        self.assertEqual(
            [
                (s["read"], s["start"], s["end"], s["producer"])
                for s in report["sources"]
            ],
            [(4, 0, 4, 0), (4, 4, 8, 1), (8, 0, 2, 0), (8, 2, 6, 5), (8, 6, 8, 1)],
        )

    def test_exhaustive_tiny_intervals_against_word_sets(self):
        ranges = list(combinations(range(4), 2))
        flags = list(product(("read", "write"), repeat=2))
        count = 0
        for (a, b), (c, d), (left, right), serial in product(
            ranges, ranges, flags, (False, True)
        ):
            first = dict(seq=0, op=left, stream=1, space=1, start=a, end=b)
            last = dict(
                seq=1, op=right, stream=1 if serial else 2, space=1, start=c, end=d
            )
            rows = [first, last]
            evidence = memory._Evidence()
            evidence.graph(rows)
            found = evidence.conflicts(rows)
            common = set(range(a, b)) & set(range(c, d))
            expected = bool(common) and not serial and "write" in (left, right)
            self.assertEqual(found is not None, expected, rows)
            self.assertEqual(evidence.calls[-1][0], "memory_race")
            self.assertIs(evidence.calls[-1][2], expected)
            if found:
                self.assertEqual(set(range(found["start"], found["end"])), common)
            count += 1
        self.assertEqual(count, 288)

    def test_log_order_and_equal_bits_cannot_serialize_threads(self):
        result = self.verify(write(11, 2, 9, 9), write(12, 3, 9, 9))
        self.assertFalse(result["ok"])
        self.assertFalse(result["reads_checked"])
        self.assertEqual(
            result["finding"],
            dict(
                kind="race", seq=1, other=0, space=1, start=3, end=4, streams=[11, 12]
            ),
        )
        status, bad = self.cli(str(self.trace))
        self.assertEqual((status, bad["kind"]), (1, "race"))
        status, ok = self.cli(str(self.trace), "--expect", "race")
        self.assertEqual((status, ok["kind"]), (0, "race"))
        self.assertTrue(
            self.verify(write(11, 2, 9, 9), write(12, 3, 9, 9, space=2))["ok"]
        )

    def test_record_is_a_snapshot_not_a_future_barrier(self):
        result = self.verify(
            write(1, 0, 1), signal(1), write(1, 0, 2), wait(2), read(2, 0, [0], 1)
        )
        self.assertEqual(result["kind"], "race")
        self.assertEqual((result["finding"]["other"], result["finding"]["seq"]), (2, 4))

    def test_transitive_handoff_and_wait_fanout(self):
        rows = (
            write(1, 0, 7),
            signal(1),
            wait(2),
            signal(2, 3),
            wait(3, 3),
            read(3, 0, [0], 7),
            wait(4),
            read(4, 0, [0], 7),
        )
        result = self.verify(*rows)
        self.assertTrue(result["ok"])
        self.assertEqual((result["pairs"], result["ordered_pairs"]), (3, 2))
        self.assertEqual([r["producer"] for r in result["sources"]], [0, 0])
        # Each consumer believes it sees 7, but one has no actual wait.
        self.assertEqual(self.verify(*rows[:4], *rows[5:])["kind"], "race")

    def test_first_unordered_pair_is_selected_by_second_endpoint(self):
        report = self.verify(
            write(1, 0, 0), write(2, 4, 0), write(3, 4, 0), write(4, 0, 0)
        )
        self.assertEqual((report["finding"]["other"], report["step"]), (1, 2))

    def test_thread_barrier_needs_both_release_acquire_edges(self):
        start = (write(1, 0, 70), write(2, 1, 80), signal(1), signal(2, 2))
        readers = (read(1, 0, [0, 1], 70, 80), read(2, 0, [0, 1], 70, 80))
        good = self.verify(*start, wait(1, 2), wait(2, 1), *readers)
        self.assertTrue(good["ok"])
        for missing in (wait(1, 2), wait(2, 1)):
            self.assertEqual(self.verify(*start, missing, *readers)["kind"], "race")

    def test_payload_and_source_are_separate_observations(self):
        setup = (write(1, 7, 123), write(1, 7, 123), signal(1), wait(2))
        for marker in (0, 2, 4, 2**32 - 1):
            report = self.verify(*setup, read(2, 7, [marker], 123), expect="stale_read")
            self.assertTrue(report["ok"])
            self.assertEqual(report["finding"]["producer"], 1)
        wrong = self.verify(*setup, read(2, 7, [1], 987654321))
        self.assertEqual(wrong["kind"], "value_mismatch")
        self.assertNotIn("987654321", json.dumps(wrong))

    def test_missing_writer_and_independent_address_space(self):
        gap = self.verify(
            write(1, 0, 0), write(1, 2, 2), read(1, 0, [0, 0, 1], 0, 0, 2)
        )
        self.assertEqual(gap["kind"], "uninitialized")
        self.assertEqual(gap["finding"]["address"], 1)
        other = self.verify(write(1, 0, 7), read(1, 0, [0], 7, space=2))
        self.assertEqual(other["kind"], "uninitialized")
        self.assertEqual(other["pairs"], 0)

    def test_reject_invalid_sync_even_in_faulty_tail(self):
        for tail in ((wait(1), signal(2)), (signal(1), signal(2)), (signal(3, 0),)):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                self.verify(write(1, 0, 0), write(2, 0, 0), *tail)
        with self.assertRaisesRegex(ValueError, "access"):
            self.verify(signal(1), wait(2))

    def test_strict_schema_ranges_and_limits(self):
        cases = (
            write(0, 0, 0),
            write(1, 0, 0, space=0),
            write(1, -1, 0),
            write(1, 0),
            write(1, 0, True),
            write(1, 0, 2**32),
            write(1, 2**32 - 1, 0),
            dict(write(1, 0, 1), op=[]),
            dict(write(1, 0, 1), payload="extra"),
            read(1, 0, [0.0], 1),
            read(1, 0, [], 0),
            dict(write(1, 0, 1), end=2),
            write(1, 0, *([0] * 8193)),
        )
        for i, row in enumerate(cases):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.verify(row)
        with self.assertRaises(ValueError):
            self.verify(*([write(1, 0, 1)] * 129))
        for data in (
            b"",
            b'{"seq":0,"seq":1}',
            memory._example().replace(b'"seq":1', b'"seq":0'),
            b"x" * (2**21 + 1),
        ):
            self.trace.write_bytes(data)
            with self.assertRaises(ValueError):
                memory.check_memory(self.trace)

    def test_pinning_cli_and_unpaired_tools(self):
        self.trace.write_bytes(memory._example())
        digest = hashlib.sha256(self.trace.read_bytes()).hexdigest()
        report = memory.check_memory(self.trace, sha256=digest)
        self.assertEqual(report["recording_sha256"], digest)
        self.trace.write_bytes(self.trace.read_bytes().replace(b"\n", b"\r\n"))
        with self.assertRaisesRegex(ValueError, "digest"):
            memory.check_memory(self.trace, sha256=digest)
        for args in ((), (str(self.trace), "--example")):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.cli(*args)
        with self.assertRaisesRegex(ValueError, "both"):
            memory.check_memory(antt=self.trace)

    def test_recheck_file_after_proof_tools(self):
        original = memory._replay

        def alter(*args):
            result = original(*args)
            self.trace.write_bytes(self.trace.read_bytes() + b" ")
            return result

        with (
            patch.object(memory, "_replay", alter),
            self.assertRaisesRegex(ValueError, "changed during replay"),
        ):
            self.verify(write(1, 0, 1))

    def test_capture_needs_explicit_isolated_device(self):
        probe = Path(__file__).resolve().parents[1] / "examples/capture_memory.py"
        capture = runpy.run_path(str(probe))["capture"]
        for devices in ("", "0,1", "-1", "1,"):
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=devices),
                self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"),
            ):
                capture(self.trace)
        self.assertFalse(self.trace.exists())

    @unittest.skipUnless(
        os.getenv("ANTT_BIN") and os.getenv("RATTLE_BIN"), "both proof tools required"
    )
    def test_formal_positive_and_negative_controls(self):
        tools = dict(
            antt=Path(os.environ["ANTT_BIN"]),
            rattle=Path(os.environ["RATTLE_BIN"]),
            require_formal=True,
        )
        results = (
            memory.check_memory(**tools),
            self.verify(write(1, 1, 2), write(2, 1, 2), expect="race", **tools),
            self.verify(
                write(1, 0, 1),
                write(1, 2, 3),
                read(1, 1, [0], 1),
                expect="uninitialized",
                **tools,
            ),
            self.verify(
                write(1, 0, 1), read(1, 0, [0], 2), expect="value_mismatch", **tools
            ),
            self.verify(
                write(1, 0, 3),
                write(1, 0, 3),
                read(1, 0, [0], 3),
                expect="stale_read",
                **tools,
            ),
        )
        for result in results:
            self.assertTrue(result["ok"] and result["full_check"], result)
            self.assertEqual((result["antt"], result["rattle"]), ("passed", "passed"))
