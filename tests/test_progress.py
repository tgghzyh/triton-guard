"""Finite FIFO witnesses and an independent tiny-window service oracle."""

import argparse
import hashlib
import io
import json
import os
import unittest
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from itertools import combinations, permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from triton_guard import progress


def window(period, *ticks):
    return dict(
        period=period,
        events=[dict(arrivals=ids, selected=selected) for ids, selected in ticks],
    )


class ProgressTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "service.json"

    def verify(self, trace, **kwargs):
        self.path.write_bytes(json.dumps(trace).encode())
        return progress.check_progress(self.path, **kwargs)

    def cli(self, *flags):
        parser = argparse.ArgumentParser()
        progress.register_progress(parser.add_subparsers())
        args = parser.parse_args(["progress", *flags, "--json"])
        text = io.StringIO()
        with redirect_stdout(text):
            self.assertEqual(progress.run_progress(args), 0)
        return json.loads(text.getvalue())

    def test_example_and_pinned_cli(self):
        result = self.cli("--example")
        self.assertTrue(result["ok"])
        self.assertFalse(result["full_check"])
        self.assertEqual(
            (result["served"], result["peak_queue"], result["max_elapsed"]), (5, 3, 5)
        )
        self.assertEqual(
            result["services"][2],
            dict(id=34, arrival=2, selected=6, ahead=2, age=1, deadline=10, elapsed=5),
        )
        self.path.write_bytes(progress._example())
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual(self.cli(str(self.path), "--expected-sha256", digest), result)
        self.path.write_bytes(self.path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.cli(str(self.path), "--expected-sha256", digest)
        for flags in ((), (str(self.path), "--example")):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.cli(*flags)

    def test_boundary_tick_and_empty_queue_reset(self):
        trace = window(
            2,
            ([], 0),
            ([], 0),
            ([4], 0),
            ([3, 1], 4),
            ([], 0),
            ([], 3),
            ([], 0),
            ([], 1),
        )
        result = self.verify(trace)
        self.assertEqual(result["max_idle_streak"], 1)
        self.assertEqual(result["nonempty_idle_ticks"], 3)
        self.assertEqual(
            [
                (r["id"], r["age"], r["ahead"], r["deadline"], r["selected"] + 1)
                for r in result["services"]
            ],
            [(4, 0, 0, 4, 4), (3, 1, 1, 6, 6), (1, 1, 2, 8, 8)],
        )
        period_one = self.verify(window(1, ([3, 2], 3), ([], 2), ([], 0), ([1], 1)))
        self.assertEqual(period_one["max_idle_streak"], 0)

    def test_arrivals_do_not_restart_an_idle_streak(self):
        with self.assertRaisesRegex(ValueError, "tick 1.*idle"):
            self.verify(window(2, ([11], 0), ([9], 0), ([], 11), ([], 9)))
        with self.assertRaisesRegex(ValueError, "tick 0.*idle"):
            self.verify(window(1, ([1], 0), ([], 1)))

    def test_reject_reordering_repeated_ids_and_lost_tail(self):
        for trace, reason in (
            (window(3, ([9, 1], 1), ([], 9)), "FIFO"),
            (window(2, ([3], 3), ([], 3)), "empty queue"),
            (window(2, ([3, 3], 3), ([], 3)), "repeats"),
            (window(2, ([3], 3), ([3], 3)), "repeats"),
            (window(3, ([9, 1], 9), ([], 0)), "unserved"),
            (window(2, ([], 0), ([], 0)), "no service"),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                self.verify(trace)

    def test_strict_input_types_and_bounded_shape(self):
        invalid = [
            {},
            [],
            window(3),
            dict(window(2, ([1], 1)), extra=1),
            dict(period=1, events=[{"arrivals": [], "selected": 0, "extra": 0}]),
            dict(period=1, events=[None]),
            window(1, ("1", 1)),
            window(1, *[([], 0)] * 4097),
        ]
        for value in (True, None, "1", 1.0, -1, 2**32):
            invalid.extend(
                [
                    window(value, ([1], 1)),
                    window(2, ([value], 1)),
                    window(1, ([1], value)),
                ]
            )
        invalid.extend([window(0, ([1], 1)), window(1, ([0], 0))])
        for i, trace in enumerate(invalid):
            with self.subTest(index=i), self.assertRaises(ValueError):
                self.verify(trace)
        for raw in (
            b'{"period":2,"period":1,"events":[{"arrivals":[1],"selected":1}]}',
            b'{"period":1,"events":[{"arrivals":[1],"selected":1,"selected":1}]}',
            b" " * (2**20 + 1),
        ):
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                progress.check_progress(self.path)

    def test_360_service_orders_and_idle_patterns(self):
        # The first two services are available from tick 0. The third
        # arrives at tick 2, by which time at most two could have run.
        # Consequently every gap up to and including service 3 is busy.
        arrivals = [[17, 4], [], [8], [], [], []]
        tried = 0
        for period in (1, 2, 3):
            for times in combinations(range(6), 3):
                first, second, last = times
                lengths = (first + 1, second - first, last - second)
                for order in permutations((17, 4, 8)):
                    choices = dict(zip(times, order, strict=True))
                    events = [
                        dict(arrivals=ids, selected=choices.get(t, 0))
                        for t, ids in enumerate(arrivals)
                    ]
                    valid = order == (17, 4, 8) and max(lengths) <= period
                    with self.subTest(period=period, times=times, order=order):
                        if valid:
                            summary, _, _ = progress._reconstruct(period, events)
                            self.assertEqual(
                                [r["selected"] for r in summary["services"]],
                                list(times),
                            )
                            self.assertTrue(
                                all(
                                    r["selected"] < r["deadline"]
                                    for r in summary["services"]
                                )
                            )
                        else:
                            with self.assertRaises(ValueError):
                                progress._reconstruct(period, events)
                    tried += 1
        self.assertEqual(tried, 360)

    def test_long_window_never_traverses_pending_entries(self):
        class NoSweep(deque):
            def __iter__(self):
                raise AssertionError("unexpected pending queue scan")

        n = 4096
        events = [
            dict(arrivals=list(range(1, n + 1)) if i == 1 else [], selected=i)
            for i in range(1, n + 1)
        ]
        with patch.object(progress, "deque", NoSweep):
            result, calls, _ = progress._reconstruct(1, events)
        self.assertEqual(result["max_elapsed"], n)
        self.assertEqual(sum(c[0] == "queue_budget" for c in calls), n)
        self.assertEqual(sum(c[0] == "queue_head" for c in calls), n)
        self.assertLessEqual(len(calls), 4 * n)

    def test_wide_budget_and_tool_pairing(self):
        limit = 2**32 - 1
        trace = window(limit, ([limit, 2], limit), ([], 2))
        result = self.verify(trace)
        self.assertEqual(result["services"][1]["deadline"], 2 * limit)
        for tool in ("antt", "rattle"):
            with self.assertRaisesRegex(ValueError, "both"):
                self.verify(trace, **{tool: self.path})

    def test_no_input_change_during_replay(self):
        replay = progress._replay

        def alter(*args):
            result = replay(*args)
            self.path.write_bytes(self.path.read_bytes() + b" ")
            return result

        with (
            patch.object(progress, "_replay", alter),
            self.assertRaisesRegex(ValueError, "changed during"),
        ):
            self.verify(window(1, ([9], 9)))

    @unittest.skipUnless(
        os.getenv("ANTT_BIN") and os.getenv("RATTLE_BIN"), "both proof tools required"
    )
    def test_formal_checks_cover_idle_and_u64_deadlines(self):
        tools = dict(
            require_formal=True,
            antt=Path(os.environ["ANTT_BIN"]),
            rattle=Path(os.environ["RATTLE_BIN"]),
        )
        limit = 2**32 - 1
        results = (
            progress.check_progress(**tools),
            self.verify(window(limit, ([limit, 2], 0), ([], limit), ([], 2)), **tools),
        )
        for result in results:
            self.assertTrue(result["ok"] and result["full_check"])
            self.assertEqual((result["antt"], result["rattle"]), ("passed", "passed"))
