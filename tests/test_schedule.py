"""Closed schedules and deliberate three-stream faults, independent of PyTorch."""

import hashlib
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from triton_guard import schedule

_OPS = (
    "start preempt resume finish alloc share read write issue complete release".split()
)
_KEYS = ("seq", "op", "request", "block", "generation", "peer", "ticket")
_FILES = ("plan.jsonl", "worker.jsonl", "observer.jsonl")

# Literal independent post-states, including two concurrent tickets completed
# in reverse order. The absent actor retains the first page through resume.
# seq, opcode, actor, page, generation, peer, ticket, phase, refs, pending.
_RUN = (
    (0, 0, 1, 0, 0, 0, 0, 1, 0, 0),
    (1, 0, 2, 0, 0, 0, 0, 1, 0, 0),
    (2, 4, 1, 1, 1, 0, 0, 1, 1, 0),
    (3, 7, 1, 1, 1, 0, 0, 1, 1, 0),
    (4, 5, 1, 1, 1, 2, 0, 1, 2, 0),
    (5, 1, 1, 0, 0, 0, 0, 2, 0, 0),
    (6, 4, 2, 2, 1, 0, 0, 1, 1, 0),
    (7, 8, 2, 2, 1, 0, 7, 1, 1, 1),
    (8, 6, 2, 1, 1, 0, 0, 1, 2, 0),
    (9, 9, 2, 2, 1, 0, 7, 1, 1, 0),
    (10, 2, 1, 0, 0, 0, 0, 1, 0, 0),
    (11, 6, 1, 1, 1, 0, 0, 1, 2, 0),
    (12, 10, 1, 1, 1, 0, 0, 1, 1, 0),
    (13, 10, 2, 1, 1, 0, 0, 1, 0, 0),
    (14, 4, 1, 1, 2, 0, 0, 1, 1, 0),
    (15, 8, 1, 1, 2, 0, 9, 1, 1, 1),
    (16, 8, 2, 2, 1, 0, 10, 1, 1, 1),
    (17, 9, 2, 2, 1, 0, 10, 1, 1, 0),
    (18, 9, 1, 1, 2, 0, 9, 1, 1, 0),
    (19, 10, 1, 1, 2, 0, 0, 1, 0, 0),
    (20, 10, 2, 2, 1, 0, 0, 1, 0, 0),
    (21, 3, 1, 0, 0, 0, 0, 3, 0, 0),
    (22, 3, 2, 0, 0, 0, 0, 3, 0, 0),
)


def _encode(values):
    return b"".join(
        (json.dumps(v, separators=(",", ":")) + "\n").encode("ascii") for v in values
    )


def _seal(data):
    return hashlib.sha256(data).hexdigest()


def _streams(rows):
    dispatches = []
    for seq, code, request, block, tag, peer, ticket, *_ in rows:
        dispatches.append(
            dict(
                seq=seq,
                op=_OPS[code],
                request=request,
                block=block,
                generation=tag,
                peer=peer,
                ticket=ticket,
            )
        )
    # The worker uses an independent JSON serialization. It agrees by
    # identity, while the plan is bound byte-for-byte.
    worker = [dict(reversed(record.items())) for record in dispatches]
    return _encode(dispatches), _encode(worker), _encode(rows)


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seal = self.save(_RUN)

    def save(self, rows):
        streams = _streams(rows)
        for name, data in zip(_FILES, streams, strict=True):
            (self.root / name).write_bytes(data)
        return _seal(streams[0])

    def check(self, **kwargs):
        return schedule.check_schedule(self.root, plan_sha256=self.seal, **kwargs)

    def reject(self, index, reason, **changes):
        # Mutate all copies and use the new seal to reach the transition
        # checks instead of succeeding with a trivial stream mismatch.
        fields = (*_KEYS, "phase", "refs", "pending")
        rows = list(_RUN)
        event = list(rows[index])
        for name, value in changes.items():
            event[fields.index(name)] = _OPS.index(value) if name == "op" else value
        rows[index] = tuple(event)
        seal = self.save(rows)
        with (
            self.subTest(index=index, changes=changes),
            self.assertRaisesRegex(ValueError, reason),
        ):
            schedule.check_schedule(self.root, plan_sha256=seal)

    def test_closed_preemption_reuse_and_reverse_completions(self):
        result = self.check()
        self.assertTrue(result["ok"])
        self.assertFalse(result["full_check"])
        self.assertEqual(result["coverage_sha256"], self.seal)
        self.assertEqual(result["events"], 23)
        self.assertEqual((result["requests"], result["peak_requests"]), (2, 2))
        self.assertEqual(
            (result["pages"], result["reuses"], result["completed"]), (2, 1, 3)
        )
        self.assertEqual(
            result["digests"],
            dict(zip(_FILES, map(_seal, _streams(_RUN)), strict=True)),
        )
        self.assertEqual(
            result["recording_sha256"],
            _seal(_streams(_RUN)[1] + b"\0" + _streams(_RUN)[2]),
        )
        self.assertEqual((result["antt"], result["rattle"]), ("not_run", "not_run"))
        self.assertEqual(
            result["consumptions"],
            [
                dict(
                    seq=seq,
                    request=actor,
                    block=1,
                    generation=1,
                    producer=3,
                    writer=1,
                    kind=kind,
                )
                for seq, actor, kind in (
                    (4, 1, "share"),
                    (8, 2, "read"),
                    (11, 1, "read"),
                )
            ],
        )

    def test_truncating_all_streams_still_requires_original_seal(self):
        # The short prefix is a valid closed run in its own right.
        extra = (
            (23, 0, 3, 0, 0, 0, 0, 1, 0, 0),
            (24, 4, 3, 3, 1, 0, 0, 1, 1, 0),
            (25, 10, 3, 3, 1, 0, 0, 1, 0, 0),
            (26, 3, 3, 0, 0, 0, 0, 3, 0, 0),
        )
        full = self.save(_RUN + extra)
        self.assertEqual(
            schedule.check_schedule(self.root, plan_sha256=full)["events"], 27
        )
        self.save(_RUN)
        with self.assertRaisesRegex(ValueError, "external seal"):
            schedule.check_schedule(self.root, plan_sha256=full)
        plan = self.root / _FILES[0]
        plan.write_bytes(plan.read_bytes().replace(b"\n", b"\r\n"))
        with self.assertRaisesRegex(ValueError, "external seal"):
            self.check()
        partial = self.save(_RUN[:-1])
        with self.assertRaisesRegex(ValueError, "unfinished"):
            schedule.check_schedule(self.root, plan_sha256=partial)

    def test_hard_link_is_not_an_independent_observation(self):
        plan = self.root / "plan.jsonl"
        worker = self.root / "worker.jsonl"
        worker.write_bytes(plan.read_bytes())
        self.assertTrue(self.check()["ok"])
        worker.unlink()
        try:
            worker.hardlink_to(plan)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"hard links unavailable on the test filesystem ({exc})")
        self.assertTrue(worker.samefile(plan))
        with self.assertRaisesRegex(ValueError, "distinct files"):
            self.check()

    def test_count_sequence_and_all_identity_fields(self):
        for number, name in enumerate(_FILES[1:], 1):
            file = self.root / name
            raw = _streams(_RUN)[number]
            file.write_bytes(b"".join(raw.splitlines(True)[:-1]))
            with self.assertRaisesRegex(ValueError, "counts differ"):
                self.check()
            for j, key in enumerate(_KEYS):
                data = list(map(json.loads, raw.splitlines()))
                if number == 1:
                    data[7][key] = "read" if key == "op" else data[7][key] + 1
                else:
                    data[7][j] += 1
                file.write_bytes(_encode(data))
                with (
                    self.subTest(name=name, key=key),
                    self.assertRaisesRegex(ValueError, "sequence" if j == 0 else key),
                ):
                    self.check()
            file.write_bytes(raw)
        for seq in (6, 8):
            self.reject(7, "sequence", seq=seq)

    def test_strict_shape_and_unsigned_fields(self):
        for bad in (True, -1, 2**32, 1.0, "1", None):
            self.reject(5, "unsigned", request=bad)
        self.save(_RUN)
        worker = self.root / _FILES[1]
        data = worker.read_bytes()
        for bad in (
            data.replace(b'"seq":0', b'"seq":0,"seq":0', 1),
            data.replace(b'"seq":0', b'"extra":0,"seq":0', 1),
            data.replace(b'"start"', b'"unsupported"', 1),
            b"",
            b"[]\n" * 513,
            b"x" * (2**20 + 1),
        ):
            worker.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "invalid|requires"):
                self.check()
        worker.write_bytes(data)
        for row in ([0] * 9, [0] * 11, {}, [0] * 9 + [False]):
            (self.root / _FILES[2]).write_bytes(_encode([row]))
            with self.assertRaisesRegex(ValueError, "ten fields|unsigned"):
                self.check()

    def test_no_missing_or_unused_identifiers(self):
        for index, changes in (
            (0, dict(request=0)),
            (0, dict(block=1)),
            (0, dict(generation=1)),
            (2, dict(block=0)),
            (2, dict(generation=0)),
            (4, dict(peer=0)),
            (6, dict(peer=2)),
            (7, dict(ticket=0)),
            (9, dict(ticket=0)),
            (11, dict(ticket=3)),
        ):
            self.reject(index, "missing ID|unused field", **changes)

    def test_phase_and_page_guards(self):
        self.reject(0, "invalid resume", op="resume")
        self.reject(1, "invalid start", request=1)
        self.reject(5, "leases", op="finish", phase=3)
        self.reject(8, "invalid read", request=1)
        self.reject(10, "invalid preempt", op="preempt")
        self.reject(22, "invalid finish", request=1)
        self.reject(2, "stale or skipped", generation=2)
        self.reject(6, "overlaps", block=1)
        self.reject(11, "does not own", block=2)
        self.reject(14, "stale or skipped", generation=1)
        self.reject(14, "stale or skipped", generation=3)
        for actor in (1, 3):
            self.reject(4, "non-holder", peer=actor)
        self.reject(8, "non-holder", op="share", peer=1)
        self.reject(8, "shared page", op="write")
        self.reject(8, "shared page", op="issue", ticket=8)

    def test_empty_resource_history_and_request_bound(self):
        seal = self.save((_RUN[0], (1, 3, 1, 0, 0, 0, 0, 3, 0, 0)))
        with self.assertRaisesRegex(ValueError, "no page"):
            schedule.check_schedule(self.root, plan_sha256=seal)
        rows = list(_RUN)
        for actor in range(3, 34):
            rows.append((len(rows), 0, actor, 0, 0, 0, 0, 1, 0, 0))
            rows.append((len(rows), 3, actor, 0, 0, 0, 0, 3, 0, 0))
        seal = self.save(rows[:-2])
        self.assertEqual(
            schedule.check_schedule(self.root, plan_sha256=seal)["requests"], 32
        )
        seal = self.save(rows)
        with self.assertRaisesRegex(ValueError, "32 requests"):
            schedule.check_schedule(self.root, plan_sha256=seal)

    def test_pending_fences_and_callback_identity(self):
        self.reject(
            8, "outstanding", op="preempt", block=0, generation=0, phase=2, refs=0
        )
        for op in ("read", "write", "release"):
            self.reject(8, "pending", op=op, block=2)
        self.reject(9, "ticket mismatch", ticket=6)
        self.reject(9, "stale or skipped", generation=2)
        self.reject(11, "missing completion", op="complete", ticket=7)
        self.reject(15, "repeated ticket", ticket=7)
        self.reject(16, "repeated ticket", ticket=9)
        self.reject(17, "ticket mismatch", ticket=9)
        self.reject(17, "does not own", request=1)
        self.reject(17, "does not own", block=1)

    def test_post_states_are_observations_not_inputs_to_the_oracle(self):
        self.reject(5, "phase mismatch", phase=1)
        self.reject(5, "non-page", refs=1)
        self.reject(10, "non-page", pending=1)
        self.reject(4, "reference count", refs=1)
        self.reject(7, "pending state", pending=0)
        self.reject(9, "pending state", pending=1)
        self.reject(13, "reference count", refs=1)

    def test_all_seventy_order_preserving_interleavings(self):
        peaks = []
        for left in combinations(range(8), 4):
            cursors = {1: 0, 2: 0}
            rows = []
            for seq in range(8):
                actor = 1 if seq in left else 2
                code = (0, 4, 10, 3)[cursors[actor]]
                cursors[actor] += 1
                page = actor if code in (4, 10) else 0
                rows.append(
                    (
                        seq,
                        code,
                        actor,
                        page,
                        int(bool(page)),
                        0,
                        0,
                        3 if code == 3 else 1,
                        int(code == 4),
                        0,
                    )
                )
            with self.subTest(order=left):
                seal = self.save(rows)
                result = schedule.check_schedule(self.root, plan_sha256=seal)
                self.assertTrue(result["ok"])
                peaks.append(result["peak_requests"])
        self.assertEqual((peaks.count(1), peaks.count(2)), (2, 68))

    def test_detect_change_before_return(self):
        replay = schedule._replay

        def change(*args):
            result = replay(*args)
            path = self.root / _FILES[2]
            path.write_bytes(path.read_bytes() + b" ")
            return result

        with (
            patch.object(schedule, "_replay", change),
            self.assertRaisesRegex(ValueError, "changed during replay"),
        ):
            self.check()

    def test_observer_projection_is_independent(self):
        receipts = [list(row) for row in _RUN]
        goals, intervals = schedule._projection(receipts)
        self.assertGreaterEqual(intervals, 3)
        self.assertTrue(goals)
        for index, field in ((5, 7), (6, 4), (7, 9), (8, 8), (9, 2)):
            with self.subTest(index=index, field=field):
                changed = [list(row) for row in _RUN]
                changed[index][field] += 1
                with self.assertRaisesRegex(ValueError, "projection"):
                    schedule._projection(changed)
        with (
            patch.object(schedule._Machine, "step"),
            patch.object(schedule._Machine, "finish"),
        ):
            changed = [list(row) for row in _RUN]
            changed[7][9] = 0
            self.seal = self.save(changed)
            with self.assertRaisesRegex(ValueError, "projection"):
                self.check()

    def test_example_is_pinned_and_never_overrides_user_inputs(self):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        schedule.register_schedule(parser.add_subparsers())
        from triton_guard.cli import main

        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(main(["schedule", "--example", "--json"]), 0)
        result = json.loads(stream.getvalue())
        self.assertEqual((result["events"], result["pinned_intervals"]), (33, 4))
        self.assertEqual(
            [(e["seq"], e["producer"], e["writer"]) for e in result["consumptions"]],
            [
                (5, 4, 1),
                (6, 4, 1),
                (12, 11, 3),
                (14, 13, 2),
                (15, 4, 1),
                (17, 4, 1),
                (26, 13, 2),
                (28, 27, 1),
            ],
        )
        for bad in (
            [],
            [str(self.root)],
            ["--example", str(self.root)],
            ["--example", "--plan-sha256", self.seal],
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "example"):
                schedule.run_schedule(parser.parse_args(["schedule", *bad]))

    def test_cli_uses_seal_and_rejects_partial_tools(self):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        schedule.register_schedule(parser.add_subparsers())
        args = parser.parse_args(
            ["schedule", str(self.root), "--plan-sha256", self.seal, "--json"]
        )
        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(schedule.run_schedule(args), 0)
        self.assertEqual(json.loads(stream.getvalue())["digests"][_FILES[0]], self.seal)
        for pair in ({"antt": self.root / "antt"}, {"rattle": self.root / "driver"}):
            with self.assertRaisesRegex(ValueError, "both"):
                self.check(**pair)

    @unittest.skipUnless(
        os.getenv("ANTT_BIN") and os.getenv("RATTLE_BIN"), "both proof tools required"
    )
    def test_two_tool_replay(self):
        report = self.check(
            require_formal=True,
            antt=Path(os.environ["ANTT_BIN"]),
            rattle=Path(os.environ["RATTLE_BIN"]),
        )
        self.assertTrue(report["ok"] and report["full_check"])
        self.assertEqual(
            (report["binding"], report["antt"], report["rattle"]),
            ("matched", "passed", "passed"),
        )
        self.assertGreater(report["decisions"], 0)
        self.assertGreater(report["claims"], 0)
