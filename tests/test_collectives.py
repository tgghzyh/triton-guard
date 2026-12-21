"""No distributed runtime or device is required for the verifier."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from triton_guard import check_collectives
from triton_guard.cli import main


def recording(rank):
    events = [
        dict(schema="all_reduce_sum/v1", rank=rank, world_size=2, group=0),
    ]
    for seq in range(2):
        events.append(
            dict(
                op="enqueue",
                seq=seq,
                key=77 + seq,
                words=64,
                dtype="float32",
                buffer=seq + rank,
                epoch=0,
            )
        )
    for seq in (0, 1) if rank else (1, 0):
        events.append(dict(op="complete", seq=seq, buffer=seq + rank, epoch=0))
    events += [
        dict(events[1], seq=2, key=79, epoch=1),
        dict(op="complete", seq=2, buffer=rank, epoch=1),
    ]
    return events


class TestCollectives(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.save(recording(0), 0)
        self.save(recording(1))

    def save(self, events, rank=1):
        (self.root / f"rank-{rank}.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
        )

    def check(self, **kwargs):
        return check_collectives(self.root, world_size=2, **kwargs)

    def test_overlapping_operations_across_ranks(self):
        result = self.check()
        self.assertTrue(result.ok)
        self.assertEqual(result.report.events, 12)
        self.assertEqual(result.report.decisions, 24)
        self.assertFalse(result.full_check)
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(
                main(["collectives", str(self.root), "--world-size", "2", "--json"]), 0
            )
        self.assertEqual(json.loads(out.getvalue()), result.as_dict())

    def test_rank_disagrees(self):
        for changes in [
            dict(seq=2),
            dict(words=0),
            dict(key=83),
            dict(words=62),
            dict(dtype="int32"),
        ]:
            with self.subTest(**changes):
                bad = recording(1)
                bad[1].update(changes)
                self.save(bad)
                result = self.check()
                self.assertEqual(result.report.kind, "collective_mismatch")
                self.assertIn("rank 1", result.report.detail)
                self.assertFalse(result.ok)
                self.assertTrue(self.check(expect="collective_mismatch").ok)

    def test_duplicate_keys_hide_a_reordered_schedule(self):
        for rank in (0, 1):
            rows = recording(rank)
            rows[2]["key"] = rows[1]["key"]
            self.save(rows, rank)
        with self.assertRaisesRegex(ValueError, "duplicate schedule key"):
            self.check()

    def test_rank_count_and_missing_files(self):
        self.save(recording(1)[:-2])
        self.assertEqual(self.check().report.kind, "collective_count")
        self.save(recording(0))
        with self.assertRaises(ValueError):
            self.check()
        with self.assertRaises(ValueError):
            check_collectives(self.root, world_size=3)
        with self.assertRaises(ValueError):
            check_collectives(self.root, world_size=True)
        (self.root / "rank-1.jsonl").unlink()
        with self.assertRaises(ValueError):
            self.check()

    def test_reuse_while_pending_and_stale_callback(self):
        for i, field, value, kind in [
            (2, "buffer", 1, "buffer_busy"),
            (5, "epoch", 0, "stale_epoch"),
            (6, "seq", 0, "unmatched_completion"),
            (3, "buffer", 2, "unmatched_completion"),
            (3, "epoch", 1, "unmatched_completion"),
        ]:
            bad = recording(1)
            bad[i][field] = value
            self.save(bad)
            self.assertEqual(self.check().report.kind, kind)
        bad = recording(1)
        bad.insert(4, bad[3])
        self.save(bad)
        self.assertEqual(self.check().report.kind, "unmatched_completion")
        self.save(recording(1)[:-1])
        self.assertEqual(self.check().report.kind, "pending_collective")

    def test_malformed_tail_is_never_a_passing_fault(self):
        for i, change in [
            (0, dict(group=1)),
            (1, dict(dtype="f")),
            (6, dict(extra=1)),
            (6, dict(epoch=True)),
            (6, dict(epoch=2**32 - 1)),
            (6, dict(seq=-1)),
            (6, dict(seq=2**32 - 1)),
        ]:
            bad = recording(1)
            bad[1]["words"] = 3
            bad[i].update(change)
            self.save(bad)
            with self.assertRaises(ValueError):
                self.check(expect="collective_mismatch")

    def test_input_changed_or_incomplete_tool_pair(self):
        with self.assertRaises(ValueError):
            self.check(antt="/unused")
        with (
            patch(
                "triton_guard.collectives._read_group",
                side_effect=[
                    [recording(0), recording(1)],
                    [recording(0), recording(1)[:-1]],
                ],
            ),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            self.check()

    @unittest.skipUnless(
        os.environ.get("ANTT_BIN") and os.environ.get("RATTLE_BIN"),
        "requires both proof tools",
    )
    def test_real_formal_pair(self):
        for seq, kind in [
            (None, "ok"),
            (0, "collective_mismatch"),
            (1, "buffer_busy"),
            (2, "unmatched_completion"),
            (3, "pending_collective"),
            (4, "collective_count"),
            (5, "stale_epoch"),
        ]:
            rows = recording(1)
            if seq == 0:
                rows[2]["key"] = 80
            if seq == 1:
                rows[2]["buffer"] = 1
            if seq == 2:
                rows[3]["epoch"] = 1
            if seq == 3:
                rows.pop()
            if seq == 4:
                rows = rows[:-2]
            if seq == 5:
                rows[5]["epoch"] = 0
            self.save(rows)
            result = self.check(
                expect=kind,
                require_formal=True,
                antt=os.environ["ANTT_BIN"],
                rattle=os.environ["RATTLE_BIN"],
            )
            self.assertTrue(result.ok and result.full_check, str(result))
