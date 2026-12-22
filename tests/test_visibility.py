"""Independently sealed read and share schedules with explicit producer edges."""

import hashlib
import json
import os
import unittest
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from triton_guard.schedule import check_schedule

_OPS = (
    "start preempt resume finish alloc share read write issue complete release".split()
)


def event(op, req=1, block=0, gen=1, *, peer=0, ticket=0, refs=1, pending=0):
    # Only encode the observer layout. No visibility logic from the model.
    phase = 3 if op == "finish" else 1
    return (
        _OPS.index(op),
        req,
        block,
        gen if block else 0,
        peer,
        ticket,
        phase,
        refs if block else 0,
        pending,
    )


def read(seq, actor, block, producer, writer, generation=1, kind="read"):
    return dict(
        seq=seq,
        request=actor,
        block=block,
        generation=generation,
        producer=producer,
        writer=writer,
        kind=kind,
    )


_HEAD = (event("start"), event("start", 2), event("alloc", 1, 1))
_END = (event("finish"), event("finish", 2))


class VisibilityTest(unittest.TestCase):
    def verify(self, *events, **tools):
        rows = [(seq, *entry) for seq, entry in enumerate(events)]
        records = [
            dict(
                seq=i,
                op=_OPS[code],
                request=req,
                block=block,
                generation=tag,
                peer=peer,
                ticket=ticket,
            )
            for i, code, req, block, tag, peer, ticket, *_ in rows
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = b"".join((json.dumps(row) + "\n").encode() for row in records)
            seal = hashlib.sha256(plan).hexdigest()
            (root / "plan.jsonl").write_bytes(plan)
            for name, values in (("worker", records), ("observer", rows)):
                (root / f"{name}.jsonl").write_bytes(
                    b"".join(
                        (json.dumps(row, sort_keys=True) + "\n").encode()
                        for row in values
                    )
                )
            return check_schedule(root, plan_sha256=seal, **tools)

    def test_fresh_and_reused_pages_need_a_publication(self):
        for gen in (1, 2):
            setup = list(_HEAD)
            if gen == 2:
                setup += [
                    event("write", 1, 1),
                    event("release", 1, 1, refs=0),
                    event("alloc", 1, 1, 2),
                ]
            for op in ("read", "share"):
                extra = [event("read", 1, 1, gen)]
                if op == "share":
                    extra = [
                        event("share", 1, 1, gen, peer=2, refs=2),
                        event("release", 2, 1, gen),
                    ]
                with (
                    self.subTest(gen=gen, op=op),
                    self.assertRaisesRegex(ValueError, "unpublished"),
                ):
                    self.verify(
                        *setup, *extra, event("release", 1, 1, gen, refs=0), *_END
                    )

    def test_async_issue_hides_old_write_until_completion(self):
        for op in ("read", "share"):
            trial = event(
                op,
                1,
                1,
                peer=2 if op == "share" else 0,
                refs=2 if op == "share" else 1,
                pending=1,
            )
            with (
                self.subTest(op=op),
                self.assertRaisesRegex(ValueError, "unpublished") as result,
            ):
                self.verify(
                    *_HEAD,
                    event("write", 1, 1),
                    event("issue", 1, 1, ticket=7, pending=1),
                    trial,
                    event("complete", 1, 1, ticket=7),
                    event("release", 1, 1, refs=0),
                    *_END,
                )
            self.assertIn("pending", str(result.exception))

    def test_last_holder_keeps_producer_after_writer_exits(self):
        result = self.verify(
            *_HEAD,
            event("write", 1, 1),
            event("share", 1, 1, peer=2, refs=2),
            event("release", 1, 1),
            event("finish"),
            event("read", 2, 1),
            event("write", 2, 1),
            event("read", 2, 1),
            event("release", 2, 1, refs=0),
            event("finish", 2),
        )
        self.assertEqual(
            result["consumptions"],
            [
                read(4, 1, 1, 3, 1, kind="share"),
                read(7, 2, 1, 3, 1),
                read(9, 2, 1, 8, 2),
            ],
        )

    def test_reshare_keeps_actor_distinct_from_writer_and_peer(self):
        result = self.verify(
            *_HEAD,
            event("start", 3),
            event("write", 1, 1),
            event("share", 1, 1, peer=2, refs=2),
            event("release", 1, 1),
            event("share", 2, 1, peer=3, refs=2),
            event("release", 2, 1),
            event("read", 3, 1),
            event("release", 3, 1, refs=0),
            event("finish", 3),
            *_END,
        )
        self.assertEqual(
            result["consumptions"],
            [
                read(5, 1, 1, 4, 1, kind="share"),
                read(7, 2, 1, 4, 1, kind="share"),
                read(9, 3, 1, 4, 1),
            ],
        )

    def test_complete_supersedes_sync_write_and_reuse_replaces_producer(self):
        result = self.verify(
            *_HEAD,
            event("write", 1, 1),
            event("read", 1, 1),
            event("issue", 1, 1, ticket=4, pending=1),
            event("complete", 1, 1, ticket=4),
            event("read", 1, 1),
            event("release", 1, 1, refs=0),
            event("alloc", 2, 1, 2),
            event("issue", 2, 1, 2, ticket=7, pending=1),
            event("complete", 2, 1, 2, ticket=7),
            event("read", 2, 1, 2),
            event("release", 2, 1, 2, refs=0),
            *_END,
        )
        self.assertEqual(
            result["consumptions"],
            [
                read(4, 1, 1, 3, 1),
                read(7, 1, 1, 6, 1),
                read(12, 2, 1, 11, 2, generation=2),
            ],
        )

    def test_all_twenty_interleavings_bind_each_read_to_its_own_completion(self):
        for left in combinations(range(4, 10), 3):
            right = tuple(i for i in range(4, 10) if i not in left)
            events = {}
            expected = []
            for actor, (issue, complete, consume) in enumerate((left, right), 1):
                events[issue] = event(
                    "issue", actor, actor, ticket=actor + 7, pending=1
                )
                events[complete] = event("complete", actor, actor, ticket=actor + 7)
                events[consume] = event("read", actor, actor)
                expected.append(read(consume, actor, actor, complete, actor))
            with self.subTest(left=left):
                report = self.verify(
                    *_HEAD,
                    event("alloc", 2, 2),
                    *(events[i] for i in range(4, 10)),
                    event("release", 1, 1, refs=0),
                    event("release", 2, 2, refs=0),
                    *_END,
                )
                self.assertEqual(
                    report["consumptions"], sorted(expected, key=lambda x: x["seq"])
                )

    def test_another_ticket_cannot_publish_this_block(self):
        setup = [
            *_HEAD,
            event("alloc", 1, 2),
            event("issue", 1, 1, ticket=9, pending=1),
            event("issue", 1, 2, ticket=10, pending=1),
        ]
        with self.assertRaisesRegex(ValueError, "ticket mismatch"):
            self.verify(*setup, event("complete", 1, 1, ticket=10))
        with self.assertRaisesRegex(ValueError, "unpublished"):
            self.verify(
                *setup,
                event("complete", 1, 2, ticket=10),
                event("read", 1, 1, pending=1),
            )
        with self.assertRaisesRegex(ValueError, "missing completion"):
            self.verify(
                *setup,
                event("complete", 1, 2, ticket=10),
                event("complete", 1, 2, ticket=10),
            )

    @unittest.skipUnless(
        os.getenv("ANTT_BIN") and os.getenv("RATTLE_BIN"), "both proof tools required"
    )
    def test_formal_replay_of_completed_async_write_then_share(self):
        result = self.verify(
            *_HEAD,
            event("issue", 1, 1, ticket=8, pending=1),
            event("complete", 1, 1, ticket=8),
            event("share", 1, 1, peer=2, refs=2),
            event("release", 1, 1),
            event("read", 2, 1),
            event("release", 2, 1, refs=0),
            *_END,
            require_formal=True,
            antt=Path(os.environ["ANTT_BIN"]),
            rattle=Path(os.environ["RATTLE_BIN"]),
        )
        self.assertTrue(result["full_check"])
        self.assertEqual(
            result["consumptions"],
            [read(5, 1, 1, 4, 1, kind="share"), read(7, 2, 1, 4, 1)],
        )
