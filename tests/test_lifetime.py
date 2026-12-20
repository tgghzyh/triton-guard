import itertools
import json
import unittest
from pathlib import Path

from triton_guard.lifetime import LifetimeTrace, check_lifetime


def event(op, request="r0", block=5, generation=1, step=0, **kwargs):
    return dict(
        step=step, op=op, request=request, block=block, generation=generation, **kwargs
    )


class TestPageLifetime(unittest.TestCase):
    def test_example_and_recorder(self):
        t = LifetimeTrace()
        t.allocate(0, "first-private-id", 5)
        pending = t.plan_write("first-private-id", 5)
        t.allocate(0, "second-private-id", 2)
        t.release(1, "first-private-id", 5)
        t.allocate(2, "second-private-id", 5)
        t.complete(2, t.plan_write("second-private-id", 5))
        self.assertTrue(check_lifetime(t.events))
        t.complete(3, pending)
        path = Path(__file__).resolve().parents[1] / "examples" / "lifetime.jsonl"
        records = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(t.events, records)
        self.assertNotIn("private-id", json.dumps(t.events))
        result = check_lifetime(iter(records))
        self.assertFalse(result)
        self.assertEqual(
            result.as_dict(),
            {
                "ok": False,
                "kind": "stale_write",
                "step": 3,
                "op": "write",
                "request": "r0",
                "block": 5,
                "expected": 2,
                "actual": 1,
            },
        )
        with self.assertRaisesRegex(ValueError, "expected generation 2, got 1"):
            result.require_ok()

    def test_all_write_tickets_across_allocations(self):
        # Every ticket may complete at any later point. Only tickets from
        # the current allocation pass, including repeated same-owner reuse.
        probes = 0
        for owners in itertools.product(["r0", "r1"], repeat=4):
            trace = []
            for index, owner in enumerate(owners):
                trace.append(event("alloc", owner, generation=index + 12))
                for issued in range(index + 1):
                    write = event("write", owners[issued], generation=issued + 12)
                    got = check_lifetime([*trace, write])
                    self.assertEqual(
                        got.kind, "ok" if issued == index else "stale_write"
                    )
                    probes += 1
                trace.append(event("release", owner, generation=index + 12))
        self.assertEqual(probes, 160)

    def test_reference_and_ownership_errors(self):
        start = event("alloc")
        for kind, ops in [
            ("released", [event("release"), event("write")]),
            ("released", [event("release"), event("release")]),
            ("busy", [event("alloc", "r1", generation=2)]),
            ("not_holder", [event("read", "r1")]),
            ("not_holder", [event("write", "r1")]),
            ("not_holder", [event("release", "r1")]),
            ("duplicate_share", [event("share", "r0")]),
            ("shared_write", [event("share", "r1"), event("write")]),
            (
                "shared_write",
                [event("share", "r1"), event("release"), event("write", "r1")],
            ),
            ("stale_generation", [event("release"), event("alloc")]),
            (
                "stale_generation",
                [event("release"), event("alloc", generation=2), event("read")],
            ),
        ]:
            with self.subTest(kind=kind, ops=ops):
                self.assertEqual(check_lifetime([start, *ops]).kind, kind)

    def test_shared_prefix_and_copy_on_write(self):
        t = LifetimeTrace()
        t.allocate(0, "a", 5)
        t.allocate(0, "b", 2)
        t.release(0, "b", 2)
        t.share(1, "b", 5)
        t.share(1, "c", 5)
        t.read(2, "b", 5)
        t.detach(2, "b", 5, 2)
        self.assertEqual(t.events[-1]["target_generation"], 2)
        t.complete(2, t.plan_write("b", 2))
        t.read(4, "a", 5)
        t.release(6, "a", 5)
        t.read(7, "c", 5)
        t.release(7, "c", 5)
        t.allocate(8, "d", 5)
        t.complete(8, t.plan_write("d", 5))
        self.assertIsNone(check_lifetime(t.events).require_ok())

    def test_detach_validates_source_and_destination(self):
        alloc = event("alloc")
        detach = event("detach", target=2, target_generation=1)
        target = event("alloc", "r1", block=2)
        got = check_lifetime([alloc, target, detach])
        self.assertEqual((got.kind, got.block), ("busy", 2))
        foreign = check_lifetime([alloc, detach | {"request": "r1"}])
        self.assertEqual((foreign.kind, foreign.block), ("not_holder", 5))
        retired = [alloc, target, event("release", "r1", block=2)]
        stale = check_lifetime([*retired, detach])
        self.assertEqual(
            (stale.kind, stale.expected, stale.actual), ("stale_generation", 2, 1)
        )

    def test_inconclusive_vs_violations(self):
        gap = {"op": "gap", "step": 0}
        for trace in [
            [event("write")],
            [event("alloc"), gap, event("write", "r1")],
            [event("alloc"), event("write", generation=2)],
            [event("alloc"), event("release"), event("alloc", generation=3)],
        ]:
            result = check_lifetime(trace)
            self.assertFalse(result.ok)
            self.assertEqual(result.kind, "incomplete")
        self.assertEqual(
            check_lifetime([event("alloc"), event("write", "r1"), gap]).kind,
            "not_holder",
        )

    def test_validation_including_after_the_first_mismatch(self):
        start = event("alloc")
        with self.assertRaises(ValueError):
            check_lifetime([])
        for bad in [
            None,
            {},
            {"op": "gap", "step": 4, "block": 5},
            start | {"step": False},
            start | {"generation": 1.0},
            start | {"request": ""},
            start | {"request": "several words"},
            start | {"request": "private-id"},
            start | {"block": -1},
            start | {"prompt": "private"},
            start | {"op": "copy"},
            event("detach"),
            event("detach", target=5, target_generation=1),
            event("detach", target=3, target_generation=-1),
        ]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "event 3"):
                check_lifetime([start, event("read", "r1"), bad])
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            check_lifetime([start, event("write", "r1", step=2), event("read", step=1)])

    def test_recorder_does_not_stamp_unknown_writes_or_other_pools(self):
        a, b = LifetimeTrace(), LifetimeTrace()
        with self.assertRaises(ValueError):
            a.plan_write("a", 5)
        a.allocate(0, "a", 5)
        with self.assertRaises(ValueError):
            b.complete(0, a.plan_write("a", 5))
        snapshot = a.events
        snapshot[0]["generation"] = 42
        self.assertEqual(a.events[0]["generation"], 1)
        a.gap(1)
        self.assertEqual(check_lifetime(a.events).kind, "incomplete")
