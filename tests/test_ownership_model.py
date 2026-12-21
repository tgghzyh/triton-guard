"""Independent controls for KV ownership and copy evidence."""

import itertools
import unittest
from pathlib import Path
from unittest.mock import patch

from triton_guard import lifetime, ownership_model
from triton_guard._ownership_binding import bind
from triton_guard.lifetime import LifetimeTrace, check_lifetime
from triton_guard.trace import read_events

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def event(op, request="r0", block=5, generation=1, **values):
    return dict(
        op=op, step=0, request=request, block=block, generation=generation, **values
    )


def detach(request="r0", block=5, target=2, word=42):
    return event(
        "detach",
        request,
        block,
        target=target,
        target_generation=1,
        words=1,
        before=[word],
        retained=[word],
        copied=[word],
    )


def calls(result, name):
    return [(args, answer) for cmd, args, answer in result["calls"] if cmd == name]


def replay(events, ordered):
    stream = iter(ordered)

    def take(name, *values):
        cmd, args, result = next(stream, (None, [], None))
        if (cmd, args) != (name, list(values)):
            raise ValueError(f"unexpected call, expected {name}{values}")
        return result

    verdict = bind(events, take)
    if next(stream, None) is not None:
        raise ValueError("unused calls")
    return verdict


def analyze(events):
    result = ownership_model.analyze(events)
    if result["kind"] != "incomplete":
        if replay(events, result["calls"]) != (result["kind"], result["step"]):
            raise ValueError("ownership diagnosis disagrees with the wire")
    return result


class TestOwnershipModel(unittest.TestCase):
    def test_examples_and_exact_copy_arguments(self):
        good = list(read_events(EXAMPLES / "ownership-model.jsonl"))
        bad = list(read_events(EXAMPLES / "ownership-model-fault.jsonl"))
        got = analyze(good)
        self.assertEqual(got["kind"], "ok")
        for name, _, value in got["calls"]:
            if name in ("owner_issue", "cow_issue"):
                self.assertEqual(value, 0)
            elif name == "page_chain":
                self.assertIs(type(value), int)
                self.assertLess(value, 2**64 - 1)
            elif name.startswith("owner_") and name != "owner_post":
                self.assertIs(type(value), int)
                self.assertLess(value, 2**32)
            else:
                self.assertIs(value, True)
        self.assertIn(("reference", [1, 1, 2, 1, 0], True), got["calls"])
        self.assertIn(("reusable", [0, 7, 8], True), got["calls"])
        self.assertIn(("writable", [8, 8, 1, 1, 0], True), got["calls"])
        self.assertIn("Equal (7 + 1) 8", got["goals"])
        self.assertIn("Equal (2 + 0) (1 + 1)", got["goals"])
        self.assertEqual(
            calls(got, "owner_stamp"),
            [([0, 0, 0, 1], 1), ([0, 0, 0, 7], 7), ([1, 0, 7, 8], 8)],
        )
        # Detach drops the source alias only after probing the destination.
        # The final write observes a private generation and the read sees
        # the previously shared source with just one remaining holder.
        self.assertEqual(
            calls(got, "owner_refs"),
            [
                ([0, 1, 1, 0, 0, 0], 1),
                ([0, 7, 7, 0, 0, 0], 1),
                ([2, 7, 7, 1, 1, 0], 0),
                ([1, 1, 1, 1, 0, 0], 2),
                ([2, 1, 1, 2, 1, 1], 1),
                ([0, 8, 8, 0, 0, 0], 1),
                ([4, 8, 8, 1, 1, 0], 1),
                ([3, 1, 1, 1, 1, 1], 1),
            ],
        )
        self.assertEqual(
            calls(got, "detach_commit"),
            [([5, 2, 2, 2, 2, 1, 0, 1, 1, 0, 2, 2], True)],
        )
        got = analyze(bad)
        self.assertEqual((got["kind"], got["step"]), ("copy_mismatch", 2))
        self.assertEqual(got["calls"][-3], ("cow_issue", [42, 42, 0], 2))
        self.assertEqual(got["calls"][-2], ("cow", [5, 2, 42, 42, 0], False))
        self.assertEqual(
            calls(got, "detach_commit"),
            [([5, 2, 2, 2, 2, 1, 0, 1, 1, 0, 2, 1], False)],
        )
        self.assertIn("0 < 42", got["goals"])

    def test_late_write_preserves_scheduled_ticket(self):
        trace = LifetimeTrace()
        trace.allocate(0, "first", 5)
        ticket = trace.plan_write("first", 5)
        trace.release(1, "first", 5)
        trace.allocate(1, "second", 5)
        trace.complete(2, ticket)
        result = analyze(trace.events)
        self.assertEqual(result["kind"], "stale_write")
        self.assertEqual(result["calls"][-1], ("writable", [1, 2, 1, 0, 0], False))
        self.assertIn("1 < 2", result["goals"])

    def test_diagnostic_precedence_and_closed_world(self):
        current = event("alloc", generation=7)
        dropped = event("release", generation=7)
        shared = event("share", "r1", generation=7)
        # A stale access may also name a non-holder on a frozen page.
        # The generation comparison wins. Reuse checks busy before stale.
        for history, op, code, expected in [
            ([current], event("alloc", "r1", generation=7), 1, "busy"),
            (
                [current, dropped],
                event("alloc", "r1", generation=7),
                2,
                "stale_generation",
            ),
            (
                [current, dropped],
                event("read", "r1", generation=6),
                2,
                "stale_generation",
            ),
            ([current, shared], event("write", "r2", generation=6), 3, "stale_write"),
            ([current, dropped], event("write", "r1", generation=7), 4, "released"),
            ([current, shared], shared, 5, "duplicate_share"),
            ([current, shared], event("write", "r2", generation=7), 6, "not_holder"),
            (
                [current, shared, dropped],
                event("write", "r1", generation=7),
                7,
                "shared_write",
            ),
        ]:
            with self.subTest(code=code):
                events = history + [op | {"step": 3}]
                result = analyze(events)
                self.assertEqual(calls(result, "owner_issue")[-1][1], code)
                self.assertEqual(replay(events, result["calls"]), (expected, 3))

    def test_relabelled_failure_does_not_change_bound_issue(self):
        events = list(read_events(EXAMPLES / "ownership-model-fault.jsonl"))
        calls_ = analyze(events)["calls"]
        self.assertEqual(replay(events, calls_), ("copy_mismatch", 2))
        self.assertNotEqual(replay(events, calls_), ("source_changed", 2))
        for name, replacement in (
            ("cow_issue", 0),
            ("cow_issue", 3),
            ("detach_commit", True),
        ):
            with self.subTest(name=name, replacement=replacement):
                altered = calls_.copy()
                pos = max(i for i, call in enumerate(altered) if call[0] == name)
                altered[pos] = (name, altered[pos][1], replacement)
                with self.assertRaises(ValueError):
                    replay(events, altered)

    def test_detach_carries_both_page_results(self):
        events = [event("alloc"), event("share", "r1"), detach("r1")]
        ordered = analyze(events)["calls"]
        name, values, answer = ordered[-1]
        self.assertEqual((name, answer), ("detach_commit", True))
        for i in range(len(values)):
            with self.subTest(position=i):
                wrong = values.copy()
                wrong[i] += 1
                with self.assertRaisesRegex(ValueError, "expected detach_commit"):
                    replay(events, ordered[:-1] + [(name, wrong, True)])
        with self.assertRaisesRegex(ValueError, "atomic detach"):
            replay(events, ordered[:-1] + [(name, values, False)])

    def test_cross_page_chain_carries_detach_and_reuse(self):
        events = [
            event("alloc"),
            event("share", "r1"),
            detach("r1"),
            event("release"),
            event("alloc", "r2", generation=2),
            event("write", "r1", block=2),
        ]
        result = analyze(events)
        edges = calls(result, "page_chain")
        packed = 1 << 32
        self.assertEqual(
            edges,
            [
                ([0, 5, 5, 0, 1, 0, 1, 0, 0, 0, 0], packed),
                ([packed, 5, 5, 1, 2, 1, 1, 1, 0, 0, 2], packed),
                ([packed, 5, 5, 2, 3, 1, 1, 2, 0, 0, 2], packed),
                ([0, 2, 2, 0, 3, 0, 1, 0, 0, 0, 0], packed),
                ([packed, 5, 5, 3, 4, 1, 1, 1, 0, 0, 2], packed),
                ([packed, 5, 5, 4, 5, 1, 2, 0, 0, 0, 1], 2 * packed),
                ([packed, 2, 2, 3, 6, 1, 1, 1, 0, 0, 2], packed),
            ],
        )
        ordered = result["calls"]
        name, args, answer = ordered[-1]
        self.assertEqual(name, "page_chain")
        for field in range(len(args)):
            changed = args.copy()
            changed[field] += 1
            with self.assertRaisesRegex(ValueError, "page_chain"):
                replay(events, ordered[:-1] + [(name, changed, answer)])
        with self.assertRaisesRegex(ValueError, "page chain"):
            replay(events, ordered[:-1] + [(name, args, answer + 1)])

    def test_large_copy_stops_at_the_obligation_limit(self):
        words = [0] * 40000
        item = detach() | dict(
            words=len(words), before=words, retained=words, copied=words
        )
        with self.assertRaisesRegex(ValueError, "too many ownership obligations"):
            analyze([event("alloc"), item])
        # A short counterexample still fits when the first word differs.
        item["copied"] = [1, *words[1:]]
        self.assertEqual(analyze([event("alloc"), item])["kind"], "copy_mismatch")

    def test_growth_limit_in_metadata_only_recordings(self):
        with self.assertRaisesRegex(ValueError, "too many ownership obligations"):
            analyze([event("alloc"), *([event("read")] * 12000)])

    def test_all_two_reader_write_permissions(self):
        for shared in (False, True):
            initial = {"r0", "r01"} if shared else {"r0"}
            for size in range(len(initial) + 1):
                for released in itertools.combinations(sorted(initial), size):
                    holders = initial.difference(released)
                    events = [event("alloc")]
                    if shared:
                        events.append(event("share", "r01"))
                    events.extend(event("release", r) for r in released)
                    for writer, generation in itertools.product(
                        ("r0", "r01", "r1"), (0, 1, 2)
                    ):
                        if generation != 1:
                            kind = "stale_write" if generation < 1 else "incomplete"
                        elif not holders:
                            kind = "released"
                        elif writer not in holders:
                            kind = "not_holder"
                        else:
                            kind = "shared_write" if shared else "ok"
                        got = analyze(
                            [*events, event("write", writer, generation=generation)]
                        )
                        self.assertEqual(got["kind"], kind)
                        if kind != "incomplete":
                            args = [
                                generation,
                                1,
                                len(holders),
                                int(writer in holders),
                                int(shared),
                            ]
                            self.assertEqual(
                                calls(got, "writable"), [(args, kind == "ok")]
                            )
                            self.assertEqual(
                                calls(got, "owner_refs")[-1],
                                ([4, *args], 1 if kind == "ok" else 2**32),
                            )

    def test_reference_changes(self):
        cases = (
            ("share", "r0", "duplicate_share"),
            ("share", "r1", "ok"),
            ("read", "r0", "ok"),
            ("read", "r1", "not_holder"),
            ("release", "r1", "not_holder"),
            ("release", "r0", "ok"),
        )
        for op, request, kind in cases:
            got = analyze([event("alloc"), event(op, request)])
            self.assertEqual(got["kind"], kind)
            args = [1, 1, 1, int(request == "r0"), int(op == "share")]
            self.assertEqual(calls(got, "reference"), [(args, kind == "ok")])
            index, expected = {"share": (1, 2), "read": (3, 1), "release": (2, 0)}[op]
            self.assertEqual(
                calls(got, "owner_refs")[-1],
                ([index, *args[:4], 0], expected if kind == "ok" else 2**32),
            )

    def test_reuse_cannot_wrap_or_skip(self):
        for previous, proposed, kind in (
            (0, 1, "ok"),
            (1, 3, "incomplete"),
            (1, 1, "stale_generation"),
            (2**32 - 2, 2**32 - 1, "ok"),
            (2**32 - 1, 0, "stale_generation"),
        ):
            records = [
                event("alloc", generation=previous),
                event("release", generation=previous),
                event("alloc", generation=proposed),
            ]
            result = analyze(records)
            self.assertEqual(result["kind"], kind)
            if kind != "incomplete":
                self.assertEqual(
                    calls(result, "reusable"), [([0, previous, proposed], kind == "ok")]
                )
                self.assertEqual(
                    calls(result, "owner_stamp")[-1],
                    ([1, 0, previous, proposed], proposed if kind == "ok" else 2**32),
                )

    def test_sticky_freeze_and_reset_on_reallocation(self):
        events = [
            event("alloc", "r01", generation=0),
            event("share", "r1", generation=0),
            event("release", "r01", generation=0),
            event("release", "r1", generation=0),
            event("alloc", "r1", generation=1),
            event("write", "r1", generation=1),
        ]
        got = analyze(events)
        self.assertEqual(got["kind"], "ok")
        self.assertEqual(
            calls(got, "owner_frozen"),
            [
                ([0, 0], 0),
                ([1, 0], 1),
                ([2, 1], 1),
                ([2, 1], 1),
                ([0, 1], 0),
                ([4, 0], 0),
            ],
        )
        self.assertEqual(
            calls(got, "owner_member"),
            [
                ([0, 0, 0, 0], 1),
                ([1, 1, 1, 0], 1),
                ([2, 0, 0, 1], 0),
                ([2, 1, 1, 1], 0),
                ([0, 1, 1, 0], 1),
                ([4, 1, 1, 1], 1),
            ],
        )
        # Distinct alias spellings stay distinct across a generation reset.
        stale = analyze([*events, event("read", "r01")])
        self.assertEqual(stale["kind"], "not_holder")
        self.assertEqual(calls(stale, "owner_refs")[-1], ([3, 1, 1, 1, 0, 0], 2**32))

    def test_detach_clears_retired_target_freeze_only(self):
        events = [
            event("alloc", block=2, generation=0),
            event("share", "r1", block=2, generation=0),
            event("release", block=2, generation=0),
            event("release", "r1", block=2, generation=0),
            event("alloc"),
            event("share", "r1"),
            detach("r1"),
            event("write", "r1", block=2),
            event("write"),
        ]
        got = analyze(events)
        self.assertEqual(got["kind"], "shared_write")
        self.assertEqual(calls(got, "owner_stamp")[-1], ([1, 0, 0, 1], 1))
        self.assertEqual(
            calls(got, "owner_member")[-3:],
            [([2, 1, 1, 1], 0), ([0, 1, 1, 0], 1), ([4, 1, 1, 1], 1)],
        )
        self.assertEqual(
            calls(got, "owner_refs")[-2:],
            [([4, 1, 1, 1, 1, 0], 1), ([4, 1, 1, 1, 1, 1], 2**32)],
        )

    def test_whole_trace_does_not_enumerate_alias_pairs(self):
        requests = [f"r{i}" for i in range(1, 513)]
        events = [event("alloc")]
        events.extend(event("share", alias) for alias in requests)
        events.extend(event("release", alias) for alias in reversed(requests))
        events.append(event("read"))
        got = analyze(events)
        self.assertEqual(got["kind"], "ok")
        self.assertEqual(len(calls(got, "owner_member")), len(events))
        self.assertEqual(calls(got, "owner_refs")[-1], ([3, 1, 1, 1, 1, 1], 1))

    def test_lifetime_updates_independently_cross_checked(self):
        # Corrupt only the diagnostic implementation, keeping its verdict.
        def corrupt(pages, record, step):
            failure = lifetime._advance(pages, record, step)
            if record["op"] == "release":
                pages[5].readonly = False
            return failure

        with patch("triton_guard.ownership_model._advance", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "transition disagrees"):
                analyze([event("alloc"), event("share", "r1"), event("release")])

    def test_binding_consumes_each_alias_and_snapshot_in_order(self):
        events = [event("alloc"), event("share", "r1"), detach("r1"), detach(target=3)]
        ordered = analyze(events)["calls"]
        # The second detach must compare the previous snapshot even when
        # it produces an identical call. A set of commands loses this fact.
        self.assertEqual(ordered[-5:-3], ordered[-3:-1])
        for i in range(len(ordered)):
            with self.subTest(drop=i), self.assertRaises(ValueError):
                replay(events, ordered[:i] + ordered[i + 1 :])
        changed = [*events[:-1], detach(target=3, word=73)]
        with self.assertRaisesRegex(ValueError, "expected cow"):
            replay(changed, ordered)
        with self.assertRaisesRegex(ValueError, "expected owner_member"):
            replay([*events[:2], detach(), *events[3:]], ordered)

    def test_binding_threads_previous_scalar_returns(self):
        events = [
            event("alloc"),
            event("share", "r1"),
            event("release", "r1"),
            event("read"),
        ]
        ordered = analyze(events)["calls"]
        for target, changed, error in (
            ("owner_stamp", 2, "allocation tag"),
            ("owner_refs", 2, "reference conservation"),
            ("owner_member", 0, "reference conservation"),
            ("owner_frozen", 1, "expected owner_post"),
            ("owner_post", False, "inconsistent ownership post-state"),
        ):
            i = next(i for i, call in enumerate(ordered) if call[0] == target)
            cmd, args, _ = ordered[i]
            forged = ordered.copy()
            forged[i] = (cmd, args, changed)
            with self.subTest(command=cmd), self.assertRaisesRegex(ValueError, error):
                replay(events, forged)

        # Even a coordinated change preserving local conservation must
        # match the postcondition of this operation.
        forged = [
            (cmd, args, 0 if cmd in ("owner_refs", "owner_member") else output)
            for cmd, args, output in ordered[:4]
        ]
        with self.assertRaisesRegex(ValueError, "expected owner_post"):
            replay(events, [*forged, *ordered[4:]])

    def test_dirty_source_and_copy_word_positions(self):
        for bits in itertools.product((0, 1), repeat=6):
            item = detach() | dict(
                words=2,
                before=list(bits[:2]),
                retained=list(bits[2:4]),
                copied=list(bits[4:]),
            )
            result = analyze([event("alloc"), item])
            expected = "ok"
            for i in range(2):
                if bits[i] != bits[i + 2]:
                    expected = "source_changed"
                    break
                if bits[i] != bits[i + 4]:
                    expected = "copy_mismatch"
                    break
            self.assertEqual(result["kind"], expected)
            args, committed = calls(result, "detach_commit")[0]
            self.assertIs(committed, expected == "ok")
            self.assertEqual(args[-1], 2 if committed else i)
            if expected != "ok":
                self.assertIn(f"word {i} ", result["detail"])

    def test_unchanged_generation_across_detaches(self):
        events = [event("alloc"), event("share", "r1"), detach("r1")]
        other = detach(target=3, word=99)
        result = analyze([*events, other])
        self.assertEqual(result["kind"], "source_changed")
        self.assertEqual(result["calls"][-2], ("cow", [5, 3, 42, 99, 99], False))
        self.assertEqual(calls(result, "detach_commit")[-1][0][-2:], [1, 0])
        self.assertEqual(analyze([*events, event("write")])["kind"], "shared_write")
        self.assertEqual(analyze([*events, event("read", "r1")])["kind"], "not_holder")
        # A different generation establishes a fresh baseline.
        events.extend([event("release"), event("alloc", generation=2)])
        self.assertEqual(analyze([*events, other | {"generation": 2}])["kind"], "ok")

    def test_private_copy_and_explicit_update(self):
        copied = [event("alloc"), detach()]
        changed = detach(block=2, target=3, word=99)
        self.assertEqual(analyze([*copied, changed])["kind"], "source_changed")
        copied.append(event("write", block=2))
        self.assertEqual(analyze([*copied, changed])["kind"], "ok")

    def test_incomplete_snapshots_and_history(self):
        missing = detach()
        del missing["copied"]
        history = [
            [event("alloc")],
            [event("read")],
            [event("alloc"), event("read"), dict(op="gap", step=1)],
            [event("alloc"), event("detach", target=2, target_generation=1)],
            [event("alloc"), missing],
            [event("alloc"), detach() | {"before": []}],
            [event("alloc"), detach() | {"copied": [42, 42]}],
            [
                event("alloc"),
                detach(),
                detach(block=2, target=3)
                | dict(words=2, before=[42, 42], retained=[42, 42], copied=[42, 42]),
            ],
        ]
        for records in history:
            got = analyze(records)
            self.assertEqual(
                (got["kind"], got["calls"], got["goals"]), ("incomplete", [], [])
            )

    def test_metadata_violation_precedes_copy(self):
        prefix = [event("alloc"), event("alloc", "r1", block=2)]
        for item, kind in (
            (detach() | {"target_generation": 2}, "busy"),
            (detach("r1"), "not_holder"),
            (detach() | {"generation": 0}, "stale_generation"),
        ):
            result = analyze([*prefix, item])
            self.assertEqual(result["kind"], kind)
            self.assertFalse(result["calls"][-1][2])
            self.assertNotIn("cow", [name for name, _, _ in result["calls"]])

    def test_recorder_detach_needs_observations(self):
        trace = LifetimeTrace()
        trace.allocate(0, "A", 5)
        trace.share(1, "B", 5)
        trace.detach(2, "B", 5, 2)
        records = trace.events
        self.assertTrue(check_lifetime(records).ok)
        self.assertEqual(analyze(records)["kind"], "incomplete")
        records[-1].update(words=1, before=[0], retained=[0], copied=[0])
        self.assertEqual(analyze(records)["kind"], "ok")

    def test_strict_validation_even_after_failure(self):
        with self.assertRaises(ValueError):
            analyze([])
        for bad in (
            None,
            event("write") | {"target": 9},
            event("share", "private"),
            event("read", block=True),
            event("write", generation=2**32),
            event("read") | {"step": -1},
            detach(target=5),
            detach() | {"words": 0},
            detach() | {"words": True},
            detach() | {"before": [True]},
            detach() | {"copied": ["1"]},
            detach() | {"copied": [-1]},
            detach() | {"copied": [2**32]},
            detach() | {"retained": [1.5]},
            detach() | {"retained": "42"},
            detach() | {"other": []},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze([event("alloc"), event("read", "r1"), bad])
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            analyze([event("alloc") | {"step": 1}, event("write")])
