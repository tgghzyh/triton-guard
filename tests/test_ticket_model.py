"""Exercise one-shot write IDs and quiescent page boundaries."""

import itertools
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from triton_guard import TicketTrace, check_proof, prove_trace
from triton_guard._ticket_binding import bind
from triton_guard.ticket_model import analyze
from triton_guard.trace import read_events

ROOT = Path(__file__).resolve().parents[1]
START = dict(step=0, op="alloc", request="r0", block=5, generation=7)
PLAN = dict(START, op="plan", ticket=1)
DONE = dict(PLAN, op="complete")
CANCEL = dict(PLAN, op="cancel")


def replay(events, ordered):
    commands = iter(ordered)

    def take(command, *values):
        name, args, answer = next(commands, ("", [], None))
        if (command, values) != (name, tuple(args)):
            raise ValueError(f"expected {command}{values}")
        return answer

    result = bind(events, take)
    if next(commands, None) is not None:
        raise ValueError("unused calls")
    return result


def audited(events):
    evidence = analyze(events)
    if evidence["kind"] == "incomplete":
        if evidence["calls"] or evidence["goals"]:
            raise ValueError("incomplete ticket trace has obligations")
    elif replay(events, evidence["calls"]) != (evidence["kind"], evidence["step"]):
        raise ValueError("wrong ticket diagnosis")
    return evidence


class TicketTests(unittest.TestCase):
    def test_public_proof_with_independent_scheduler_plan(self):
        trace = TicketTrace()
        trace.allocate(0, "A", 5)
        trace.detach(1, "A", 5, 2)
        trace.complete(3, trace.plan_write(2, "A", 2))
        events = trace.events
        events[1].update(words=1, before=[42], retained=[42], copied=[42])
        schedule = [
            dict(START, generation=1),
            dict(
                START,
                op="detach",
                step=1,
                generation=1,
                target=2,
                target_generation=1,
                words=1,
            ),
            dict(PLAN, step=2, block=2, generation=1, ticket=0),
            dict(DONE, step=3, block=2, generation=1, ticket=0),
        ]

        def save(path, rows):
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )

        with TemporaryDirectory() as temp:
            path = Path(temp)
            recording, plan = path / "trace.jsonl", path / "plan.jsonl"
            save(recording, events)
            save(plan, schedule)
            proof = path / "ledger"
            report = prove_trace(recording, proof, model="tickets", coverage=plan)
            self.assertEqual((report.kind, report.step), ("ok", None))
            self.assertTrue(report.coverage_sha256)
            checked = check_proof(
                proof, against=recording, coverage=plan, require_coverage=True
            )
            self.assertTrue(checked.ok)
            self.assertFalse(checked.full_check)
            for patch in ({"ticket": 1}, {"op": "cancel"}, {"step": 4}):
                save(plan, [*schedule[:-1], schedule[-1] | patch])
                with self.assertRaisesRegex(ValueError, "coverage mismatch at event 3"):
                    check_proof(proof, against=recording, coverage=plan)

            # A defect before the end still requires a complete schedule.
            events[1]["copied"] = [0]
            save(recording, events)
            with self.assertRaisesRegex(ValueError, "coverage mismatch at event 3"):
                prove_trace(recording, path / "failure", model="tickets", coverage=plan)
            save(plan, schedule)
            failed = prove_trace(
                recording, path / "failure", model="tickets", coverage=plan
            )
            self.assertEqual((failed.kind, failed.step), ("copy_mismatch", 1))
            self.assertFalse(
                check_proof(path / "failure", against=recording, coverage=plan).ok
            )
            self.assertTrue(
                check_proof(
                    path / "failure",
                    against=recording,
                    coverage=plan,
                    expect="copy_mismatch",
                ).ok
            )

    def test_examples_and_recorder(self):
        trace = TicketTrace()
        trace.allocate(0, "A", 5)
        first = trace.plan_write(1, "A", 5)
        second = trace.plan_write(1, "A", 5)
        trace.cancel(2, second)
        trace.complete(2, first)
        trace.release(3, "A", 5)
        trace.allocate(4, "B", 5)
        trace.complete(5, trace.plan_write(4, "B", 5))
        self.assertEqual(
            trace.events, list(read_events(ROOT / "examples/tickets.jsonl"))
        )
        for suffix, expected in [
            ("", "ok"),
            ("-duplicate", "duplicate_complete"),
            ("-reuse", "pending_write"),
        ]:
            rows = list(read_events(ROOT / f"examples/tickets{suffix}.jsonl"))
            self.assertEqual(audited(rows)["kind"], expected)

    def test_no_completed_ticket_can_be_consumed_again(self):
        trace = TicketTrace()
        trace.allocate(0, "owner", 5)
        plan = trace.plan_write(1, "owner", 5)
        self.assertEqual(audited(trace.events)["kind"], "incomplete")
        trace.complete(2, plan)
        trace.complete(3, plan)
        result = audited(trace.events)
        self.assertEqual((result["kind"], result["step"]), ("duplicate_complete", 3))
        self.assertEqual(
            result["calls"][-1], ("ticket_step", [2, 2, 0, 0, 5, 5, 1, 1], 9)
        )
        self.assertEqual(
            result["calls"][-2], ("ticket_link", [2, 2, 0, 0, 3, 1], 2**32)
        )
        other = TicketTrace()
        with self.assertRaisesRegex(ValueError, "different trace"):
            other.cancel(3, plan)
        with self.assertRaisesRegex(ValueError, "TicketTrace"):
            trace.complete(3, 1)
        failed = trace.events
        failed[-1]["ticket"] = 4
        self.assertEqual(trace.events[-1]["ticket"], 0)
        self.assertEqual(audited(failed)["kind"], "unknown_ticket")

    def test_same_generation_callbacks_keep_distinct_origins(self):
        events = list(read_events(ROOT / "examples/tickets.jsonl"))
        calls = audited(events)["calls"]
        links = [
            (args, result) for name, args, result in calls if name == "ticket_link"
        ]
        self.assertEqual(
            links,
            [
                ([0, 1, 0, 0, 1, 1], 1),
                ([0, 1, 1, 1, 2, 2], 2),
                ([1, 3, 1, 1, 3, 2], 2),
                ([1, 2, 0, 0, 4, 1], 1),
                ([0, 1, 2, 2, 7, 7], 7),
                ([1, 2, 2, 2, 8, 7], 7),
            ],
        )
        # The callbacks have equal step, owner, block and generation. Both
        # orders are valid, but only one can consume this ordered evidence.
        events[3]["ticket"], events[4]["ticket"] = (
            events[4]["ticket"],
            events[3]["ticket"],
        )
        swapped = audited(events)
        self.assertEqual(swapped["kind"], "ok")
        self.assertNotEqual(calls, swapped["calls"])
        with self.assertRaisesRegex(ValueError, "ticket_span"):
            replay(events, calls)

    def test_page_and_ticket_chains_are_consumed_in_independent_orders(self):
        rows = list(read_events(ROOT / "examples/tickets.jsonl"))
        evidence = audited(rows)
        spans = [
            (args, result)
            for name, args, result in evidence["calls"]
            if name == "ticket_span"
        ]
        radix = 1 << 32
        self.assertEqual(
            [(args[0], result) for args, result in spans],
            [
                (0, 2 * radix),
                (0, 3 * radix + 1),
                (3 * radix + 1, 1),
                (2 * radix, 1),
                (0, 8 * radix + 2),
                (8 * radix + 2, 1),
            ],
        )
        pages = [
            (args, result)
            for name, args, result in evidence["calls"]
            if name == "page_chain"
        ]
        self.assertEqual(
            [divmod(result, radix) for _, result in pages],
            [(1, 0), (1, 1), (1, 2), (1, 1), (1, 0), (1, 0), (2, 0), (2, 1), (2, 0)],
        )
        for (_, before), (args, _) in itertools.pairwise(pages):
            self.assertEqual(args[0], before)
        terminal = audited([START, PLAN, DONE, DONE])
        self.assertEqual(terminal["calls"][-3][0], "ticket_span")
        self.assertEqual(terminal["calls"][-3][1][0], 1)
        self.assertEqual(terminal["calls"][-3][2], 2**64 - 1)

    def test_certificate_counts_completed_and_cancelled_prefixes(self):
        with TemporaryDirectory() as temp:
            for sample, claims in (
                (
                    "tickets",
                    [
                        "Equal (1 + 0 + 1) 2",
                        "Equal (0 + 1 + 1) 2",
                        "Equal (1 + 1) 2",
                        "Equal (0 + 2 + 1) 3",
                    ],
                ),
                ("tickets-reuse", ["(0 + 0) < 1"]),
            ):
                proof = Path(temp) / sample
                prove_trace(ROOT / f"examples/{sample}.jsonl", proof, model="tickets")
                source = "\n".join(
                    p.read_text(encoding="utf-8")
                    for p in proof.glob("part-*/src/Lib.antt")
                )
                for claim in claims:
                    self.assertIn(claim, source)

    def test_premature_reuse_must_reject_the_carried_page_state(self):
        for tail, mode in [
            (dict(START, op="release"), 2),
            (dict(START, generation=8), 1),
            (dict(START, op="detach", block=2, target=5, target_generation=8), 1),
        ]:
            events = [START, PLAN, tail]
            calls = audited(events)["calls"]
            name, args, result = calls[-2]
            self.assertEqual(
                (name, args[0], args[-1]), ("page_chain", 7 * 2**32 + 1, mode)
            )
            self.assertEqual(result, 2**64 - 1)
            with self.assertRaisesRegex(ValueError, "page chain"):
                replay(events, calls[:-2] + [(name, args, 8 * 2**32), calls[-1]])

    def test_link_uses_event_position_even_when_all_steps_equal(self):
        events = [START, PLAN, dict(PLAN, ticket=0), dict(CANCEL, ticket=0), DONE]
        calls = audited(events)["calls"]
        pos = calls.index(("ticket_link", [1, 3, 0, 0, 3, 2], 2))
        for wrong_id, wrong_index in ((1, 1), (0, 1), (0, 3), (0, 4)):
            changed = calls.copy()
            changed[pos] = (
                "ticket_link",
                [1, 3, 0, wrong_id, 3, wrong_index],
                wrong_index,
            )
            with self.assertRaisesRegex(ValueError, "ticket_link"):
                replay(events, changed)
        for bad in (True, 1, 3, 4, 2**32):
            changed = calls.copy()
            changed[pos] = (*calls[pos][:2], bad)
            with self.assertRaisesRegex(ValueError, "ticket decision"):
                replay(events, changed)
        unknown = audited([START, CANCEL])
        self.assertEqual(
            unknown["calls"][-2], ("ticket_link", [0, 3, 1, 1, 1, 1], 2**32)
        )

    def test_protocol_and_identity_precedence(self):
        self.assertEqual(audited([START, DONE])["kind"], "unknown_ticket")
        for final, next_event, expected in (
            (DONE, DONE, "duplicate_complete"),
            (DONE, CANCEL, "cancel_after_complete"),
            (CANCEL, CANCEL, "duplicate_cancel"),
            (CANCEL, DONE, "complete_after_cancel"),
            (DONE, PLAN, "duplicate_ticket"),
            (CANCEL, PLAN, "duplicate_ticket"),
        ):
            self.assertEqual(
                audited([START, PLAN, final, next_event])["kind"], expected
            )
        for patch, expected in (
            (dict(request="r00", block=4, generation=8), "wrong_ticket_owner"),
            (dict(block=4, generation=8), "wrong_ticket_block"),
            (dict(generation=8), "wrong_ticket_generation"),
        ):
            for action in (DONE, CANCEL):
                for prefix in ([], [DONE], [CANCEL]):
                    self.assertEqual(
                        audited([START, PLAN, *prefix, action | patch])["kind"],
                        expected,
                    )

    def test_two_tickets_all_orders_and_terminal_choices(self):
        # Independent oracle: a clean order contains exactly one plan and
        # one later terminal action per ID, even for out-of-order callbacks.
        for operations in itertools.product((DONE, CANCEL), repeat=2):
            rows = [
                PLAN,
                operations[0],
                PLAN | {"ticket": 0},
                operations[1] | {"ticket": 0},
            ]
            for order in itertools.permutations(range(4)):
                result = audited([START, *(rows[i] for i in order)])
                valid = order.index(0) < order.index(1) and order.index(
                    2
                ) < order.index(3)
                self.assertEqual(result["kind"], "ok" if valid else "unknown_ticket")
                if valid:
                    self.assertEqual(result["calls"][-1], ("ticket_fence", [0, 0], 0))

    def test_short_histories_against_per_ticket_event_lists(self):
        # Exhaust 4,680 histories of length 1..4. This oracle stores each
        # ticket's raw operations, with no numeric phase or pending count.
        def expected(events):
            history = [[], []]
            live = True
            for event in events:
                op, step = event["op"], event["step"]
                if "ticket" not in event:
                    if ["plan"] in history:
                        return "pending_write", step
                    if not live:
                        return "released", step
                    live = op != "release"
                    continue
                actions = history[event["ticket"]]
                if op == "plan":
                    if actions:
                        return "duplicate_ticket", step
                    if not live:
                        return "released", step
                elif not actions:
                    return "unknown_ticket", step
                elif len(actions) > 1:
                    if op == actions[-1]:
                        return f"duplicate_{op}", step
                    return f"{op}_after_{actions[-1]}", step
                actions.append(op)
            if not any(history) or ["plan"] in history:
                return "incomplete", events[-1]["step"]
            return "ok", None

        alphabet = [dict(row, ticket=t) for row in (PLAN, DONE, CANCEL) for t in (0, 1)]
        alphabet.extend([dict(START, op="release"), dict(START, op="read")])
        for size in range(1, 5):
            for seq in itertools.product(alphabet, repeat=size):
                rows = [dict(row, step=i) for i, row in enumerate(seq, 1)]
                result = audited([START, *rows])
                self.assertEqual((result["kind"], result["step"]), expected(rows), rows)

    def test_all_outstanding_writes_must_drain_per_block(self):
        pages = [START, START | {"block": 2}]
        prefix = [*pages, PLAN, PLAN | {"ticket": 0}, DONE]
        for op in ("alloc", "release", "read", "share", "detach"):
            tail = dict(START, op=op)
            if op == "detach":
                tail.update(target=2, target_generation=8)
            got = audited([*prefix, tail])
            self.assertEqual(got["kind"], "pending_write")
            self.assertEqual(got["calls"][-1], ("ticket_fence", [1, 0], 1))
        other = dict(START, op="detach", block=2, target=5, target_generation=8)
        self.assertEqual(audited([*prefix, other])["kind"], "pending_target")
        # One unrelated block can be read or reallocated even as the other drains.
        allowed = [
            *prefix,
            dict(START, op="read", block=2),
            dict(START, op="release", block=2),
            dict(START, block=2, generation=8),
            dict(CANCEL, ticket=0),
        ]
        self.assertEqual(audited(allowed)["kind"], "ok")
        self.assertEqual(audited(prefix)["kind"], "incomplete")

    def test_plan_requires_exclusive_write_access(self):
        for history, event, kind in (
            ([START], PLAN | {"request": "r1"}, "not_holder"),
            ([START], PLAN | {"generation": 6}, "stale_write"),
            ([START], PLAN | {"generation": 8}, "incomplete"),
            ([START, dict(START, op="release")], PLAN, "released"),
            ([START, dict(START, op="share", request="r1")], PLAN, "shared_write"),
            ([START, PLAN], PLAN, "duplicate_ticket"),
        ):
            self.assertEqual(audited([*history, event])["kind"], kind)

    def test_cancel_preserves_copy_baseline_but_store_invalidates_it(self):
        trial = dict(
            START,
            op="detach",
            target=2,
            target_generation=1,
            words=1,
            before=[42],
            retained=[42],
            copied=[42],
        )
        changed = dict(
            trial,
            block=2,
            generation=1,
            target=3,
            before=[99],
            retained=[99],
            copied=[99],
        )
        pending = dict(PLAN, block=2, generation=1)
        for action, expected in (("cancel", "source_changed"), ("complete", "ok")):
            history = [START, trial, pending, dict(pending, op=action), changed]
            self.assertEqual(audited(history)["kind"], expected)

    def test_ticket_validation_including_tail_after_failure(self):
        for invalid in (
            None,
            {},
            dict(START, op="write"),
            dict(START, op="plan"),
            dict(START, ticket=1),
            dict(PLAN, ticket=True),
            dict(PLAN, ticket=-1),
            dict(PLAN, ticket=1 << 32),
            dict(PLAN, step=1 << 32),
            dict(DONE, extra=0),
            dict(CANCEL, generation=1.0),
            dict(DONE, op="finish"),
        ):
            with self.subTest(event=invalid), self.assertRaises(ValueError):
                analyze([START, PLAN, PLAN, invalid])
        high = {"ticket": 2**32 - 1}
        self.assertEqual(audited([START, PLAN | high, DONE | high])["kind"], "ok")
        for records in ([START], [START, dict(op="gap", step=0)], [START, PLAN]):
            self.assertEqual(audited(records)["kind"], "incomplete")

    def test_count_and_replay_tampering(self):
        events = [START, PLAN, dict(PLAN, ticket=0), dict(CANCEL, ticket=0), DONE]
        ordered = audited(events)["calls"]
        for i, (name, args, result) in enumerate(ordered):
            with self.subTest(drop=i), self.assertRaises(ValueError):
                replay(events, ordered[:i] + ordered[i + 1 :])
            if name.startswith("ticket_"):
                altered = ordered.copy()
                altered[i] = (name, args, result + 1)
                with self.subTest(call=i), self.assertRaises(ValueError):
                    replay(events, altered)

    def test_bound_large_ledger(self):
        events = [START] + [dict(PLAN, ticket=i) for i in range(7500)]
        with self.assertRaisesRegex(ValueError, "too many"):
            analyze(events)
