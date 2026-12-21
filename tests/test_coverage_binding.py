"""Fault injection at the model-independent end of a trace proof."""

import hashlib
import json
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

from triton_guard import prove_trace, read_events
from triton_guard._binding import check_plan, write_slots
from triton_guard._coverage_binding import bind_coverage
from triton_guard.proof import _json
from triton_guard.proof_suite import _decision

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "docs/results/cuda-history"
PLANS = ROOT / "examples/plans"
TRACE = CAPTURES / "vllm-clean.jsonl"
PLAN = PLANS / "prefix-clean.jsonl"


def suffix(model, events, path=None):
    calls = [
        _decision("event_order", [e["step"], f["step"], int(model == "prefix")], True)
        for e, f in pairwise(events)
    ]
    if model == "prefix":
        calls.extend(
            _decision("slot", args, answer) for args, answer in write_slots(events)
        )
    if path is None:
        return calls, None
    digest, commands = check_plan(path, model, events)
    calls.extend(_decision(*command) for command in commands)
    return calls, digest


class TestCoverageBinding(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, name, rows):
        path = self.root / name
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return path

    def test_omitting_all_planned_rows_preserves_digest_but_blocks_export(self):
        digest, commands = check_plan(PLAN, "prefix", list(read_events(TRACE)))
        filtered = [c for c in commands if c[0] != "planned_row"]
        self.assertEqual(len(commands) - len(filtered), 4)
        with (
            patch(
                "triton_guard.proof_suite.check_plan", return_value=(digest, filtered)
            ),
            self.assertRaisesRegex(ValueError, "planned_row"),
        ):
            prove_trace(TRACE, self.root / "proof", model="prefix", coverage=PLAN)
        self.assertFalse((self.root / "proof").exists())

    def test_omitting_a_final_slot_without_a_plan_blocks_export(self):
        slots = list(write_slots(list(read_events(TRACE))))
        with (
            patch("triton_guard.proof_suite.write_slots", return_value=slots[:-1]),
            self.assertRaisesRegex(ValueError, "slot"),
        ):
            prove_trace(TRACE, self.root / "proof", model="prefix")

    def test_no_write_row_after_first_failure_still_needs_a_decision(self):
        events = list(read_events(CAPTURES / "vllm-negative.jsonl"))
        events.append(
            dict(
                events[0], step=4, requests=["r9"], prefix_lengths=[10], slot_mapping=[]
            )
        )
        plan = list(read_events(PLANS / "prefix-negative.jsonl"))
        plan.append({key: events[-1][key] for key in plan[0]})
        path = self.write("plan", plan)
        trace = self.write("trace", events)
        report = prove_trace(trace, self.root / "proof", model="prefix", coverage=path)
        self.assertEqual((report.kind, report.step), ("prefix_overwrite", 3))
        digest, commands = check_plan(path, "prefix", events)
        self.assertEqual(commands[-2], ("planned_row", [0, 3, 3, 10, 10, 10, 10], 0))
        commands.pop(-2)
        with (
            patch(
                "triton_guard.proof_suite.check_plan", return_value=(digest, commands)
            ),
            self.assertRaisesRegex(ValueError, "planned_row"),
        ):
            prove_trace(trace, self.root / "bad", model="prefix", coverage=path)

    def test_schedule_extraction_cannot_change_observations(self):
        def mutate(path, model, events):
            result = check_plan(path, model, events)
            events[-1]["copied"][-1] ^= 1
            return result

        with (
            patch("triton_guard.proof_suite.check_plan", side_effect=mutate),
            self.assertRaisesRegex(ValueError, "changed the recording"),
        ):
            prove_trace(
                CAPTURES / "cow-clean.jsonl",
                self.root / "proof",
                model="ownership",
                coverage=PLANS / "cow.jsonl",
            )

    def test_every_ordered_call_is_required_with_exact_inputs_and_result(self):
        tickets = ROOT / "examples/tickets.jsonl"
        schedule = self.write("tickets-plan", read_events(tickets))
        for model, trace, plan in [
            ("prefix", TRACE, PLAN),
            ("prefix", TRACE, None),
            ("ownership", CAPTURES / "cow-short.jsonl", PLANS / "cow.jsonl"),
            ("speculation", CAPTURES / "sglang-source-7.jsonl", PLANS / "sglang.jsonl"),
            ("tickets", tickets, schedule),
        ]:
            events = list(read_events(trace))
            calls, digest = suffix(model, events, plan)
            bind_coverage(model, events, calls, plan, digest)
            for i, (name, args, answer) in enumerate(calls):
                bad_answer = not answer if type(answer) is bool else answer + 1
                variants = [
                    [],
                    [calls[i], calls[i]],
                    [(name, args, bad_answer)],
                    [
                        (
                            name,
                            args,
                            int(answer) if type(answer) is bool else float(answer),
                        )
                    ],
                    [(name, (float(args[0]), *args[1:]), answer)],
                ]
                for j in range(len(args)):
                    changed = (*args[:j], args[j] + 1, *args[j + 1 :])
                    variants.append([(name, changed, answer)])
                for replacement in variants:
                    with (
                        self.subTest(
                            model=model, index=i, command=name, change=replacement
                        ),
                        self.assertRaises(ValueError),
                    ):
                        bind_coverage(
                            model,
                            events,
                            calls[:i] + replacement + calls[i + 1 :],
                            plan,
                            digest,
                        )

    def test_plan_order_length_and_types_checked_even_with_matching_digest(self):
        events = list(read_events(TRACE))
        calls, digest = suffix("prefix", events, PLAN)
        rows = list(read_events(PLAN))
        for forged in [
            [dict(rows[0], step=False), *rows[1:]],
            [dict(rows[0], requests=["r7"]), *rows[1:]],
            [dict(rows[0], block_size=4.0), *rows[1:]],
            [dict(rows[0], slot_mapping=[]), *rows[1:]],
            rows[1:2] + rows[:1] + rows[2:],
            rows[:-1],
            rows + rows[-1:],
        ]:
            plan = self.write("plan", forged)
            fake_digest = hashlib.sha256(b"".join(map(_json, forged))).hexdigest()
            with self.subTest(plan=forged), self.assertRaises(ValueError):
                bind_coverage("prefix", events, calls, str(plan), fake_digest)
        for bad in (None, "f" * 64):
            with self.assertRaisesRegex(ValueError, "digest"):
                bind_coverage("prefix", events, calls, PLAN, bad)
        plain, _ = suffix("prefix", events)
        with self.assertRaisesRegex(ValueError, "digest"):
            bind_coverage("prefix", events, plain, None, digest)
        with self.assertRaisesRegex(ValueError, "trailing"):
            bind_coverage("prefix", events, calls, None, None)

    def test_unchanged_width_does_not_hide_wrong_destinations(self):
        events = list(read_events(TRACE))
        calls, digest = suffix("prefix", events, PLAN)
        events[-1]["slot_mapping"][-1] += 1
        with self.assertRaisesRegex(ValueError, "table"):
            bind_coverage("prefix", events, calls, PLAN, digest)

    def test_incomplete_observations_cannot_use_the_original_plan(self):
        for model, trace, plan, key in [
            ("ownership", "cow-clean", "cow", "copied"),
            ("tickets", "cow-clean", "cow", "retained"),
            ("speculation", "sglang-source-8", "sglang", "slot"),
            ("speculation", "sglang-source-8", "sglang", "source_generation"),
        ]:
            events = list(read_events(CAPTURES / f"{trace}.jsonl"))
            path = PLANS / f"{plan}.jsonl"
            calls, digest = suffix(model, events, path)
            events[-1].pop(key)
            with self.subTest(model=model), self.assertRaises(ValueError):
                bind_coverage(model, events, calls, path, digest)
