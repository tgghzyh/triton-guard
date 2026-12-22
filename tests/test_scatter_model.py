"""Word-level cache scatter checks against literal token-slice updates."""

import itertools
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from triton_guard import check_proof, prove_trace
from triton_guard._binding import bind_calls
from triton_guard.proof_suite import MODELS, _decision
from triton_guard.scatter_model import analyze


def launch(mapping=(2, -1, 0), width=2, prior=None):
    words = 3 * width
    step = 0 if prior is None else prior["step"] + 1
    before = list(range(words)) if prior is None else prior["after"].copy()
    source = [
        ((i + 1) * 0x80000001 + step) & 0xFFFFFFFF for i in range(width * len(mapping))
    ]
    after = before.copy()
    addresses = []
    for i, slot in enumerate(mapping):
        if slot < 0:
            addresses.extend([-1] * width)
            continue
        start, stop = slot * width, (slot + 1) * width
        addresses.extend(range(start, stop))
        after[start:stop] = source[i * width : (i + 1) * width]
    return dict(
        step=step,
        num_blocks=1,
        block_size=3,
        width=width,
        slot_mapping=list(mapping),
        addresses=addresses,
        source=source,
        before=before,
        after=after,
    )


def audit(events):
    result = analyze(events)
    calls = [_decision(*c) for c in result["calls"]]
    observed = bind_calls("scatter", events, calls)
    if observed != (result["kind"], result["step"]):
        raise AssertionError(f"independent result {observed} disagrees with extraction")
    return result


def save(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return path


def plan(event):
    return {
        k: v
        for k, v in event.items()
        if k not in ("addresses", "source", "before", "after")
    }


class ScatterTests(unittest.TestCase):
    def test_raw_patterns_and_padding_are_exact(self):
        row = launch((0, -1, 2), width=4)
        bits = [0, 2**31, 0x7FC00001, 2**32 - 1]
        row["source"][:4] = bits
        row["after"][:4] = bits
        result = audit([row])
        self.assertEqual(result["kind"], "ok")
        words = [entry for entry in result["calls"] if entry[0] == "scatter_word"]
        self.assertEqual([value for _, _, value in words], row["after"])
        self.assertEqual(words[0][1], [2**32, 0, 0, 0, 0, 0])
        self.assertEqual(words[4][1], [0, 4, 4, 0, 0, 4])
        row["after"][2] ^= 1
        result = audit([row])
        self.assertEqual(result["kind"], "value_mismatch")
        self.assertEqual(sum(c[0] == "scatter_effect" for c in result["calls"]), 12)
        row["after"][2] ^= 1
        row["after"][7] += 1
        self.assertEqual(audit([row])["kind"], "untouched_changed")

    def test_address_failures_win_over_snapshot_and_alias_failures(self):
        cases = [
            (0, -1, "missing_write"),
            (0, 0, "wrong_address"),
            (1, 4, "wrong_address"),
            (1, 2**32 - 1, "wrong_address"),
            (3, 0, "unexpected_write"),
        ]
        for lane, actual, kind in cases:
            row = launch()
            row["addresses"][lane] = actual
            row["after"][0] ^= 1
            self.assertEqual(audit([row])["kind"], kind)
        row = launch()
        row["slot_mapping"][0] = 3
        row["addresses"][0] = -1
        self.assertEqual(audit([row])["kind"], "slot_out_of_bounds")
        row = launch((1, 1))
        row["source"][:2] = row["source"][2:]
        result = audit([row])
        self.assertEqual(result["kind"], "duplicate_write")
        self.assertEqual(
            result["calls"][-1],
            (
                "scatter_claim",
                [2**32 + row["source"][0], 2, row["source"][2]],
                2**64 - 1,
            ),
        )
        self.assertFalse(any(name == "scatter_word" for name, _, _ in result["calls"]))

    def test_exhaustive_small_schedules_and_each_corrupt_destination(self):
        # Literal slices model a successful store. A write to a padded token
        # would have no legitimate destination, even when all tokens pad.
        for width in (1, 2, 3):
            for mapping in itertools.product((-1, 0, 1, 2), repeat=3):
                row = launch(mapping, width)
                active = [slot for slot in mapping if slot >= 0]
                if len(set(active)) != len(active):
                    self.assertEqual(audit([row])["kind"], "duplicate_write")
                    continue
                self.assertEqual(audit([row])["kind"], "ok")
                for index in range(len(row["after"])):
                    row["after"][index] ^= 1
                    expected = (
                        "value_mismatch"
                        if index // width in active
                        else "untouched_changed"
                    )
                    self.assertEqual(audit([row])["kind"], expected)
                    row["after"][index] ^= 1

    def test_interlaunch_continuity_and_first_fault(self):
        first = launch()
        second = launch((0, 1), prior=first)
        third = launch((-1,), prior=second)
        self.assertEqual(audit([first, second, third])["kind"], "ok")
        second["before"][0] ^= 1
        second["addresses"][0] = -1
        result = audit([first, second, third])
        self.assertEqual((result["kind"], result["step"]), ("state_mismatch", 1))
        first["after"][0] ^= 1
        result = audit([first, second, third])
        self.assertEqual((result["kind"], result["step"]), ("value_mismatch", 0))

    def test_strict_complete_shape_after_failed_launch(self):
        corrupt = launch()
        corrupt["addresses"][0] = -1
        ok = launch(prior=corrupt)
        for change in (
            dict(step=True),
            dict(step=0),
            dict(step=2),
            dict(step=2**32),
            dict(num_blocks=3, block_size=1),
            dict(width=0),
            dict(unknown=1),
            dict(before=[]),
            dict(after=ok["after"][:-1]),
            dict(source=ok["source"][:-1]),
            dict(addresses=ok["addresses"][:-1]),
            dict(slot_mapping=[]),
            dict(width=1.0),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                analyze([corrupt, ok | change])
        for field in ("source", "before", "after", "addresses", "slot_mapping"):
            for invalid in (True, 1.0, -2, 2**32):
                with (
                    self.subTest(field=field, invalid=invalid),
                    self.assertRaises(ValueError),
                ):
                    analyze([ok | {field: [invalid, *ok[field][1:]]}])
        for field in ("source", "before", "after"):
            with self.assertRaises(ValueError):
                analyze([ok | {field: [-1, *ok[field][1:]]}])
        for invalid_events in ([], [{}], [None], [launch((-1,), width=16385)]):
            with self.assertRaises(ValueError):
                analyze(invalid_events)

    def test_each_source_and_destination_is_consumed(self):
        events = [launch()]
        events.append(launch((2, 1), prior=events[0]))
        calls = [_decision(*c) for c in audit(events)["calls"]]
        for i, (name, args, result) in enumerate(calls):
            with self.subTest(drop=i), self.assertRaises(ValueError):
                bind_calls("scatter", events, calls[:i] + calls[i + 1 :])
            changed = calls.copy()
            changed[i] = (name, args, result + 1)
            with self.subTest(result=i), self.assertRaises(ValueError):
                bind_calls("scatter", events, changed)
        for key in ("source", "before", "after", "addresses"):
            altered = [row.copy() for row in events]
            altered[0][key] = events[0][key].copy()
            altered[0][key][0] ^= 1
            with self.assertRaises(ValueError):
                bind_calls("scatter", altered, calls)

    def test_public_proof_with_plan_and_corrupted_tail(self):
        events = [launch()]
        events.append(launch((2, 0), prior=events[0]))
        schedule = list(map(plan, events))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = save(root / "trace.jsonl", events)
            expected = save(root / "schedule.jsonl", schedule)
            target = root / "ok"
            report = prove_trace(trace, target, model="scatter", coverage=expected)
            self.assertEqual((report.kind, report.events), ("ok", 2))
            self.assertTrue(
                check_proof(
                    target,
                    against=trace,
                    model="scatter",
                    coverage=expected,
                    require_coverage=True,
                ).ok
            )
            events[0]["after"][2] ^= 1
            save(trace, events)
            self.assertFalse(check_proof(target, against=trace, coverage=expected).ok)
            fault = root / "fault"
            prove_trace(trace, fault, model="scatter", coverage=expected)
            self.assertTrue(
                check_proof(
                    fault, against=trace, coverage=expected, expect="untouched_changed"
                ).ok
            )
            schedule[-1]["slot_mapping"] = [0, 2]
            save(expected, schedule)
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                check_proof(fault, against=trace, coverage=expected)
            forged = dict(analyze(events), kind="ok", step=None)
            with (
                patch.dict(MODELS, {"scatter": lambda _: forged}),
                self.assertRaisesRegex(ValueError, "outcome"),
            ):
                prove_trace(trace, root / "forged", model="scatter")
