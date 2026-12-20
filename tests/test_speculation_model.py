import itertools
import json
import unittest
from pathlib import Path

from triton_guard.speculation_model import analyze
from triton_guard.trace import read_events

ROOT = Path(__file__).resolve().parents[1]
FRESH = list(read_events(ROOT / "examples/speculation-model.jsonl"))
VERIFY, RESOLVE, COPY = FRESH[-3:]
ACCEPT = [VERIFY, RESOLVE, COPY]
REJECT = [VERIFY, RESOLVE | {"accepted": []}]


def ancestry(parents, end):
    """Follow parents back from the copied node, independently of path order."""
    chain = []
    while end >= 0:
        chain.append(end)
        end = parents[end]
    return chain[::-1]


class TestSpeculationModel(unittest.TestCase):
    def test_sglang_snapshot_controls(self):
        stale = list(read_events(ROOT / "examples/rollback.jsonl"))
        self.assertEqual(stale[:-1], FRESH[:-1])
        self.assertEqual(stale[-1] | {"source_generation": 8}, FRESH[-1])
        measured = json.loads(
            (ROOT / "docs/results/rollback-cpu.json").read_text("utf8")
        )
        self.assertTrue(measured["passed"])
        for records, copy in zip((stale, FRESH), measured["results"], strict=True):
            result = analyze(records)
            self.assertEqual(result["kind"], copy["verdict"])
            self.assertEqual(
                records[-1]["source_generation"], copy["source_generation"]
            )
            self.assertEqual(records[-1]["slot"], copy["slot"])
            self.assertIn(("resolution", [0, 0], True), result["calls"])
            self.assertIn(("edge", [4, 0, 0, 0], True), result["calls"])
            self.assertIn(("edge", [4, 2, 1, 1], True), result["calls"])
            self.assertIn(("resolution", [2, 1], True), result["calls"])
            self.assertEqual(
                result["calls"][-1],
                (
                    "copy",
                    [1, 8, 2, 8, copy["source_generation"], 10],
                    copy["verdict"] == "ok",
                ),
            )
            self.assertIn("Equal (1 * 8 + 2) 10", result["goals"])

    def test_exhaustive_small_forests_against_ancestry(self):
        # Every topological forest with up to four live candidates. Try
        # every selection up to that length, including repeated nodes.
        total = 0
        for live in range(1, 5):
            for tree in itertools.product(*(range(-1, child) for child in range(live))):
                verify = VERIFY | {"parents": list(tree)}
                for size in range(1, live + 1):
                    for path in itertools.product(range(live), repeat=size):
                        records = [
                            verify,
                            RESOLVE | {"accepted": list(path)},
                            COPY | {"slot": 8 + path[-1]},
                        ]
                        proof = analyze(records)
                        valid = list(path) == ancestry(tree, path[-1])
                        self.assertEqual(proof["kind"], "ok" if valid else "path")
                        edges = [call for call in proof["calls"] if call[0] == "edge"]
                        self.assertEqual(edges[-1][2], valid)
                        self.assertTrue(all(edge[2] for edge in edges[:-1]))
                        if valid:
                            self.assertEqual(len(edges), size)
                        total += 1
        self.assertEqual(total, 8407)

    def test_right_slot_cannot_rescue_wrong_path(self):
        trace = list(read_events(ROOT / "examples/speculation-model-path.jsonl"))
        result = analyze(trace)
        self.assertEqual(result["kind"], "path")
        self.assertEqual(result["step"], 5)
        self.assertEqual(result["calls"][-1], ("edge", [4, 3, 3, 2], False))
        self.assertIn("2 < 3", result["goals"])
        for node in (4, 2**32 - 1):
            result = analyze([VERIFY, RESOLVE | {"accepted": [node]}])
            self.assertEqual(result["kind"], "node")
            self.assertEqual(result["calls"][-1], ("edge", [4, node, 0, 0], False))

    def test_complete_rejection_and_duplicate_actions(self):
        result = analyze(REJECT)
        self.assertEqual(result["kind"], "ok")
        self.assertEqual(result["calls"][-1], ("resolution", [0, 0], True))
        for events, kind, call in [
            ([*REJECT, COPY], "rolled_back", ("resolution", [0, 1], False)),
            ([*ACCEPT, COPY], "duplicate_copy", ("resolution", [2, 2], False)),
            (
                [*REJECT, RESOLVE],
                "duplicate_resolve",
                ("round", [0, 0, 8, 8, 2, 0], False),
            ),
            (
                [VERIFY, RESOLVE | {"request": "r00"}],
                "wrong_request",
                ("round", [0, 1, 8, 8, 0, 0], False),
            ),
        ]:
            result = analyze(events)
            self.assertEqual(result["kind"], kind)
            self.assertIn(call, result["calls"])

    def test_row_identity_and_reuse(self):
        other = [e | {"row": 2, "request": "r1"} for e in ACCEPT]
        other[-1]["slot"] = 18
        interleaved = [e for pair in zip(ACCEPT, other, strict=True) for e in pair]
        next_round = [e | {"generation": 13, "request": "r2"} for e in REJECT]
        result = analyze([*interleaved, *next_round])
        self.assertEqual(result["kind"], "ok")
        self.assertIn("8 < 13", result["goals"])
        self.assertIn(("round", [2, 2, 13, 13, 0, 0], True), result["calls"])
        self.assertEqual(analyze([*ACCEPT, VERIFY])["kind"], "stale_generation")
        late = analyze([*interleaved, *next_round, COPY])
        self.assertEqual(late["kind"], "stale_generation")
        self.assertEqual(late["calls"][-1], ("round", [2, 0, 13, 8, 2, 1], False))

    def test_missing_observations_are_incomplete(self):
        for events in (
            [COPY],
            [VERIFY],
            [VERIFY, COPY],
            [VERIFY, RESOLVE],
            [VERIFY, RESOLVE, COPY | {"source_generation": None}],
            [VERIFY, RESOLVE, VERIFY | {"generation": 9}],
            [VERIFY, RESOLVE | {"generation": 9}],
        ):
            result = analyze(events)
            self.assertEqual(result["kind"], "incomplete")
            self.assertEqual(result["calls"], [])
            self.assertEqual(result["goals"], [])

    def test_slot_selection_and_missing_tag(self):
        for slot, kind in (
            (8, "slot"),
            (9, "rolled_back"),
            (12, "padding"),
            (2, "wrong_row"),
        ):
            for source in (8, None):
                result = analyze(
                    [
                        VERIFY,
                        RESOLVE,
                        COPY | {"slot": slot, "source_generation": source},
                    ]
                )
                self.assertEqual(result["kind"], kind)
                if source is None:
                    self.assertEqual(result["calls"][-1], ("slot", [1, 8, 2], 10))
                else:
                    self.assertEqual(
                        result["calls"][-1], ("copy", [1, 8, 2, 8, 8, slot], False)
                    )
        result = analyze([VERIFY, RESOLVE, COPY | {"source_generation": 9}])
        self.assertEqual(result["kind"], "future_source")
        self.assertIn("8 < 9", result["goals"])

    def test_unsigned_limits_and_malformed_tail(self):
        maximum = 2**32 - 1
        events = [e | {"row": maximum} for e in ACCEPT]
        events[0]["capacity"] = maximum
        events[-1]["slot"] = maximum * maximum + 2
        self.assertEqual(analyze(events)["kind"], "ok")
        for event in (
            VERIFY | {"capacity": maximum + 1},
            VERIFY | {"parents": [-1, 0, 2]},
            VERIFY | {"parents": [-1, True]},
            RESOLVE | {"accepted": [-1]},
            RESOLVE | {"accepted": (0, 2)},
            COPY | {"slot": 2**64},
            COPY | {"source_generation": False},
            COPY | {"source_generation": maximum + 1},
            COPY | {"extra": 123},
            COPY | {"step": 0},
        ):
            with self.subTest(event=event), self.assertRaises(ValueError):
                analyze([VERIFY, RESOLVE | {"accepted": [5]}, event])
        with self.assertRaises(ValueError):
            analyze([])
