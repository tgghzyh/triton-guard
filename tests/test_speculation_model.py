import itertools
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from triton_guard import check_proof
from triton_guard._speculation_binding import bind
from triton_guard.speculation_model import analyze as extract
from triton_guard.trace import read_events

ROOT = Path(__file__).resolve().parents[1]
FRESH = list(read_events(ROOT / "examples/speculation-model.jsonl"))
VERIFY, RESOLVE, COPY = FRESH[-3:]
ACCEPT = [VERIFY, RESOLVE, COPY]
REJECT = [VERIFY, RESOLVE | {"accepted": []}]


def audit(events, calls):
    stream = iter(calls)

    def take(command, *args):
        item = next(stream, None)
        if item is None or item[:2] != (command, list(args)):
            raise ValueError("missing or mismatched call")
        return item[2]

    bind(events, take)
    if next(stream, None) is not None:
        raise ValueError("unused call")


def analyze(events):
    proof = extract(events)
    if proof["kind"] != "incomplete":
        audit(events, proof["calls"])
    return proof


def ancestry(parents, end):
    """Follow parents back from the copied node, independently of path order."""
    chain = []
    while end >= 0:
        chain.append(end)
        end = parents[end]
    return chain[::-1]


class TestSpeculationModel(unittest.TestCase):
    def test_binding_requires_exact_stream_and_consistent_returns(self):
        calls = extract(FRESH)["calls"]
        for i, (name, args, value) in enumerate(calls):
            with self.subTest(index=i, command=name):
                # Alter one input to each driver call, retaining its result.
                changed = [*args[:-1], args[-1] + 1]
                with self.assertRaises(ValueError):
                    audit(FRESH, [*calls[:i], (name, changed, value), *calls[i + 1 :]])
                with self.assertRaises(ValueError):
                    audit(FRESH, [*calls[:i], *calls[i + 1 :]])
                # Change a return without fixing up subsequent consumers.
                wrong = not value if type(value) is bool else value + 1
                with self.assertRaises(ValueError):
                    audit(FRESH, [*calls[:i], (name, args, wrong), *calls[i + 1 :]])
        with self.assertRaises(ValueError):
            audit(FRESH, [*calls, calls[-1]])
        with self.assertRaises(ValueError):
            audit(FRESH, [*calls[:-2], *reversed(calls[-2:])])
        for events in [
            [VERIFY, RESOLVE | {"accepted": [0, 1]}, COPY],
            [VERIFY | {"parents": [-1, 0, 1, 2]}, RESOLVE, COPY],
            [VERIFY, RESOLVE, COPY | {"source_generation": 7}],
            [VERIFY, RESOLVE, COPY | {"slot": 9}],
        ]:
            with self.assertRaises(ValueError):
                audit(events, extract(ACCEPT)["calls"])

    def test_sglang_export_rechecks_each_snapshot(self):
        # The exporter can check recorded traces without importing Triton.
        examples = ROOT / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            example = runpy.run_path(str(examples / "sglang_rollback.py"))
        export = example["export"]
        plan = example["PLAN"]
        planned = list(read_events(plan))
        self.assertEqual(planned[:-1], FRESH[:-1])
        self.assertEqual(set(COPY) - set(planned[-1]), {"slot", "source_generation"})
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            digests = set()
            for tag, expected in [(7, "stale_source"), (8, "ok")]:
                events = [*FRESH[:-1], COPY | {"source_generation": tag}]
                report = export(events, directory, expected=expected)
                self.assertTrue(report["ok"])
                self.assertFalse(report["full_check"])
                self.assertEqual(report["model"], "speculation")
                self.assertEqual(report["kind"], expected)
                self.assertTrue(report["coverage_sha256"])
                digests.add(report["coverage_sha256"])
                self.assertEqual(
                    list(read_events(directory / f"source-{tag}.jsonl")), events
                )
                with self.assertRaises(FileExistsError):
                    export(events, directory, expected=expected)
            self.assertEqual(len(digests), 1)
            self.assertFalse(
                check_proof(
                    directory / "source-7",
                    against=directory / "source-8.jsonl",
                    coverage=plan,
                    require_coverage=True,
                ).ok
            )
            with self.assertRaisesRegex(ValueError, "coverage"):
                export(
                    [*ACCEPT[:-1], COPY | {"source_generation": 9}],
                    directory,
                    expected="future_source",
                )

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
                        links = [c for c in proof["calls"] if c[0] == "extend"]
                        self.assertEqual(len(links), len(edges))
                        previous = 0
                        for i, (_, args, code) in enumerate(links):
                            node = path[i]
                            self.assertEqual(
                                args, [live, node, tree[node] + 1, previous]
                            )
                            self.assertIs(type(code), int)
                            if valid or i < len(links) - 1:
                                self.assertEqual(code, node + 1)
                            else:
                                self.assertEqual(code, 0)
                            previous = code
                        commits = [c for c in proof["calls"] if c[0] == "commit"]
                        if valid:
                            self.assertEqual(len(edges), size)
                            self.assertEqual(
                                commits,
                                [
                                    (
                                        "commit",
                                        [
                                            1,
                                            previous,
                                            1,
                                            8,
                                            live,
                                            0,
                                            0,
                                            8,
                                            8,
                                            8,
                                            8 + path[-1],
                                        ],
                                        2,
                                    )
                                ],
                            )
                        else:
                            self.assertFalse(commits)
                        total += 1
        self.assertEqual(total, 8407)

    def test_generation_order_and_u32_boundary(self):
        limit = 2**32 - 1
        for old, tag, valid, claim in [
            (7, 8, True, "7 < 8"),
            (8, 7, False, "Equal 8 (7 + 1)"),
            (7, 7, False, "Equal 7 7"),
            (7, 13, True, "7 < 13"),
            (limit - 1, limit, True, f"{limit - 1} < {limit}"),
            (limit, 0, False, f"Equal {limit} (0 + {limit})"),
        ]:
            with self.subTest(old=old, tag=tag):
                recording = [
                    e | {"generation": generation}
                    for generation in (old, tag)
                    for e in REJECT
                ]
                proof = analyze(recording)
                self.assertEqual(proof["kind"], "ok" if valid else "stale_generation")
                decisions = [c for c in proof["calls"] if c[0] == "newer"]
                self.assertEqual(decisions, [("newer", [old, tag], valid)])
                self.assertIn(claim, proof["goals"])
                if old > tag:
                    self.assertIn(f"{tag} < {old} + 1", proof["goals"])
                    self.assertNotIn(f"{tag} < {old}", proof["goals"])

    def test_phase_changes_and_terminal_selection(self):
        proof = analyze(FRESH)
        tracked = {"extend", "advance", "select", "commit"}
        self.assertEqual(
            [c for c in proof["calls"] if c[0] in tracked],
            [
                ("advance", [0, 0, 0], 2),
                ("extend", [4, 0, 0, 0], 1),
                ("extend", [4, 2, 1, 1], 3),
                ("advance", [0, 0, 3], 1),
                ("advance", [1, 1, 3], 2),
                ("commit", [1, 3, 1, 8, 4, 0, 0, 8, 8, 8, 10], 2),
                ("select", [1, 8, 3], 10),
            ],
        )
        self.assertIn("Equal (1 * 8 + 3) (10 + 1)", proof["goals"])
        # A root can occur anywhere in a forest. Its physical slot may
        # also be zero, distinct from an empty terminal code.
        root = VERIFY | {"row": 0, "parents": [-1, -1, 1]}
        for node in (0, 1):
            proof = analyze(
                [
                    root,
                    RESOLVE | {"row": 0, "accepted": [node]},
                    COPY | {"row": 0, "slot": node},
                ]
            )
            self.assertEqual(proof["kind"], "ok")
            self.assertIn(("select", [0, 8, node + 1], node), proof["calls"])

    def test_no_commit_after_rejection_or_duplicate_action(self):
        for slot, live in [
            (7, False),
            (8, True),
            (11, True),
            (12, False),
            (2**64 - 1, False),
        ]:
            proof = analyze([*REJECT, COPY | {"slot": slot}])
            self.assertEqual(
                proof["kind"], "rolled_back" if live else "unexpected_copy"
            )
            self.assertIn(("advance", [2, 1, 0], 3), proof["calls"])
            self.assertIn(("live_slot", [1, 8, 4, slot], live), proof["calls"])
            self.assertIn(
                ("commit", [2, 0, 1, 8, 4, 0, 0, 8, 8, 8, slot], 3),
                proof["calls"],
            )
            self.assertFalse(any(c[0] == "select" for c in proof["calls"]))
        for events, args in [
            ([VERIFY, RESOLVE, RESOLVE], [1, 0, 3]),
            ([*ACCEPT, COPY], [2, 1, 3]),
            ([*REJECT, RESOLVE], [2, 0, 0]),
        ]:
            self.assertIn(("advance", args, 3), analyze(events)["calls"])

    def test_commit_requires_same_identity_tag_and_terminal_slot(self):
        for fields, kind in [
            ({"request": "r1"}, "wrong_request"),
            ({"generation": 7}, "stale_generation"),
            ({"source_generation": 7}, "stale_source"),
            ({"source_generation": 9}, "future_source"),
            ({"slot": 8}, "slot"),
            ({"slot": 9}, "rolled_back"),
            ({"slot": 12}, "padding"),
            ({"slot": 2**64 - 1}, "wrong_row"),
        ]:
            with self.subTest(fields=fields):
                event = COPY | fields
                proof = analyze([VERIFY, RESOLVE, event])
                self.assertEqual(proof["kind"], kind)
                commits = [c for c in proof["calls"] if c[0] == "commit"]
                actor = int(event["request"] != VERIFY["request"])
                expected = [
                    1,
                    3,
                    1,
                    8,
                    4,
                    0,
                    actor,
                    8,
                    event["generation"],
                    event["source_generation"],
                    event["slot"],
                ]
                self.assertEqual(commits, [("commit", expected, 3)])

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
                    self.assertFalse(any(c[0] == "commit" for c in result["calls"]))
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
