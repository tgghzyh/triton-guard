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

    verdict = bind(events, take)
    if next(stream, None) is not None:
        raise ValueError("unused call")
    return verdict


def analyze(events):
    proof = extract(events)
    if proof["kind"] != "incomplete":
        actual = audit(events, proof["calls"])
        if actual != (proof["kind"], proof["step"]):
            raise AssertionError(
                f"independent diagnosis {actual} disagrees with {proof}"
            )
    return proof


def ancestry(parents, end):
    """Follow parents back from the copied node, independently of path order."""
    chain = []
    while end >= 0:
        chain.append(end)
        end = parents[end]
    return chain[::-1]


class TestSpeculationModel(unittest.TestCase):
    def test_rejected_draft_still_binds_row_width_and_every_parent(self):
        original = analyze(REJECT)["calls"]
        self.assertEqual(original[0], ("open_round", [0, 0, 0, 8, 1, 8, 8, 4], 8))
        self.assertEqual(
            original[1:5],
            [
                ("draft_parent", [4, 0, 0], True),
                ("draft_parent", [4, 1, 1], True),
                ("draft_parent", [4, 2, 1], True),
                ("draft_parent", [4, 3, 3], True),
            ],
        )
        for events in (
            [e | {"row": 42} for e in REJECT],
            [VERIFY | {"capacity": 9}, REJECT[1]],
            [VERIFY | {"parents": [-1, 0, 1, 2]}, REJECT[1]],
        ):
            self.assertNotEqual(original, analyze(events)["calls"])
            with self.assertRaises(ValueError):
                audit(events, original)
        # A valid accepted path does not excuse a self-parent elsewhere.
        with self.assertRaises(ValueError):
            analyze([VERIFY | {"parents": [-1, 1, 0, 2]}, RESOLVE, COPY])

    def test_each_reuse_and_eof_retires_the_previous_row(self):
        other = [e | {"row": 0, "request": "r1", "generation": 0} for e in REJECT]
        interleaved = [VERIFY, *other, RESOLVE, COPY]
        next_row = [e | {"generation": 10} for e in REJECT]
        proof = analyze([*interleaved, *next_row])
        updates = [c for c in proof["calls"] if c[0] in {"open_round", "finish_round"}]
        self.assertEqual(
            updates,
            [
                ("open_round", [0, 0, 0, 8, 1, 8, 8, 4], 8),
                ("open_round", [0, 0, 0, 0, 0, 8, 8, 4], 0),
                ("finish_round", [2, 3, 2, 1], True),
                ("open_round", [1, 2, 8, 10, 1, 8, 8, 4], 8),
                ("finish_round", [2, 0, 0, 0], True),
                ("finish_round", [2, 0, 0, 0], True),
            ],
        )
        # A repeated generation is stale even when a copy is outstanding.
        proof = analyze([VERIFY, RESOLVE, VERIFY])
        self.assertEqual(proof["kind"], "stale_generation")
        self.assertIn(("finish_round", [1, 3, 2, 0], False), proof["calls"])
        self.assertIn(
            ("open_round", [1, 1, 8, 8, 1, 8, 8, 4], 2**64 - 1), proof["calls"]
        )

    def test_rejected_paths_keep_physical_identity_through_retirement(self):
        other = [event | {"row": 0} for event in REJECT]
        first = [VERIFY, other[0], REJECT[1], other[1]]
        swapped = [VERIFY, other[0], other[1], REJECT[1]]
        calls = analyze(first)["calls"]
        self.assertEqual(
            [c for c in calls if c[0] == "round_issue"],
            [
                ("round_issue", [8, 1, 8, 0, 0, 8, 8, 0, 0, 0], 0),
                ("round_issue", [0, 0, 8, 0, 0, 8, 8, 0, 0, 0], 0),
                ("round_issue", [8, 1, 8, 0, 0, 8, 8, 2, 2, 0], 0),
                ("round_issue", [0, 0, 8, 0, 0, 8, 8, 2, 2, 0], 0),
            ],
        )
        self.assertNotEqual(calls, analyze(swapped)["calls"])
        with self.assertRaises(ValueError):
            audit(swapped, calls)
        maximum = 2**32 - 1
        events = [event | {"row": maximum} for event in REJECT]
        events[0]["capacity"] = maximum
        checked = [c for c in analyze(events)["calls"] if c[0] == "round_issue"]
        self.assertEqual([c[1][0] for c in checked], [maximum * maximum] * 2)

    def test_identity_precedes_phase_and_address(self):
        bad = COPY | {"request": "r1", "slot": 0, "source_generation": 7}
        for events, code, kind in [
            ([*ACCEPT, bad | {"generation": 7}], 2, "stale_generation"),
            ([*ACCEPT, bad], 4, "wrong_request"),
            ([*ACCEPT, bad | {"request": "r0"}], 6, "duplicate_copy"),
            ([*REJECT, COPY], 7, "rolled_back"),
            ([VERIFY, RESOLVE, RESOLVE | {"accepted": [100]}], 5, "duplicate_resolve"),
            ([VERIFY, RESOLVE, VERIFY | {"request": "r1"}], 2, "stale_generation"),
        ]:
            result = analyze(events)
            self.assertEqual(result["kind"], kind)
            calls = result["calls"]
            i = max(i for i, call in enumerate(calls) if call[0] == "round_issue")
            name, args, answer = calls[i]
            self.assertEqual(answer, code)
            with self.assertRaises(ValueError):
                audit(events, [*calls[:i], (name, args, 0), *calls[i + 1 :]])

    def test_copy_issue_prioritizes_address_even_with_missing_or_stale_tag(self):
        for events, slot, observed, seen, code, kind in [
            (REJECT, 0, 0, 0, 5, "unexpected_copy"),
            (REJECT, 12, 2**32, 0, 5, "unexpected_copy"),
            (REJECT, 8, 1, 0, 4, "rolled_back"),
            (ACCEPT[:2], 7, 0, 0, 1, "wrong_row"),
            (ACCEPT[:2], 12, 2**32, 0, 2, "padding"),
            (ACCEPT[:2], 8, 1, 1, 3, "slot"),
            (ACCEPT[:2], 9, 2, 0, 4, "rolled_back"),
        ]:
            terminal = 0 if events is REJECT else 3
            for source in (None, 0, 7, 8, 9, 2**32 - 1):
                recording = [
                    *events,
                    COPY | {"slot": slot, "source_generation": source},
                ]
                result = analyze(recording)
                self.assertEqual(result["kind"], kind)
                args = [
                    terminal,
                    observed,
                    seen,
                    8,
                    int(source is not None),
                    source or 0,
                ]
                calls = result["calls"]
                index = calls.index(("copy_issue", args, code))
                with self.assertRaises(ValueError):
                    audit(
                        recording,
                        [*calls[:index], ("copy_issue", args, 7), *calls[index + 1 :]],
                    )
        for source, code, kind in [
            (7, 7, "stale_source"),
            (8, 0, "ok"),
            (9, 8, "future_source"),
        ]:
            result = analyze([VERIFY, RESOLVE, COPY | {"source_generation": source}])
            self.assertEqual(result["kind"], kind)
            self.assertIn(
                ("copy_issue", [3, 3, 0, 8, 1, source], code), result["calls"]
            )

    def test_exact_diagnostics_for_every_copy_region(self):
        for slot, code, kind in (
            (7, 0, "wrong_row"),
            (8, 1, "slot"),
            (9, 2, "rolled_back"),
            (10, 3, "ok"),
            (11, 4, "rolled_back"),
            (12, 2**32, "padding"),
            (15, 2**32, "padding"),
            (16, 0, "wrong_row"),
            (2**64 - 1, 0, "wrong_row"),
        ):
            events = [VERIFY, RESOLVE, COPY | {"slot": slot}]
            result = analyze(events)
            calls = result["calls"]
            self.assertEqual(result["kind"], kind)
            self.assertIn(("location", [1, 8, 4, slot], code), calls)
            seen = [c for c in calls if c[0] == "path_seen"]
            if kind in {"slot", "rolled_back"}:
                self.assertEqual(
                    seen,
                    [
                        ("path_seen", [0, 1, code], code == 1),
                        ("path_seen", [int(code == 1), 3, code], code == 1),
                    ],
                )
            else:
                self.assertFalse(seen)
            for i, (command, args, value) in enumerate(calls):
                if command not in {"path_seen", "location"}:
                    continue
                changed = not value if type(value) is bool else value + 1
                with self.assertRaises(ValueError):
                    audit(
                        events, [*calls[:i], (command, args, changed), *calls[i + 1 :]]
                    )
            if kind != "ok":
                for source in (None, 7, 9):
                    conflicting = [
                        VERIFY,
                        RESOLVE,
                        events[-1] | {"source_generation": source},
                    ]
                    self.assertEqual(analyze(conflicting)["kind"], kind)

    def test_early_budget_guards_for_expanding_inputs(self):
        with patch("triton_guard.speculation_model._LIMIT", 8):
            for events in (
                [VERIFY | {"parents": [-1] * 9, "capacity": 9}, REJECT[1]],
                [VERIFY, RESOLVE | {"accepted": [0] * 9}],
                [*ACCEPT] * 3,
                FRESH,
                [VERIFY, RESOLVE, COPY | {"slot": 9}],
            ):
                with self.assertRaisesRegex(ValueError, "too many speculative"):
                    extract(events)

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
            self.assertIn(
                (
                    "copy",
                    [1, 8, 2, 8, copy["source_generation"], 10],
                    copy["verdict"] == "ok",
                ),
                result["calls"],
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
        self.assertEqual(result["calls"][-2], ("edge_issue", [4, 3, 3, 2], 2))
        self.assertEqual(result["calls"][-1], ("edge", [4, 3, 3, 2], False))
        self.assertIn("2 < 3", result["goals"])
        for node in (4, 2**32 - 1):
            result = analyze([VERIFY, RESOLVE | {"accepted": [node]}])
            self.assertEqual(result["kind"], "node")
            self.assertEqual(result["calls"][-2], ("edge_issue", [4, node, 0, 0], 1))
            self.assertEqual(result["calls"][-1], ("edge", [4, node, 0, 0], False))

    def test_state_rejects_selection_substitution_and_reuse_before_copy(self):
        rows = [
            VERIFY,
            RESOLVE,
            COPY,
            *[event | {"generation": 10} for event in REJECT],
        ]
        proof = analyze(rows)
        indexed = [
            (i, args, value)
            for i, (cmd, args, value) in enumerate(proof["calls"])
            if cmd == "round_chain"
        ]
        self.assertEqual(
            [divmod(word, 2**32) for _, _, word in indexed],
            [(8, 0), (8, 3), (8, 2**32 - 2), (10, 0), (10, 2**32 - 2)],
        )
        for (_, _, word), (_, args, _) in itertools.pairwise(indexed):
            self.assertEqual(args[0], word)
        for i, args, word in indexed:
            calls = proof["calls"].copy()
            calls[i] = ("round_chain", args, word + 1)
            with self.assertRaises(ValueError):
                audit(rows, calls)
        stale = analyze([VERIFY, RESOLVE, VERIFY])
        self.assertEqual(stale["calls"][-1][0], "round_chain")
        self.assertEqual(stale["calls"][-1][2], 2**64 - 1)
        for events in ([*ACCEPT, COPY], [*REJECT, RESOLVE], [*REJECT, COPY]):
            proof = analyze(events)
            self.assertEqual(
                [v for c, _, v in proof["calls"] if c == "round_chain"][-1], 2**64 - 1
            )

    def test_complete_rejection_and_duplicate_actions(self):
        result = analyze(REJECT)
        self.assertEqual(result["kind"], "ok")
        self.assertEqual(
            result["calls"][-4:],
            [
                ("resolution", [0, 0], True),
                ("round_chain", [8 << 32, 1, 1, 1, 2, 8, 8, 0, 0, 1, 0], (9 << 32) - 2),
                ("round_issue", [8, 1, 8, 0, 0, 8, 8, 2, 2, 0], 0),
                ("finish_round", [2, 0, 0, 0], True),
            ],
        )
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
