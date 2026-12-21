"""Compare the indexed prefix checker with literal sets of physical slots."""

import unittest
from itertools import permutations
from pathlib import Path

from triton_guard._binding import bind_calls
from triton_guard.prefix_model import analyze
from triton_guard.trace import read_events

ROOT = Path(__file__).resolve().parents[1]


def batch(step, *rows, size=4, blocks=8):
    return dict(
        version=1,
        step=step,
        block_size=size,
        num_blocks=blocks,
        requests=[name for name, _, _, _ in rows],
        prefix_lengths=[start for _, start, _, _ in rows],
        lengths=[end for _, _, end, _ in rows],
        block_table=[list(table) for _, _, _, table in rows],
        slot_mapping=[
            table[i // size] * size + i % size
            for _, start, end, table in rows
            for i in range(start, end)
        ],
    )


def sample(name):
    return list(read_events(ROOT / "examples" / f"{name}.jsonl"))


def commands(result, command):
    return [
        (args, expected) for name, args, expected in result["calls"] if name == command
    ]


def audit(events, calls):
    return bind_calls(
        "prefix", events, [(name, tuple(args), value) for name, args, value in calls]
    )


class TestPrefixModel(unittest.TestCase):
    def test_step_length_chain_across_interleaving_and_block_change(self):
        events = [
            batch(0, ("r0", 0, 1, [0])),
            batch(1, ("r1", 0, 1, [1])),
            batch(2, ("r0", 1, 2, [0])),
            batch(3, ("r0", 2, 2, [2])),
        ]
        result = analyze(events)
        calls = result["calls"]
        self.assertEqual(audit(events, calls), ("page_changed", 3))
        word = (2 << 32) + 2
        self.assertEqual(
            commands(result, "prefix_chain"),
            [
                ([1, 0, 0, 0, 2, 1, 1, 1, 2, 0, 0], word),
                ([word, 0, 0, 2, 3, 2, 2, 2, 2, 1, 0], word),
            ],
        )
        for i, (cmd, args, value) in enumerate(calls):
            if cmd in ("prefix_chain", "prefix_entry"):
                altered = calls.copy()
                altered[i] = (cmd, args, value + 1)
                with self.assertRaises(ValueError):
                    audit(events, altered)

    def test_prefix_chain_preserves_full_u64_domain(self):
        limit = 2**32 - 1
        events = [
            batch(limit - 1, ("r0", limit, limit, [0]), size=limit),
            batch(limit, ("r0", limit, limit, [0]), size=limit),
        ]
        result = analyze(events)
        self.assertEqual(audit(events, result["calls"]), ("ok", None))
        self.assertEqual(commands(result, "prefix_chain")[0][1], 2**64 - 1)

    def test_replay_links_earlier_results_to_later_inputs(self):
        events = [
            batch(0, ("r0", 0, 6, [1, 2])),
            batch(1, ("r1", 2, 6, [1, 2])),
            batch(2, ("r0", 6, 6, [1, 2])),
        ]
        calls = analyze(events)["calls"]
        audit(events, calls)
        for name in (
            "protect",
            "mapped",
            "ordered",
            "extent",
            "remaps",
            "page",
            "conflict",
            "slot",
            "hits",
            "earlier",
            "diagnosis",
            "transition",
        ):
            with self.subTest(name=name):
                changed = calls.copy()
                i = next(i for i, call in enumerate(calls) if call[0] == name)
                _, args, value = calls[i]
                changed[i] = name, args, not value if type(value) is bool else value + 1
                with self.assertRaisesRegex(ValueError, "prefix|Rattle"):
                    audit(events, changed)
        for invalid in (calls[1:], calls[::-1], calls + calls[-1:]):
            with self.assertRaisesRegex(ValueError, "Rattle"):
                audit(events, invalid)

    def test_equal_physical_destination_distinct_logical_positions(self):
        events = sample("prefix-model")
        changed = sample("prefix-model")
        changed[2] = batch(2, ("r1", 6, 7, [4, 1]))
        self.assertEqual(events[2]["slot_mapping"], changed[2]["slot_mapping"])
        expected = [
            ([2, 2, 3, 0, 4, 2, 1, 8, 2, 6], True),
            ([6, 6, 7, 1, 4, 2, 1, 8, 2, 6], True),
        ]
        for trace, request in zip((events, changed), expected, strict=True):
            result = analyze(trace)
            self.assertEqual(audit(trace, result["calls"]), ("ok", None))
            self.assertEqual(commands(result, "mapped")[6], request)
        calls = analyze(events)["calls"]
        index = next(
            i
            for i, (name, args, _) in enumerate(calls)
            if name == "mapped" and args == expected[0][0]
        )
        calls[index] = ("mapped", *expected[1])
        with self.assertRaisesRegex(ValueError, "Rattle"):
            audit(events, calls)

    def test_union_of_cached_prefixes_and_cross_row_order(self):
        events = [
            batch(0, ("r0", 2, 3, [2]), ("r1", 1, 1, [2]), ("r2", 0, 2, [0])),
            batch(1, ("r0", 3, 4, [2])),
        ]
        result = analyze(events)
        self.assertEqual(audit(events, result["calls"]), ("ok", None))
        self.assertEqual(
            commands(result, "protect"),
            [
                ([0, 2, 0, 4], 2),
                ([2, 1, 0, 4], 2),
                ([0, 0, 0, 4], 0),
                ([0, 3, 0, 4], 3),
            ],
        )
        self.assertEqual(commands(result, "ordered"), [([0, 1], True), ([1, 10], True)])
        self.assertEqual(
            [args[-2:] for args, _ in commands(result, "mapped")],
            [[2, 10], [0, 0], [0, 1], [3, 11]],
        )
        # A cached prefix in a later row can prohibit an earlier write.
        events[0] = batch(0, ("r0", 2, 3, [2]), ("r1", 3, 3, [2]))
        self.assertEqual(analyze(events)["kind"], "incomplete")
        # Duplicate writes remain invalid, even when rows are spaced apart.
        events[0] = batch(0, ("r0", 0, 1, [2]), ("r1", 0, 1, [3]), ("r2", 0, 1, [2]))
        self.assertEqual(analyze(events)["kind"], "incomplete")

    def test_tail_writes_after_first_failed_resume(self):
        events = sample("prefix-model-bad") + [batch(5, ("r3", 0, 2, [2]))]
        result = analyze(events)
        calls = result["calls"]
        self.assertEqual(audit(events, calls), ("prefix_overwrite", 4))
        self.assertEqual(
            len(commands(result, "mapped")), sum(len(e["slot_mapping"]) for e in events)
        )
        self.assertEqual(commands(result, "ordered")[-1], ([8, 9], True))
        index = max(i for i, call in enumerate(calls) if call[0] == "mapped")
        with self.assertRaisesRegex(ValueError, "Rattle"):
            audit(events, calls[:index] + calls[index + 1 :])
        # Reporting an unrelated failure at the same step must fail, too.
        index = max(i for i, call in enumerate(calls) if call[0] == "diagnosis")
        self.assertEqual(calls[index], ("diagnosis", [6, 6, 0, 1], 3))
        calls[index] = ("diagnosis", [6, 6, 0, 1], 2)
        with self.assertRaisesRegex(ValueError, "prefix"):
            audit(events, calls)

    def test_adjacent_slots_near_u64_limit(self):
        limit = 2**32 - 1
        events = [
            batch(0, ("r0", limit - 2, limit, [limit - 1]), size=limit, blocks=limit),
            batch(1, ("r0", limit, limit, [limit - 1]), size=limit, blocks=limit),
        ]
        result = analyze(events)
        self.assertEqual(audit(events, result["calls"]), ("ok", None))
        self.assertEqual(
            commands(result, "ordered"), [([limit**2 - 2, limit**2 - 1], True)]
        )
        self.assertEqual(commands(result, "mapped")[-1][0][-1], limit**2 - 1)

    def test_first_hit_inside_partial_page_across_pause(self):
        for name, kind, hit in (
            ("prefix-model", "ok", 0),
            ("prefix-model-bad", "prefix_overwrite", 1),
        ):
            with self.subTest(name=name):
                result = analyze(sample(name))
                self.assertEqual(result["kind"], kind)
                self.assertEqual(
                    commands(result, "transition"),
                    [
                        ([0, 1, 3, 3, 6, 0, 0], True),
                        ([1, 4, 6, 6, 9, 0, hit], not hit),
                    ],
                )
                self.assertEqual(
                    commands(result, "conflict"),
                    [([4, 2 - hit, 3, 2, 1, 1, 1, 0, 1, 1, 2, 4], bool(hit))],
                )
                self.assertEqual(commands(result, "slot"), [([1, 4, 2 - hit], 6 - hit)])
                self.assertEqual(commands(result, "hits"), [([0, 2 - hit, 3, 2], hit)])
                self.assertEqual(
                    commands(result, "earlier"), [([4, 0, 2, 0], True)] if hit else []
                )
                self.assertIn("Equal (6 + 3) 9", result["goals"])
                self.assertIn(f"Equal (1 * 4 + {2 - hit}) {6 - hit}", result["goals"])

    def test_first_write_is_chronological_not_logical(self):
        # The earlier write hits the second logical page. The later write
        # overwrites all of the first page, which is inspected first.
        events = sample("prefix-model-bad")
        events[3] = batch(3, ("r2", 0, 4, [3]))
        result = analyze(events)
        self.assertEqual(result["step"], 4)
        self.assertIn("slot 5", result["detail"])
        self.assertIn("r1 at step 2", result["detail"])
        self.assertEqual(
            commands(result, "hits"), [([0, 0, 4, 4], 4), ([4, 1, 3, 2], 5)]
        )
        self.assertEqual(
            commands(result, "earlier"), [([4, 0, 3, 0], True), ([3, 0, 2, 0], True)]
        )
        self.assertIn("Equal (4 + 2) (5 + 1)", result["goals"])
        self.assertEqual(commands(result, "transition")[-1][0][-1], 5)

    def test_repeated_writes_count_each_hit_but_keep_first_witness(self):
        last = 2**32 - 1
        events = [
            batch(last - 4, ("r0", 0, 2, [2])),
            batch(last - 3, ("r1", 1, 3, [2])),
            batch(last - 2, ("r2", 2, 4, [2])),
            batch(last - 1, ("r3", 0, 4, [2])),
            batch(last, ("r0", 2, 3, [2])),
        ]
        result = analyze(events)
        self.assertEqual(result["kind"], "prefix_overwrite")
        self.assertIn("slot 9", result["detail"])
        self.assertEqual(
            commands(result, "hits"),
            [([0, 1, 3, 2], 1), ([1, 2, 4, 2], 1), ([1, 0, 4, 2], 3)],
        )
        self.assertEqual(
            commands(result, "earlier"),
            [([last, 0, last - 3, 0], True), ([last - 3, 0, last - 1, 0], False)],
        )
        self.assertEqual(commands(result, "transition")[0][0][-1], 3)

    def test_within_a_step_use_recorded_slot_order(self):
        for rows in [
            [("r2", 0, 5, [1, 3])],
            [("r2", 0, 1, [1]), ("r3", 0, 2, [3])],
        ]:
            events = [
                batch(9, ("r0", 0, 6, [3, 1])),
                batch(10, *rows),
                batch(11, ("r0", 6, 7, [3, 1])),
            ]
            result = analyze(events)
            audit(events, result["calls"])
            self.assertEqual(result["kind"], "prefix_overwrite")
            self.assertIn("slot 4", result["detail"])
            self.assertIn("r2 at step 10", result["detail"])
            self.assertEqual(commands(result, "transition")[-1][0][-1], 3)
            first = 4 if len(rows) == 1 else 1
            self.assertEqual(
                commands(result, "earlier"),
                [([11, 0, 10, first], True), ([10, first, 10, 0], True)],
            )

    def test_missing_mapping_is_distinct_from_physical_page_zero(self):
        result = analyze(
            [
                batch(0, ("r0", 0, 10, [1, 0, 2])),
                batch(1, ("r0", 1, 2, [5])),
            ]
        )
        self.assertEqual(result["kind"], "prefix_length")
        self.assertEqual(
            commands(result, "remaps"),
            [([0, 1, 5, 1], 1), ([1, 0, 0, 0], 2), ([2, 2, 0, 0], 3)],
        )
        self.assertEqual(
            commands(result, "transition"), [([0, 1, 10, 1, 2, 3, 0], False)]
        )

    def test_remap_and_truncation_precede_overlap(self):
        events = sample("prefix-model-bad")
        events[-1] = batch(4, ("r0", 6, 9, [5, 1, 2]))
        result = analyze(events)
        self.assertEqual(result["kind"], "page_changed")
        self.assertIn(([3, 5, 4, 3], False), commands(result, "page"))
        self.assertEqual(
            commands(result, "transition")[-1], ([1, 4, 6, 6, 9, 1, 1], False)
        )
        for start in [0, 2, 7]:
            table = [3] if start < 4 else [3, 1]
            events[-1] = batch(4, ("r0", start, start + 1, table))
            result = analyze(events)
            audit(events, result["calls"])
            self.assertEqual(result["kind"], "prefix_length")
            self.assertFalse(commands(result, "transition")[-1][1])

    def test_reordering_and_equal_alias_suffixes(self):
        events = [
            batch(4, ("r1", 0, 2, [1]), ("r2", 0, 1, [2])),
            batch(5, ("r01", 1, 2, [1])),
            batch(6, ("r2", 1, 2, [2]), ("r1", 2, 3, [1])),
        ]
        result = analyze(events)
        self.assertEqual(result["kind"], "prefix_overwrite")
        self.assertEqual([v for _, v in commands(result, "transition")], [True, False])
        self.assertEqual(commands(result, "conflict")[0][0][7:9], [0, 2])
        self.assertIn("r01 at step 5", result["detail"])

    def test_multi_page_prefix_never_expands_cached_tokens(self):
        size = 2**31
        events = [
            batch(1, ("r0", 2**32 - 2, 2**32 - 2, [0, 4]), size=size),
            batch(2, ("r0", 2**32 - 2, 2**32 - 1, [0, 4]), size=size),
        ]
        result = analyze(events)
        self.assertEqual(result["kind"], "ok")
        self.assertEqual(len(result["calls"]), 15)
        self.assertEqual(len(commands(result, "protect")), 4)
        self.assertEqual(len(commands(result, "mapped")), 1)
        self.assertEqual(
            commands(result, "extent"),
            [([2 * size - 2, 0, size], size), ([2 * size - 2, size, size], size - 2)],
        )
        self.assertEqual(commands(result, "page")[1], ([4, 4, size, size - 3], True))
        events[-1]["step"] = 2**32
        events[0]["step"] = 2**32 - 1
        with self.assertRaisesRegex(ValueError, "u32"):
            analyze(events)

    def test_no_vacuous_or_partial_pass(self):
        cases = [
            sample("prefix-overwrite")[:2],
            [batch(0, ("r0", 0, 0, [])), batch(1, ("r0", 0, 1, [1]))],
            sample("prefix-overwrite") + [batch(4, ("r2", 0, 1, [4]))],
            sample("prefix-overwrite") + [batch(3, ("r2", 0, 1, [4]), blocks=9)],
            sample("prefix-overwrite")
            + [batch(3, ("r2", 0, 1, [4])) | {"slot_mapping": [17]}],
            [
                batch(0, ("r0", 0, 1, [0])),
                batch(1, ("r0", 1, 2, [0]), ("r1", 0, 1, [0])),
            ],
        ]
        for rows in cases:
            result = analyze(rows)
            self.assertEqual(result["kind"], "incomplete")
            self.assertFalse(result["goals"])
            self.assertFalse(result["calls"])
        for malformed in (
            [],
            sample("prefix-overwrite") + [{}],
            [batch(0, ("r0", 0, 1, [0])) | {"step": False}],
        ):
            with self.assertRaises(ValueError):
                analyze(malformed)

    def test_read_only_shared_page_and_duplicate_mapping(self):
        events = [
            batch(0, ("r0", 6, 6, [2, 2]), ("r1", 4, 5, [2, 3])),
            batch(1, ("r2", 0, 3, [2])),
            batch(2, ("r0", 6, 6, [2, 2])),
        ]
        result = analyze(events)
        self.assertEqual(result["kind"], "prefix_overwrite")
        self.assertEqual(len(commands(result, "conflict")), 1)
        self.assertEqual(commands(result, "transition")[0][0][-1], 3)

    def test_bundled_recordings(self):
        for name, resumes in (("short", 44), ("boundary", 46)):
            for capture in range(10):
                path = ROOT / f"docs/results/vllm-{name}/capture-{capture}.jsonl"
                with self.subTest(capture=path.name, workload=name):
                    events = list(read_events(path))
                    result = analyze(events)
                    audit(events, result["calls"])
                    self.assertEqual(result["kind"], "ok")
                    self.assertEqual(len(commands(result, "transition")), resumes)

    def test_all_small_two_page_combinations(self):
        # Enumerate one complete and one partial or complete old page.
        # The writer may cross a page boundary while the owner pauses.
        tables = list(permutations(range(3), 2))
        counts = {"ok": 0, "page_changed": 0, "prefix_overwrite": 0}
        for used in (3, 4):
            old = batch(0, ("r0", 0, used, [0, 1]), size=2)
            live = set(old["slot_mapping"])
            for pages in tables:
                for a in range(4):
                    for b in range(a + 1, 5):
                        writer = batch(1, ("r1", a, b, pages[: (b + 1) // 2]), size=2)
                        writes = [
                            slot for slot in writer["slot_mapping"] if slot in live
                        ]
                        for now in tables:
                            resumed = batch(2, ("r0", used, used, now), size=2)
                            mapped = batch(2, ("r0", 0, used, now), size=2)[
                                "slot_mapping"
                            ]
                            kind = (
                                "page_changed"
                                if old["slot_mapping"] != mapped
                                else "prefix_overwrite"
                                if writes
                                else "ok"
                            )
                            counts[kind] += 1
                            events = [old, writer, resumed]
                            result = analyze(events)
                            self.assertEqual(
                                audit(events, result["calls"]),
                                (kind, None if kind == "ok" else 2),
                            )
                            self.assertEqual(result["kind"], kind)
                            retained = {
                                x
                                for x, y in zip(
                                    old["slot_mapping"], mapped, strict=True
                                )
                                if x == y
                            }
                            hits = sum(x in retained for x in writer["slot_mapping"])
                            remaps = sum(x != y for x, y in enumerate(now))
                            self.assertEqual(
                                commands(result, "transition")[0][0][-2:],
                                [remaps, hits],
                            )
                            if kind == "prefix_overwrite":
                                self.assertIn(f"slot {writes[0]}", result["detail"])
                                self.assertEqual(
                                    commands(result, "transition")[0][0][-1],
                                    len(writes),
                                )
        self.assertEqual(sum(counts.values()), 720)
        self.assertTrue(all(counts.values()))
