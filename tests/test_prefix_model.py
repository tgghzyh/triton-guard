"""Compare the indexed prefix checker with literal sets of physical slots."""

import unittest
from itertools import permutations
from pathlib import Path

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


class TestPrefixModel(unittest.TestCase):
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
        self.assertEqual(commands(result, "transition")[-1][0][-1], 5)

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
            self.assertEqual(result["kind"], "prefix_overwrite")
            self.assertIn("slot 4", result["detail"])
            self.assertIn("r2 at step 10", result["detail"])
            self.assertEqual(commands(result, "transition")[-1][0][-1], 3)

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
        self.assertEqual(len(result["calls"]), 3)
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
                    result = analyze(list(read_events(path)))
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
                            result = analyze([old, writer, resumed])
                            self.assertEqual(result["kind"], kind)
                            if kind == "prefix_overwrite":
                                self.assertIn(f"slot {writes[0]}", result["detail"])
                                self.assertEqual(
                                    commands(result, "transition")[0][0][-1],
                                    len(writes),
                                )
        self.assertEqual(sum(counts.values()), 720)
        self.assertTrue(all(counts.values()))
