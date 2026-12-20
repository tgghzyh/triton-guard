import unittest
from itertools import product

from triton_guard.speculative import check_speculative


class TestSpeculative(unittest.TestCase):
    def test_padded_mamba_tree(self):
        # The second request ends at node 2, even though node 3 was verified.
        inputs = dict(
            parents=[[-1, 0, 0, 2], [-1, 0, 0, 2]],
            accepted=[[0, 2, 3], [0, 2]],
            capacity=8,
        )
        good = check_speculative(**inputs, committed_slots=[3, 10])
        self.assertTrue(good)
        self.assertIsNone(good.require_ok())
        bad = check_speculative(**inputs, committed_slots=[3, 6])
        self.assertFalse(bad)
        self.assertEqual(
            bad.as_dict(),
            dict(
                ok=False,
                kind="wrong_row",
                row=1,
                step=1,
                node=2,
                expected=10,
                actual=6,
                live_candidates=4,
            ),
        )
        with self.assertRaisesRegex(ValueError, "expected source slot 10, got 6"):
            bad.require_ok()
        for observed, kind in [(11, "slot"), (12, "padding"), (-1, "missing_copy")]:
            with self.subTest(observed=observed):
                report = check_speculative(**inputs, committed_slots=[3, observed])
                self.assertEqual((report.kind, report.row), (kind, 1))

    def test_remapped_rows_and_full_rejection(self):
        inputs = dict(
            parents=[[-1, -1, 1], [-1], []],
            accepted=[[1, 2], [], []],
            capacity=4,
            cache_rows=[8, 1, 6],
        )
        self.assertTrue(check_speculative(**inputs, committed_slots=[34, -1, -1]))
        report = check_speculative(**inputs, committed_slots=[34, 4, -1])
        self.assertEqual((report.kind, report.row), ("unexpected_copy", 1))
        self.assertEqual((report.expected, report.actual), (-1, 4))
        self.assertIsNone(report.node)
        self.assertTrue(
            check_speculative(
                parents=[[-1], [-1, 0]],
                accepted=[[], []],
                capacity=2,
                committed_slots=[-1, -1],
            )
        )

    def test_broken_path_with_correct_last_slot(self):
        for path, step, parent, seen in [
            ([0, 1, 3], 2, 2, 1),  # Switching branches.
            ([0, 3], 1, 2, 0),  # Skipping the parent.
            ([2, 3], 0, 0, -1),  # Starting below the root.
            ([0, 2, 2, 3], 2, 0, 2),  # Reusing a node.
        ]:
            with self.subTest(path=path):
                result = check_speculative(
                    parents=[[-1, 0, 0, 2]],
                    accepted=[path],
                    capacity=4,
                    committed_slots=[3],
                )
                self.assertEqual((result.kind, result.step), ("path", step))
                self.assertEqual((result.expected, result.actual), (parent, seen))

    def test_non_live_node_cannot_be_accepted(self):
        for node in (-1, 1, 8):
            with self.subTest(node=node):
                result = check_speculative(
                    parents=[[-1]],
                    accepted=[[node]],
                    capacity=8,
                    committed_slots=[node],
                )
                self.assertEqual(result.kind, "node")
                self.assertIn("outside [0, 1)", str(result))

    def test_malformed_plan_is_not_a_mismatch(self):
        inputs = dict(
            parents=[[-1], [-1]],
            accepted=[[0], [0]],
            committed_slots=[0, 3],
            capacity=3,
        )
        for update in (
            {"parents": [[-1], [-1, 2]]},
            {"parents": [[-1], [-1, 1]]},
            {"parents": [[-1], [-2]]},
            {"parents": [[-1], [-1, 0, 0, 2]]},
            {"cache_rows": [1, 1]},
            {"cache_rows": [-1, 0]},
            {"cache_rows": [0]},
            {"accepted": []},
            {"committed_slots": [0]},
            {"committed_slots": [-2, 3]},
            {"capacity": 0},
            {"parents": [], "accepted": [], "committed_slots": []},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                check_speculative(**(inputs | update))
        for update in (
            {"parents": [[-1], [False]]},
            {"parents": [[-1], None]},
            {"cache_rows": [0.0, 1]},
            {"committed_slots": [False, 3]},
            {"accepted": [[0], ""]},
            {"accepted": [[0], [1.0]]},
            {"capacity": True},
        ):
            with self.subTest(update=update), self.assertRaises(TypeError):
                check_speculative(**(inputs | update))

    def test_oracle_walks_backwards_from_each_possible_endpoint(self):
        # Enumerate every topologically ordered forest on up to three nodes.
        # Build the legal copies from the endpoint back to a root, independently
        # of the checker's forward edge comparisons and source-slot calculation.
        for live in range(4):
            capacity = live + 1
            physical_slots = list(range(capacity, 2 * capacity))
            for tree in product(*(range(-1, i) for i in range(live))):
                legal = {(): -1}
                for end in range(live):
                    node = end
                    reverse_path = []
                    while node != -1:
                        reverse_path.append(node)
                        node = tree[node]
                    legal[tuple(reversed(reverse_path))] = physical_slots[end]
                for size in range(live + 1):
                    for path in product(range(live), repeat=size):
                        for slot in range(-1, 2 * capacity):
                            result = check_speculative(
                                parents=[tree],
                                accepted=[path],
                                committed_slots=[slot],
                                capacity=capacity,
                                cache_rows=[1],
                            )
                            self.assertEqual(
                                result.ok, legal.get(path) == slot, (tree, path, slot)
                            )
