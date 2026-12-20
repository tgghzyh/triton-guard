import random
import unittest

from triton_guard.paged import PagedKVCheck, check_paged_kv


class TestPagedKV(unittest.TestCase):
    def test_append_across_page_boundary(self):
        batch = dict(
            block_table=[[1, 3, -1], [0, 2, 99]],
            lengths=[6, 5],
            prefix_lengths=[3, 4],
            block_size=4,
            num_blocks=4,
        )
        result = check_paged_kv(**batch, slot_mapping=[7, 12, 13, 8])
        self.assertTrue(result)
        self.assertIsInstance(result, PagedKVCheck)
        self.assertTrue(result.as_dict()["ok"])
        self.assertIsNone(result.require_ok())
        wrong = check_paged_kv(**batch, slot_mapping=[7, 8, 9, 8])
        self.assertEqual(wrong.kind, "slot")
        self.assertEqual((wrong.row, wrong.token, wrong.logical_block), (0, 4, 1))
        self.assertEqual((wrong.slot_index, wrong.expected, wrong.actual), (1, 12, 8))
        with self.assertRaisesRegex(ValueError, "row 0, token 4.*expected slot 12"):
            wrong.require_ok()

    def test_shared_prefix_and_inactive_rows(self):
        self.assertTrue(
            check_paged_kv(
                block_table=[[2, 5], [], [2, 1], [2]],
                lengths=[6, 0, 8, 4],
                prefix_lengths=[4, 0, 5, 4],
                slot_mapping=[20, 21, 5, 6, 7],
                block_size=4,
                num_blocks=6,
            )
        )
        # The final slot in the shared page belongs to neither prefix.
        self.assertTrue(
            check_paged_kv(
                block_table=[[2], [2]],
                lengths=[4, 2],
                prefix_lengths=[3, 2],
                slot_mapping=[11],
                block_size=4,
                num_blocks=3,
            )
        )

    def test_prefix_owned_by_a_later_row(self):
        # The expected address is correct for row 0. Row 1 still needs it.
        result = check_paged_kv(
            block_table=[[2], [1, 2]],
            lengths=[3, 7],
            prefix_lengths=[2, 7],
            slot_mapping=[10],
            block_size=4,
            num_blocks=3,
        )
        self.assertEqual(result.kind, "prefix")
        self.assertEqual((result.expected, result.actual), (10, 10))
        self.assertEqual((result.row, result.token), (0, 2))
        self.assertEqual((result.other_row, result.other_token), (1, 6))
        self.assertIn("cached by row 1, token 6", str(result))
        # An incorrect write into the same request's prefix is also unsafe.
        self.assertEqual(
            check_paged_kv(
                block_table=[[0]],
                lengths=[3],
                prefix_lengths=[2],
                slot_mapping=[1],
                block_size=4,
                num_blocks=1,
            ).kind,
            "prefix",
        )

    def test_duplicate_slots(self):
        for table, lengths, expected_at in [
            ([[1], [1]], [1, 1], (1, 0)),
            ([[1], [0]], [1, 1], (1, 0)),
            ([[1, 1]], [2], (0, 1)),
        ]:
            with self.subTest(table=table):
                result = check_paged_kv(
                    block_table=table,
                    lengths=lengths,
                    block_size=1,
                    num_blocks=2,
                    slot_mapping=[1, 1],
                )
                self.assertFalse(result)
                self.assertEqual(result.kind, "duplicate")
                self.assertEqual((result.row, result.token), expected_at)
                self.assertEqual((result.other_row, result.other_token), (0, 0))

    def test_block_and_slot_bounds(self):
        for table, kind in [
            ([1], "missing_block"),
            ([1, -1], "invalid_block"),
            ([1, 2], "invalid_block"),
        ]:
            with self.subTest(table=table):
                result = check_paged_kv(
                    block_table=[table],
                    lengths=[5],
                    block_size=4,
                    num_blocks=2,
                    prefix_lengths=[5],
                    slot_mapping=[],
                )
                self.assertEqual(result.kind, kind)
                self.assertEqual(
                    (result.row, result.token, result.logical_block), (0, 4, 1)
                )
                self.assertIsNone(result.slot_index)
                self.assertEqual(result.actual, table[1] if len(table) == 2 else None)
        for slot in (-1, 8):
            result = check_paged_kv(
                block_table=[[0]],
                lengths=[1],
                slot_mapping=[slot],
                block_size=4,
                num_blocks=2,
            )
            self.assertEqual(
                (result.kind, result.expected, result.actual), ("bounds", 0, slot)
            )

    def test_prefix_cost_scales_with_blocks(self):
        # The prefix must never be materialized as individual token addresses.
        size = 2**40
        self.assertTrue(
            check_paged_kv(
                block_table=[[0, 1]],
                lengths=[size + 1],
                prefix_lengths=[size],
                block_size=size,
                num_blocks=2,
                slot_mapping=[size],
            )
        )

    def test_malformed_metadata(self):
        valid = dict(
            block_table=[[0]], lengths=[1], block_size=4, num_blocks=2, slot_mapping=[0]
        )
        for changes in [
            {"block_size": 0},
            {"num_blocks": -1},
            {"prefix_lengths": [2]},
            {"prefix_lengths": [-1]},
            {"lengths": [-1]},
            {"lengths": [1, 1]},
            {"block_table": [], "lengths": [], "slot_mapping": []},
            {"prefix_lengths": []},
            {"slot_mapping": []},
            {"slot_mapping": [0, -1]},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_paged_kv(**(valid | changes))
        for changes in [
            {"block_size": True},
            {"num_blocks": 2.0},
            {"lengths": [False]},
            {"lengths": None},
            {"slot_mapping": b"0"},
            {"prefix_lengths": [0.0]},
            {"slot_mapping": [[0]]},
            {"slot_mapping": [True]},
            {"block_table": [0]},
            {"block_table": [[False]]},
            {"block_table": [[0.5]]},
        ]:
            with self.subTest(changes=changes), self.assertRaises(TypeError):
                check_paged_kv(**(valid | changes))

    def test_small_batches_against_dense_reference(self):
        rng = random.Random(51164)
        for trial in range(500):
            size, blocks = rng.randint(1, 5), rng.randint(1, 12)
            lengths = [rng.randint(0, size * 3) for _ in range(rng.randint(1, 4))]
            starts = [rng.randint(0, n) for n in lengths]
            table = [[rng.randrange(blocks) for _ in range(3)] for _ in lengths]
            # Expand each physical page into actual slot numbers, then slice.
            cached, writes = set(), []
            for row, pages in enumerate(table):
                dense = [
                    slot
                    for page in pages
                    for slot in range(page * size, (page + 1) * size)
                ]
                cached.update(dense[: starts[row]])
                for token in range(starts[row], lengths[row]):
                    writes.append((row, token, dense[token]))
            slots = [slot for _, _, slot in writes]
            if slots and trial % 2:
                slots[rng.randrange(len(slots))] = rng.randint(-1, blocks * size)
            seen = set()
            witness = ("ok", None, None)
            for (row, token, expected), actual in zip(writes, slots, strict=True):
                if actual not in range(size * blocks):
                    kind = "bounds"
                elif actual in cached:
                    kind = "prefix"
                elif actual in seen:
                    kind = "duplicate"
                elif actual != expected:
                    kind = "slot"
                else:
                    seen.add(actual)
                    continue
                witness = (kind, row, token)
                break
            result = check_paged_kv(
                block_table=table,
                lengths=lengths,
                prefix_lengths=starts,
                block_size=size,
                num_blocks=blocks,
                slot_mapping=slots,
            )
            self.assertEqual((result.kind, result.row, result.token), witness, trial)


class TestPagedTensors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("optional PyTorch integration") from None
        cls.torch = torch

    def test_vectorized_slots_and_stale_page(self):
        torch = self.torch
        table = torch.tensor([[2, 5, -1], [2, 1, -1]], dtype=torch.int32)
        lengths = torch.tensor([6, 8])
        counts = torch.tensor([2, 3])
        rows = torch.repeat_interleave(torch.arange(2), counts)
        positions = torch.tensor([4, 5, 5, 6, 7])
        snapshot = dict(
            block_table=table.tolist(),
            lengths=lengths.tolist(),
            prefix_lengths=(lengths - counts).tolist(),
            block_size=4,
            num_blocks=6,
        )
        for page, kind in [(1, "ok"), (3, "slot")]:
            table[1, 1] = page
            blocks = table[rows, positions // 4].long()
            slots = blocks * 4 + positions % 4
            result = check_paged_kv(**snapshot, slot_mapping=slots.tolist())
            self.assertEqual(result.kind, kind)

    def test_cast_before_multiplication(self):
        torch = self.torch
        # A boundary case using only one block ID and no KV tensor allocation.
        table = torch.tensor([[2**25]], dtype=torch.int32)
        batch = dict(
            block_table=table.tolist(),
            lengths=[1],
            block_size=64,
            num_blocks=2**25 + 1,
        )
        late = (table[:, 0] * 64).long()
        wrong = check_paged_kv(**batch, slot_mapping=late.tolist())
        self.assertEqual(
            (wrong.kind, wrong.expected, wrong.actual), ("bounds", 2**31, -(2**31))
        )
        early = table[:, 0].long() * 64
        self.assertTrue(check_paged_kv(**batch, slot_mapping=early.tolist()))
