import unittest

from triton_guard import check_layout, check_tensor


class TestLayout(unittest.TestCase):
    def test_padding_is_addressable_but_not_live(self):
        result = check_layout(rows=2, cols=4, stride=8, kernel_stride=4, storage=16)
        self.assertEqual(result.kind, "layout")
        self.assertFalse(result)
        self.assertTrue(result.all_in_bounds)
        self.assertTrue(result.product_fits)
        self.assertEqual(
            (result.row, result.col, result.expected, result.actual), (1, 0, 8, 4)
        )
        with self.assertRaisesRegex(ValueError, "expected element 8, got 4"):
            result.require_ok()

    def test_earlier_disagreement_is_retained(self):
        r = check_layout(rows=2**31, cols=3, stride=4, kernel_stride=6)
        self.assertEqual((r.kind, r.row), ("layout", 1))
        self.assertFalse(r.product_fits)
        self.assertFalse(r.all_in_bounds)

    def test_width_only_applies_to_product(self):
        result = check_layout(rows=2, cols=4, stride=2**31 - 1, kernel_stride=2**31 - 1)
        self.assertTrue(result.ok)
        self.assertEqual(result.max_safe_rows, 2)
        self.assertIsNone(result.require_ok())
        self.assertTrue(result.as_dict()["ok"])

    def test_invalid_metadata_fails_closed(self):
        valid = dict(rows=2, cols=4, stride=8, kernel_stride=8)
        for update in [
            {"rows": 0},
            {"cols": 0},
            {"stride": 3},
            {"kernel_stride": 0},
            {"stride": -1},
            {"kernel_stride": -1},
            {"bits": 16},
            {"storage": 11},
        ]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                check_layout(**(valid | update))
        for field in [*valid, "bits", "storage"]:
            for bad in (1.0, "1", True):
                with self.subTest(field=field, bad=bad), self.assertRaises(TypeError):
                    check_layout(**(valid | {field: bad}))


class TestTensor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("optional PyTorch integration") from None
        cls.torch = torch

    def test_real_capacity_view(self):
        states = self.torch.empty(2, 8, 1, 4, 4, dtype=self.torch.float16)
        view = states[:, :4]
        r = check_tensor(view, kernel_stride=64)
        self.assertEqual((r.expected, r.actual, r.storage), (128, 64, 256))
        self.assertTrue(check_tensor(view, kernel_stride=view.stride(0)).ok)

    def test_offset_uses_elements_relative_to_view(self):
        table = self.torch.empty(10, 4, dtype=self.torch.int64)
        view = table[2:, 1]
        r = check_tensor(view, kernel_stride=1)
        self.assertEqual((r.storage, r.row, r.expected, r.actual), (31, 1, 4, 1))
        self.assertTrue(check_tensor(view, kernel_stride=4).ok)

    def test_non_contiguous_inner_dimension_rejected(self):
        with self.assertRaisesRegex(ValueError, "inner"):
            check_tensor(self.torch.empty(4, 8)[:, ::2], kernel_stride=8)
        with self.assertRaisesRegex(ValueError, "row dimension"):
            check_tensor(self.torch.empty(()), kernel_stride=1)

    def test_rejects_quantized_and_sparse_storage(self):
        torch = self.torch
        values = torch.zeros((8, 4))
        for dtype in (torch.quint4x2, torch.quint8):
            # A small slice can appear to fit even with packed storage.
            view = torch.quantize_per_tensor(values, 1.0, 0, dtype)[:2]
            with (
                self.subTest(dtype=dtype),
                self.assertRaisesRegex(ValueError, "non-quantized"),
            ):
                check_tensor(view, kernel_stride=4)
        with self.assertRaisesRegex(ValueError, "strided"):
            check_tensor(values.to_sparse(), kernel_stride=4)
        self.assertTrue(check_tensor(values.byte(), kernel_stride=4))

    def test_meta_only(self):
        view = self.torch.empty((821, 2621440), device="meta")[:, :1]
        self.assertEqual(
            check_tensor(view, kernel_stride=view.stride(0)).kind, "overflow"
        )
        self.assertTrue(check_tensor(view, kernel_stride=view.stride(0), bits=64).ok)
