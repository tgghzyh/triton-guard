import unittest

from triton_guard import check_writes


class TestWrites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("optional PyTorch integration") from None
        cls.torch = torch

    def test_moved_row(self):
        expected = self.torch.tensor([[1, 2, -1, -1], [3, 4, -1, -1]])
        actual = self.torch.tensor([[1, 2, 3, 4], [-1, -1, -1, -1]])
        diff = check_writes(actual, expected, active=2)
        self.assertFalse(diff)
        self.assertEqual((diff.live_errors, diff.padding_errors), (2, 2))
        self.assertEqual((diff.first_live, diff.first_padding), ((1, 0), (0, 2)))
        with self.assertRaisesRegex(ValueError, "2 live slots"):
            diff.require_ok()

    def test_padding_only_and_multiple_elements(self):
        expected = self.torch.zeros((4, 2, 3)).transpose(0, 1)
        actual = expected.clone()
        actual[1, 3, :] = 9
        self.assertTrue(self.torch.equal(actual[:, :3], expected[:, :3]))
        diff = check_writes(actual, expected, active=3)
        self.assertEqual((diff.live_errors, diff.padding_errors), (0, 1))
        self.assertIsNone(diff.first_live)
        self.assertEqual(diff.first_padding, (1, 3))

    def test_tolerance_never_applies_to_padding(self):
        expected = self.torch.tensor([[1.0, 1.0, float("nan")]])
        actual = expected + 0.001
        report = check_writes(actual, expected, active=1, atol=0.01)
        self.assertEqual((report.live_errors, report.padding_errors), (0, 1))
        self.assertTrue(check_writes(actual, expected, active=3, rtol=0.01).ok)
        self.assertEqual(check_writes(actual, expected, active=0).padding_errors, 2)

    def test_fp8_tolerance(self):
        for dtype in (self.torch.float8_e4m3fn, self.torch.float8_e5m2):
            expected = self.torch.tensor([[1.0, 2.0]]).to(dtype)
            actual = self.torch.tensor([[1.0, 2.5]]).to(dtype)
            self.assertTrue(check_writes(actual, expected, active=2, atol=0.5))
            diff = check_writes(actual, expected, active=1, atol=0.5)
            self.assertEqual((diff.live_errors, diff.padding_errors), (0, 1))

    def test_half_precision_tolerance_boundary(self):
        # 1/128 is exact in both formats. The smaller tolerance would
        # round up to that same value if cast to either input dtype.
        for dtype in (self.torch.float16, self.torch.bfloat16):
            expected = self.torch.tensor([[1.0, 1.0]], dtype=dtype)
            actual = expected + 1 / 128
            for field in ("atol", "rtol"):
                with self.subTest(dtype=dtype, field=field):
                    diff = check_writes(
                        actual, expected, active=1, **{field: 0.0078124}
                    )
                    self.assertEqual((diff.live_errors, diff.padding_errors), (1, 1))
                    diff = check_writes(actual, expected, active=1, **{field: 1 / 128})
                    self.assertEqual((diff.live_errors, diff.padding_errors), (0, 1))

    def test_invalid_comparisons(self):
        complex_state = self.torch.zeros((1, 2), dtype=self.torch.complex64)
        with self.assertRaisesRegex(ValueError, "real"):
            check_writes(complex_state, complex_state, active=1)
        x = self.torch.zeros((2, 4), dtype=self.torch.int64)
        for bad in (x.float(), x[:1], x.to("meta")):
            with self.assertRaises(ValueError):
                check_writes(bad, x, active=1)
        for kwargs in (
            {"active": 5},
            {"active": -1},
            {"active": 2, "rtol": 0.1},
            {"active": 2, "atol": -1.0},
            {"active": 2, "atol": float("nan")},
        ):
            with self.assertRaises(ValueError):
                check_writes(x, x.clone(), **kwargs)
