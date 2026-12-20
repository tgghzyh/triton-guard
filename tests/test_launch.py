import unittest
from unittest.mock import Mock, patch

from triton_guard import GuardedKernel, LaunchError, check_layout


class Kernel:
    arg_names = ("data", "pitch", "scale")

    def __init__(self):
        self.run = Mock(return_value="launched")

    def __getitem__(self, grid):
        return self.run


class TestLaunch(unittest.TestCase):
    def setUp(self):
        self.kernel = Kernel()
        self.guard = GuardedKernel(self.kernel, tensor="data", kernel_stride="pitch")

    def test_no_launch_and_no_side_effect_on_mismatch(self):
        bad = check_layout(rows=2, cols=4, stride=8, kernel_stride=4)
        with patch("triton_guard.launch.check_tensor", return_value=bad) as check:
            self.assertEqual(self.guard.inspect("tensor", 4), bad)
            with self.assertRaises(LaunchError) as cm:
                self.guard[(2,)]("tensor", pitch=4, num_warps=1)
            self.assertEqual(cm.exception.report, bad)
            check.assert_called_with("tensor", kernel_stride=4, bits=32)
        self.kernel.run.assert_not_called()

    def test_derived_pitch_and_forwarding(self):
        good = check_layout(rows=2, cols=4, stride=8, kernel_stride=8)
        guard = GuardedKernel(
            self.kernel, tensor="data", kernel_stride=lambda a: a["pitch"] * a["scale"]
        )
        with patch("triton_guard.launch.check_tensor", return_value=good) as check:
            result = guard[(2,)]("x", 4, scale=2, num_warps=1)
            self.assertEqual(result, "launched")
            check.assert_called_once_with("x", kernel_stride=8, bits=32)
        self.kernel.run.assert_called_once_with("x", 4, scale=2, num_warps=1)

    def test_bad_rules_and_missing_values(self):
        for args in (
            {"tensor": "oops"},
            {"kernel_stride": "bad"},
            {"arg_names": ["data", "data"]},
            {"bits": 16},
        ):
            with self.assertRaises(ValueError):
                GuardedKernel(
                    self.kernel, **({"tensor": "data", "kernel_stride": "pitch"} | args)
                )
        with self.assertRaises(TypeError):
            self.guard.inspect("data")
        with self.assertRaises(TypeError):
            self.guard.inspect("data", 4, pitch=8)
        with self.assertRaises(TypeError):
            self.guard.inspect("data", 4, 2, 1)
        self.kernel.run.assert_not_called()

    def test_strided_column(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch integration")
        column = torch.zeros((4, 8), dtype=torch.int32)[:, 0]
        with self.assertRaisesRegex(TypeError, "host integer"):
            self.guard.inspect(column, torch.tensor(8))
        self.kernel.fn = lambda data, pitch=8, scale=1: None
        default = GuardedKernel(self.kernel, tensor="data", kernel_stride="pitch")
        self.assertTrue(default.inspect(column).ok)
        self.assertFalse(default.inspect(column, pitch=1).ok)
        self.kernel.fn = lambda data, pitch=1, scale=1: None
        wrong = GuardedKernel(self.kernel, tensor="data", kernel_stride="pitch")
        with self.assertRaises(LaunchError):
            wrong[(4,)](column)
        with self.assertRaises(LaunchError):
            self.guard[(4,)](column, 1)
        self.assertEqual(self.guard[(4,)](column, 8), "launched")
        self.kernel.run.assert_called_once_with(column, 8)
