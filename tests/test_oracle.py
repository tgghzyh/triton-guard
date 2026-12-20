"""Compare the checker with a literal walk over small tensor views."""

import unittest
from itertools import product

from triton_guard import check_layout

OK = (True, "ok", None, None, None, None)


def walk(*, rows, cols, stride, kernel_stride, bits, storage=None):
    if storage is None:
        storage = (rows - 1) * stride + cols
    for row in range(rows):
        base = row * kernel_stride
        for col in range(cols):
            expected = row * stride + col
            actual = base + col
            if base.bit_length() >= bits:
                kind = "overflow"
            elif actual >= storage:
                kind = "bounds"
            elif actual != expected:
                kind = "layout"
            else:
                continue
            return False, kind, row, col, expected, actual
    return OK


class TestLayoutOracle(unittest.TestCase):
    def assert_result(self, wanted, **view):
        result = check_layout(**view)
        self.assertEqual(
            (
                result.ok,
                result.kind,
                result.row,
                result.col,
                result.expected,
                result.actual,
            ),
            wanted,
            view,
        )

    def test_small_views(self):
        # Includes overlapping kernel rows, single rows and storage with slack.
        for rows, cols, bits in product(range(1, 5), range(1, 5), (32, 64)):
            for stride, pitch in product(range(cols, 7), range(1, 9)):
                for storage in (None, (rows - 1) * stride + cols + 4):
                    view = dict(
                        rows=rows,
                        cols=cols,
                        stride=stride,
                        kernel_stride=pitch,
                        bits=bits,
                        storage=storage,
                    )
                    self.assert_result(walk(**view), **view)

    def test_wide_strides(self):
        # Walk tiny views with huge gaps. Only the product has a width limit.
        for bits in (32, 64):
            limit = 1 << (bits - 1)
            for stride in (3, limit // 2, limit - 1, limit, limit + 1):
                for pitch in sorted({stride - 1, stride, stride + 1, limit}):
                    for rows in (1, 2, 3):
                        view = dict(
                            rows=rows,
                            cols=3,
                            stride=stride,
                            kernel_stride=pitch,
                            bits=bits,
                        )
                        self.assert_result(walk(**view), **view)

    def test_default_width_overflow_takes_priority_over_bounds(self):
        self.assert_result(
            (False, "overflow", 1, 0, 1, 2**31),
            rows=2,
            cols=1,
            stride=1,
            kernel_stride=2**31,
        )

    def test_last_representable_row_and_first_overflow(self):
        # Explicit answers keep the reference walk independent of huge row counts.
        for bits in (32, 64):
            limit = 1 << (bits - 1)
            view = dict(cols=1, stride=1, kernel_stride=1, bits=bits)
            self.assert_result(OK, rows=limit, **view)
            self.assert_result(
                (False, "overflow", limit, 0, limit, limit),
                rows=limit + 1,
                **view,
            )
