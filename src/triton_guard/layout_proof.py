"""Compare a single layout against a trusted Rattle replay executable."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from .layout import LayoutCheck, _integer, check_layout
from .proof import _invoke
from .proof_suite import _batches, _decision

_KINDS = {"ok": 0, "layout": 1, "bounds": 2, "overflow": 3}


def verify_layout(
    *,
    rows: int,
    cols: int,
    stride: int,
    kernel_stride: int,
    rattle: str | Path,
    bits: int = 32,
    storage: int | None = None,
) -> LayoutCheck:
    """Return the layout finding only after independent Rattle replay.

    Supply an absolute path to a trusted replay driver. Dimensions must
    fit u32 and storage must fit u64. An invalid invocation or disagreement
    raises an exception. A verified layout failure is still a failing
    LayoutCheck, so use require_ok() before launching a guarded kernel.
    """
    # Snapshot host metadata once so both implementations see the same
    # integers, even for objects with a stateful __index__ method.
    rows = _integer("rows", rows)
    cols = _integer("cols", cols)
    stride = _integer("stride", stride)
    pitch = _integer("kernel_stride", kernel_stride)
    bits = _integer("bits", bits)
    if max(rows, cols, stride, pitch) >= 2**32:
        raise ValueError("Rattle requires u32 layout dimensions and strides")
    size = (
        (rows - 1) * stride + cols if storage is None else _integer("storage", storage)
    )
    if size >= 2**64:
        raise ValueError("Rattle requires u64 storage")
    result = check_layout(
        rows=rows,
        cols=cols,
        stride=stride,
        kernel_stride=pitch,
        bits=bits,
        storage=None if storage is None else size,
    )
    if (
        result.bits != bits
        or result.storage != size
        or result.kind not in _KINDS
        or type(result.max_safe_rows) is not int
        or not 1 <= result.max_safe_rows <= 2**63
    ):
        raise ValueError("inconsistent layout metadata")

    shape = [rows, stride, pitch, bits]
    calls = [
        _decision("layout_inside", [rows, cols, stride, size], True),
        _decision("layout_inside", [rows, cols, pitch, size], result.all_in_bounds),
        # One live column and the exclusive signed limit isolate the product.
        _decision(
            "layout_inside", [rows, 1, pitch, 1 << (bits - 1)], result.product_fits
        ),
        _decision("layout_last_safe", [pitch, bits], result.max_safe_rows - 1),
        _decision("layout_kind", [*shape, size], _KINDS[result.kind]),
        _decision("layout_first", shape, 0 if result.row is None else result.row),
    ]
    # Test the adjacent products even when the view ends before the first
    # overflowing row. A larger candidate cannot be expressed in this model.
    if result.max_safe_rows < 2**32:
        calls.append(
            _decision("layout_boundary", [pitch, bits, result.max_safe_rows], True)
        )
    if result.ok:
        if any(
            x is not None
            for x in (result.row, result.col, result.expected, result.actual)
        ):
            raise ValueError("clean layout has an unexpected witness")
    else:
        if (
            result.row is None
            or not 0 < result.row < rows
            or result.col != 0
            or result.expected is None
            or result.actual is None
        ):
            raise ValueError("expected a live row-start witness")
        calls.extend(
            [
                _decision("slot", [result.row, stride, 0], result.expected),
                _decision("slot", [result.row, pitch, 0], result.actual),
            ]
        )

    # The same replay protocol as trace verification includes distinct
    # known answers for every requested contract in addition to the view.
    with TemporaryDirectory() as folder:
        for args, expected in _batches(calls):
            code, output = _invoke(rattle, args, Path(folder))
            if code:
                raise ValueError(f"Rattle layout replay failed (exit {code})")
            if output != "\n".join(expected):
                raise ValueError(
                    "Rattle layout replay disagrees with the expected decisions"
                )
    return result
