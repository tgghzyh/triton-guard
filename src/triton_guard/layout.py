"""A closed-form check for a regular row pitch with contiguous live columns."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from operator import index
from typing import Any, Literal

Kind = Literal["ok", "layout", "bounds", "overflow"]


@dataclass(frozen=True, slots=True)
class LayoutCheck:
    """First disagreement in row-major order, with whole-view diagnostics.

    Offsets are mathematical element counts relative to the view's first
    element. 'actual' is the exact product, never a simulated wraparound.
    """

    kind: Kind
    row: int | None
    col: int | None
    expected: int | None
    actual: int | None
    storage: int
    bits: int
    all_in_bounds: bool
    product_fits: bool
    max_safe_rows: int

    @property
    def ok(self) -> bool:
        return self.kind == "ok"

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, **asdict(self)}

    def __str__(self) -> str:
        if self.ok:
            return f"OK  offsets agree, row products fit signed i{self.bits}"
        if self.kind == "overflow":
            reason = f"row product {self.actual} exceeds signed i{self.bits}"
        else:
            reason = f"expected element {self.expected}, got {self.actual}"
        return f"{self.kind.upper()}  row {self.row}, col {self.col}  {reason}"

    def require_ok(self) -> None:
        """Raise on disagreement, including under python -O."""
        if not self.ok:
            raise ValueError(str(self))


def _integer(name: str, value: int) -> int:
    if type(value) is int:
        return value
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    # Converting a one-element tensor through __index__ may read a device.
    # Triton would also treat this argument as a pointer, not a scalar.
    if (
        hasattr(value, "data_ptr")
        or getattr(getattr(value, "dtype", None), "kind", None) == "b"
    ):
        raise TypeError(f"{name} must be a host integer")
    try:
        return index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None


def check_layout(
    *,
    rows: int,
    cols: int,
    stride: int,
    kernel_stride: int,
    bits: int = 32,
    storage: int | None = None,
) -> LayoutCheck:
    """Check r * kernel_stride + c against r * stride + c.

    Both strides and the optional storage length count elements. The signed
    width applies to the row product only. Column addition uses exact integers.
    Supply the accessible length from the view origin for padding beyond its
    last live element. Unsupported or inconsistent inputs raise an exception.
    """
    rows = _integer("rows", rows)
    cols = _integer("cols", cols)
    stride = _integer("stride", stride)
    kernel_stride = _integer("kernel_stride", kernel_stride)
    bits = _integer("bits", bits)
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be positive")
    if stride < cols or kernel_stride < 1:
        raise ValueError("stride must cover cols and kernel_stride must be positive")
    if bits not in (32, 64):
        raise ValueError("bits must be 32 or 64")
    required = (rows - 1) * stride + cols
    storage = required if storage is None else _integer("storage", storage)
    if storage < required:
        raise ValueError(f"the reference view needs at least {required} elements")

    # Row zero agrees. Any pitch difference is visible at (1, 0).
    # The first overflowing row is one past the final representable index.
    max_safe_rows = ((1 << (bits - 1)) - 1) // kernel_stride + 1
    fits = rows <= max_safe_rows
    inside = (rows - 1) * kernel_stride + cols <= storage
    kind: Kind = "ok"
    row = None
    if not fits and (max_safe_rows == 1 or stride == kernel_stride):
        row = max_safe_rows
        kind = "overflow"
    elif rows > 1 and stride != kernel_stride:
        row = 1
        kind = "bounds" if kernel_stride >= storage else "layout"
    return LayoutCheck(
        kind=kind,
        row=row,
        col=None if row is None else 0,
        expected=None if row is None else row * stride,
        actual=None if row is None else row * kernel_stride,
        storage=storage,
        bits=bits,
        all_in_bounds=inside,
        product_fits=fits,
        max_safe_rows=max_safe_rows,
    )


def check_tensor(view: Any, *, kernel_stride: int, bits: int = 32) -> LayoutCheck:
    """Read metadata from a non-quantized, strided PyTorch tensor.

    The first dimension selects rows. Remaining dimensions must flatten to
    contiguous elements without copying. A 1-D view is a column of scalars.
    Kernel pointers must start at the view's data pointer. No data is read.
    """
    import torch

    if view.layout != torch.strided or view.is_nested:
        raise ValueError("expected a regular strided tensor")
    if view.is_quantized:
        raise ValueError("expected a non-quantized tensor")
    shape = tuple(view.shape)
    strides = tuple(view.stride())
    if not shape or len(shape) != len(strides):
        raise ValueError("expected a tensor with a row dimension")
    cols = 1
    for size, step in reversed(list(zip(shape[1:], strides[1:], strict=True))):
        if size != 1 and step != cols:
            raise ValueError("the inner dimensions must be contiguous")
        cols *= size
    available = view.untyped_storage().nbytes() // view.element_size()
    return check_layout(
        rows=shape[0],
        cols=cols,
        stride=strides[0],
        kernel_stride=kernel_stride,
        bits=bits,
        storage=available - view.storage_offset(),
    )
