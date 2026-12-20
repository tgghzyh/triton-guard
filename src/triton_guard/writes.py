"""Optional, post-execution comparison of full PyTorch state buffers."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

from .layout import _integer


@dataclass(frozen=True, slots=True)
class WriteCheck:
    """Counts of mismatched slots, independent of the element count per slot."""

    live_errors: int
    padding_errors: int
    first_live: tuple[int, int] | None
    first_padding: tuple[int, int] | None

    @property
    def ok(self) -> bool:
        return not (self.live_errors or self.padding_errors)

    def __bool__(self) -> bool:
        return self.ok

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(
                f"{self.live_errors} live slots differ (first {self.first_live}), "
                f"{self.padding_errors} padding slots differ (first {self.first_padding})"
            )


def check_writes(
    actual: Any,
    expected: Any,
    *,
    active: int,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> WriteCheck:
    """Compare [rows, capacity, ...] buffers, counting any bad slot once.

    Construct expected independently, including the initial values of its
    padding. Compare live floating-point values with optional tolerances.
    Tolerances use at least FP32 precision. Padding uses value equality.
    Matching NaNs compare equal. This diagnostic reads the data and may
    synchronize the device.
    """
    import torch

    active = _integer("active", active)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("both buffers need the same shape and dtype")
    if actual.device != expected.device or actual.device.type == "meta":
        raise ValueError("both buffers need data on the same device")
    if actual.is_complex() or actual.is_quantized or expected.is_quantized:
        raise ValueError("expected real, non-quantized tensors")
    if actual.layout != torch.strided or expected.layout != torch.strided:
        raise ValueError("expected strided tensors")
    if actual.ndim < 2 or actual.numel() == 0:
        raise ValueError("expected a nonempty [rows, capacity, ...] buffer")
    rows, capacity = actual.shape[:2]
    if not 0 <= active <= capacity:
        raise ValueError("active must lie between zero and capacity")
    if not (isfinite(atol) and isfinite(rtol) and min(atol, rtol) >= 0):
        raise ValueError("tolerances must be finite and nonnegative")
    if (atol or rtol) and not actual.is_floating_point():
        raise ValueError("only floating-point buffers support tolerances")

    def compare(
        start: int, stop: int, tolerant: bool
    ) -> tuple[int, tuple[int, int] | None]:
        if start == stop:
            return 0, None
        a = actual[:, start:stop]
        b = expected[:, start:stop]
        use_tolerance = tolerant and (atol > 0 or rtol > 0)
        # CPU kernels may lack FP8 comparisons. FP16 and BF16 can round a
        # tolerance up to the observed difference and hide a live error.
        if actual.is_floating_point() and (
            actual.element_size() == 1 or (use_tolerance and actual.element_size() == 2)
        ):
            a, b = a.float(), b.float()
        if use_tolerance:
            same = torch.isclose(a, b, atol=atol, rtol=rtol, equal_nan=True)
        else:
            same = a == b
            if actual.is_floating_point():
                same |= torch.isnan(a) & torch.isnan(b)
        width = stop - start
        mismatch = ~same.reshape(rows, width, -1).all(dim=-1)
        count = int(mismatch.sum().item())
        if not count:
            return 0, None
        first = int(mismatch.to(torch.int32).reshape(-1).argmax().item())
        return count, (first // width, start + first % width)

    live, first_live = compare(0, active, True)
    padding, first_padding = compare(active, capacity, False)
    return WriteCheck(live, padding, first_live, first_padding)
