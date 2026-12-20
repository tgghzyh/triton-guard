"""Opt-in validation of an actual Triton launch, without global hooks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from inspect import Parameter, signature
from types import MappingProxyType
from typing import Any

from .layout import LayoutCheck, _integer, check_tensor

Pitch = int | str | Callable[[Mapping[str, Any]], int]


def _names(kernel: Any) -> tuple[str, ...]:
    # Triton's JITFunction exposes arg_names. Interpreter and heuristic
    # wrappers may expose the underlying Python function through fn.
    current = kernel
    for _ in range(12):
        names = getattr(current, "arg_names", None)
        if names:
            return tuple(names)
        inner = getattr(current, "fn", None)
        if inner is None or inner is current:
            break
        current = inner
    if callable(current):
        params = signature(current).parameters.values()
        names = tuple(
            p.name
            for p in params
            if p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        )
        if names:
            return names
    raise ValueError("cannot discover kernel arguments, supply arg_names explicitly")


def _defaults(kernel: Any, names: tuple[str, ...]) -> dict[str, Any]:
    for _ in range(12):
        inner = getattr(kernel, "fn", None)
        if inner is None or inner is kernel:
            break
        kernel = inner
    if callable(kernel):
        try:
            params = signature(kernel).parameters
        except (TypeError, ValueError):
            return {}
        # Never associate defaults from a different argument order.
        if tuple(params) == names:
            return {
                name: p.default
                for name, p in params.items()
                if p.default is not Parameter.empty
            }
    return {}


class LaunchError(ValueError):
    """A declared kernel pitch disagreed with the tensor before launch."""

    def __init__(self, tensor: str, report: LayoutCheck):
        self.tensor = tensor
        self.report = report
        super().__init__(f"blocked launch for {tensor!r}: {report}")


class GuardedKernel:
    """Validate one tensor argument on every kernel[grid](...) call.

    A string kernel_stride names a launch argument. An integer is a literal
    pitch. A callable receives the bound arguments to evaluate a derived pitch.
    inspect() accepts the same launch arguments and never executes the kernel.
    """

    def __init__(
        self,
        kernel: Any,
        *,
        tensor: str,
        kernel_stride: Pitch,
        bits: int = 32,
        arg_names: Sequence[str] | None = None,
    ) -> None:
        self._kernel = kernel
        self._names = _names(kernel) if arg_names is None else tuple(arg_names)
        if (
            isinstance(arg_names, str)
            or not all(isinstance(n, str) and n for n in self._names)
            or len(set(self._names)) != len(self._names)
        ):
            raise ValueError("expected unique argument names")
        if tensor not in self._names:
            raise ValueError(f"unknown tensor argument {tensor!r}")
        if isinstance(kernel_stride, str):
            if kernel_stride not in self._names:
                raise ValueError(f"unknown pitch argument {kernel_stride!r}")
        elif not callable(kernel_stride):
            if _integer("kernel_stride", kernel_stride) < 1:
                raise ValueError("kernel_stride must be positive")
        if _integer("bits", bits) not in (32, 64):
            raise ValueError("bits must be 32 or 64")
        self._tensor = tensor
        self._pitch = kernel_stride
        self._bits = bits
        self._defaults = _defaults(kernel, self._names)

    def inspect(self, *args: Any, **kwargs: Any) -> LayoutCheck:
        if len(args) > len(self._names):
            raise TypeError("too many positional kernel arguments")
        bound = dict(zip(self._names[: len(args)], args, strict=True))
        repeated = bound.keys() & kwargs.keys()
        if repeated:
            raise TypeError(f"multiple values for {min(repeated)!r}")
        bound.update(kwargs)
        if self._defaults:
            bound = self._defaults | bound
        try:
            tensor = bound[self._tensor]
            rule = self._pitch
            if isinstance(rule, str):
                pitch = bound[rule]
            elif callable(rule):
                pitch = rule(MappingProxyType(bound))
            else:
                pitch = rule
        except KeyError as exc:
            raise TypeError(f"missing kernel argument {exc}") from exc
        return check_tensor(tensor, kernel_stride=pitch, bits=self._bits)

    def __getitem__(self, grid: Any) -> Callable[..., Any]:
        def launch(*args: Any, **kwargs: Any) -> Any:
            report = self.inspect(*args, **kwargs)
            if not report.ok:
                raise LaunchError(self._tensor, report)
            return self._kernel[grid](*args, **kwargs)

        return launch
