"""Replay generation-stamped KV page events from one physical cache pool."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

from .layout import _integer

LifetimeKind = Literal[
    "ok",
    "incomplete",
    "busy",
    "released",
    "not_holder",
    "duplicate_share",
    "shared_write",
    "stale_write",
    "stale_generation",
]

_FIELDS = {"step", "op", "request", "block", "generation"}
_OPS = {"alloc", "share", "release", "read", "write", "detach"}
_REASONS = {
    "incomplete": "insufficient page history",
    "busy": "allocation overlaps live references",
    "released": "the page has no live references",
    "not_holder": "request does not hold this page",
    "duplicate_share": "request already holds this page",
    "shared_write": "writing a shared prefix requires a private page",
    "stale_write": "write belongs to a previous allocation",
    "stale_generation": "event refers to an older generation",
}


@dataclass(frozen=True, slots=True)
class LifetimeCheck:
    """First violation or loss of evidence. Expected and actual are generations."""

    kind: LifetimeKind
    step: int | None = None
    request: str | None = None
    block: int | None = None
    expected: int | None = None
    actual: int | None = None
    op: str | None = None

    @property
    def ok(self) -> bool:
        return self.kind == "ok"

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, **asdict(self)}

    def __str__(self) -> str:
        if self.ok:
            return "OK  page lifetimes agree"
        where = f"step {self.step}, {self.op}"
        if self.block is not None:
            where += f", request {self.request}, block {self.block}"
        why = _REASONS[self.kind]
        if self.expected is not None:
            why += f" (expected generation {self.expected}, got {self.actual})"
        return f"{self.kind.upper()}  {where}  {why}"

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(str(self))


@dataclass(slots=True)
class _Page:
    generation: int
    holders: set[str]
    readonly: bool = False


def _number(name: str, value: Any) -> int:
    n = _integer(name, value)
    if n < 0:
        raise ValueError(f"{name} must be nonnegative")
    return n


def _validate(event: Mapping[str, Any], previous: int) -> int:
    if not isinstance(event, Mapping):
        raise TypeError("expected an event object")
    op = event.get("op")
    if not isinstance(op, str) or (op not in _OPS and op != "gap"):
        raise ValueError("unknown lifetime operation")
    fields = {"step", "op"} if op == "gap" else _FIELDS
    if op == "detach":
        fields = fields | {"target", "target_generation"}
    if event.keys() != fields:
        raise ValueError(f"{op} requires exactly {', '.join(sorted(fields))}")
    step = _number("step", event["step"])
    if step < previous:
        raise ValueError("steps must be nondecreasing")
    if op == "gap":
        return step
    request = event["request"]
    if not isinstance(request, str) or not re.fullmatch(r"r[0-9]+", request):
        raise ValueError("request must be a pseudonym such as r0")
    for name in ("block", "generation", "target", "target_generation"):
        if name in fields:
            _number(name, event[name])
    if op == "detach" and event["target"] == event["block"]:
        raise ValueError("detach requires a distinct target block")
    return step


def _advance(
    pages: dict[int, _Page], event: Mapping[str, Any], step: int
) -> LifetimeCheck | None:
    op = event["op"]
    if op == "gap":
        return LifetimeCheck("incomplete", step, op=op)
    block = int(event["block"])
    generation = int(event["generation"])
    request = event["request"]

    def allocate(dst: int, stamp: int) -> LifetimeCheck | None:
        old = pages.get(dst)
        if old is not None:
            next_gen = old.generation + 1
            if stamp > next_gen:
                return LifetimeCheck(
                    "incomplete", step, request, dst, next_gen, stamp, op
                )
            if old.holders:
                return LifetimeCheck("busy", step, request, dst, op=op)
            if stamp < next_gen:
                return LifetimeCheck(
                    "stale_generation", step, request, dst, next_gen, stamp, op
                )
        pages[dst] = _Page(stamp, {request})
        return None

    if op == "alloc":
        return allocate(block, generation)
    page = pages.get(block)
    if page is None:
        return LifetimeCheck(
            "incomplete", step, request, block, actual=generation, op=op
        )
    if generation != page.generation:
        kind: LifetimeKind = "incomplete"
        if generation < page.generation:
            kind = "stale_write" if op == "write" else "stale_generation"
        return LifetimeCheck(
            kind, step, request, block, page.generation, generation, op
        )
    if not page.holders:
        return LifetimeCheck("released", step, request, block, op=op)
    if op == "share":
        if request in page.holders:
            return LifetimeCheck("duplicate_share", step, request, block, op=op)
        page.holders.add(request)
        page.readonly = True
        return None
    if request not in page.holders:
        return LifetimeCheck("not_holder", step, request, block, op=op)
    if op == "write" and page.readonly:
        return LifetimeCheck("shared_write", step, request, block, op=op)
    if op == "detach":
        failure = allocate(int(event["target"]), int(event["target_generation"]))
        if failure is not None:
            return failure
    if op in ("release", "detach"):
        page.holders.remove(request)
    return None


def check_lifetime(events: Iterable[Mapping[str, Any]]) -> LifetimeCheck:
    """Check a trace in event order, preserving the first diagnostic.

    The first allocation of each physical page establishes its generation.
    Reuse advances it by one. A shared prefix stays immutable until retired.
    An explicit gap or missing allocation yields an incomplete result. Steps
    need not be consecutive. The whole input must be structurally valid.
    """
    pages: dict[int, _Page] = {}
    result = None
    step = -1
    for index, event in enumerate(events, 1):
        try:
            step = _validate(event, step)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"event {index}: {exc}") from exc
        if result is None:
            result = _advance(pages, event, step)
    if step < 0:
        raise ValueError("expected at least one lifetime event")
    return LifetimeCheck("ok") if result is None else result


@dataclass(frozen=True, slots=True)
class _PlannedWrite:
    trace: object
    request: str
    block: int
    generation: int


class LifetimeTrace:
    """Collect host events for one pool. Emit aliases instead of request IDs.

    Call plan_write when scheduling the write. Pass the resulting ticket to
    complete at the observed write point. Serialize callbacks in event order.
    """

    def __init__(self) -> None:
        self._trace = object()
        self._generations: dict[int, int] = {}
        self._aliases: dict[str, str] = {}
        self._events: list[dict[str, Any]] = []

    @property
    def events(self) -> list[dict[str, Any]]:
        """Return a copy containing only the fields accepted by check_lifetime."""
        return [dict(e) for e in self._events]

    def _alias(self, request: str) -> str:
        if not isinstance(request, str) or not request:
            raise ValueError("expected a nonempty request ID")
        return self._aliases.setdefault(request, f"r{len(self._aliases)}")

    def _generation(self, block: int) -> int:
        if block not in self._generations:
            raise ValueError("observe the initial allocation before using a block")
        return self._generations[block]

    def _append(self, step: int, op: str, **data: Any) -> None:
        event = {"step": _number("step", step), "op": op, **data}
        _validate(event, self._events[-1]["step"] if self._events else -1)
        self._events.append(event)

    def allocate(self, step: int, request: str, block: int) -> None:
        block = _number("block", block)
        stamp = self._generations.get(block, 0) + 1
        self._append(
            step, "alloc", request=self._alias(request), block=block, generation=stamp
        )
        self._generations[block] = stamp

    def share(self, step: int, request: str, block: int) -> None:
        block = _number("block", block)
        self._append(
            step,
            "share",
            request=self._alias(request),
            block=block,
            generation=self._generation(block),
        )

    def read(self, step: int, request: str, block: int) -> None:
        block = _number("block", block)
        self._append(
            step,
            "read",
            request=self._alias(request),
            block=block,
            generation=self._generation(block),
        )

    def release(self, step: int, request: str, block: int) -> None:
        block = _number("block", block)
        self._append(
            step,
            "release",
            request=self._alias(request),
            block=block,
            generation=self._generation(block),
        )

    def detach(self, step: int, request: str, block: int, target: int) -> None:
        """Acquire a new private page and relinquish this request's reference."""
        block = _number("block", block)
        target = _number("target", target)
        stamp = self._generations.get(target, 0) + 1
        self._append(
            step,
            "detach",
            request=self._alias(request),
            block=block,
            generation=self._generation(block),
            target=target,
            target_generation=stamp,
        )
        self._generations[target] = stamp

    def plan_write(self, request: str, block: int) -> _PlannedWrite:
        block = _number("block", block)
        return _PlannedWrite(
            self._trace, self._alias(request), block, self._generation(block)
        )

    def complete(self, step: int, plan: _PlannedWrite) -> None:
        if plan.trace is not self._trace:
            raise ValueError("write ticket belongs to a different trace")
        self._append(
            step,
            "write",
            request=plan.request,
            block=plan.block,
            generation=plan.generation,
        )

    def gap(self, step: int) -> None:
        """Record known event loss, making the result inconclusive."""
        self._append(step, "gap")
