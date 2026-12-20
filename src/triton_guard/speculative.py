"""Check accepted tree paths and the source of each final state copy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from .layout import _integer

SpeculativeKind = Literal[
    "ok",
    "node",
    "path",
    "unexpected_copy",
    "missing_copy",
    "wrong_row",
    "padding",
    "slot",
]


@dataclass(frozen=True, slots=True)
class SpeculativeCheck:
    """First bad accepted node, edge or source slot, in request order."""

    kind: SpeculativeKind
    row: int | None = None
    step: int | None = None
    node: int | None = None
    expected: int | None = None
    actual: int | None = None
    live_candidates: int | None = None

    @property
    def ok(self) -> bool:
        return self.kind == "ok"

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, **asdict(self)}

    def __str__(self) -> str:
        if self.ok:
            return "OK  accepted paths and final state slots agree"
        location = f"{self.kind.upper()}  row {self.row}"
        if self.step is not None:
            location += f", step {self.step}, node {self.node}"
        if self.kind == "node":
            return f"{location}  node outside [0, {self.live_candidates})"
        field = "parent" if self.kind == "path" else "source slot"
        return f"{location}  expected {field} {self.expected}, got {self.actual}"

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(str(self))


def _sequence(name: str, values: Sequence[object]) -> None:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence")


def _vector(name: str, values: Sequence[int]) -> list[int]:
    _sequence(name, values)
    return [_integer(f"{name}[{i}]", value) for i, value in enumerate(values)]


def check_speculative(
    *,
    parents: Sequence[Sequence[int]],
    accepted: Sequence[Sequence[int]],
    committed_slots: Sequence[int],
    capacity: int,
    cache_rows: Sequence[int] | None = None,
) -> SpeculativeCheck:
    """Verify a batch of candidate paths and the observed source of each copy.

    parents[r] lists the live candidates in topological order. A parent of
    -1 starts from the pre-draft state. accepted[r] lists local node IDs
    from a root to the last accepted node. committed_slots[r] is a flat
    candidate-state slot, or -1 if no state was copied. The cache reserves
    capacity slots per physical row. cache_rows defaults to batch order.

    Invalid reference metadata raises an exception. A path or slot mismatch
    returns a diagnostic. This checks indices only, without reading states.
    """
    capacity = _integer("capacity", capacity)
    if capacity < 1:
        raise ValueError("capacity must be positive")
    _sequence("parents", parents)
    _sequence("accepted", accepted)
    batch = len(parents)
    slots = _vector("committed_slots", committed_slots)
    physical = (
        list(range(batch)) if cache_rows is None else _vector("cache_rows", cache_rows)
    )
    if batch == 0 or not (len(accepted) == len(slots) == len(physical) == batch):
        raise ValueError("all inputs must cover the same nonempty batch")
    if len(set(physical)) != batch or min(physical) < 0:
        raise ValueError("cache_rows must contain distinct nonnegative rows")
    if min(slots) < -1:
        raise ValueError("committed_slots must contain nonnegative slots or -1")

    # Validate the entire reference, even the branches nobody accepted.
    trees = [_vector(f"parents[{r}]", tree) for r, tree in enumerate(parents)]
    paths = [_vector(f"accepted[{r}]", path) for r, path in enumerate(accepted)]
    for row, tree in enumerate(trees):
        if len(tree) > capacity:
            raise ValueError(f"parents[{row}] exceeds the row capacity")
        for node, parent in enumerate(tree):
            if not -1 <= parent < node:
                raise ValueError(
                    f"parents[{row}][{node}] must be -1 or an earlier node"
                )

    for row, (tree, path) in enumerate(zip(trees, paths, strict=True)):
        previous = -1
        live = len(tree)
        for step, node in enumerate(path):
            if not 0 <= node < live:
                return SpeculativeCheck("node", row, step, node, None, node, live)
            if tree[node] != previous:
                return SpeculativeCheck(
                    "path", row, step, node, tree[node], previous, live
                )
            previous = node

        actual = slots[row]
        if not path:
            if actual != -1:
                return SpeculativeCheck(
                    "unexpected_copy", row, None, None, -1, actual, live
                )
            continue
        expected = physical[row] * capacity + path[-1]
        if actual == expected:
            continue
        kind: SpeculativeKind
        if actual == -1:
            kind = "missing_copy"
        elif actual // capacity != physical[row]:
            kind = "wrong_row"
        elif actual % capacity >= live:
            kind = "padding"
        else:
            kind = "slot"
        return SpeculativeCheck(
            kind, row, len(path) - 1, path[-1], expected, actual, live
        )
    return SpeculativeCheck("ok")
