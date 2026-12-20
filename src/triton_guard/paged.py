"""Validate a packed batch of writes to a block-table KV cache."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from .layout import _integer


@dataclass(frozen=True, slots=True)
class PagedKVCheck:
    """First bad block or write. Token indices include the cached prefix.

    For an invalid block, actual is the physical block ID. For writes,
    expected and actual are physical token slots in the entire pool.
    """

    kind: Literal[
        "ok", "missing_block", "invalid_block", "bounds", "prefix", "duplicate", "slot"
    ]
    row: int | None = None
    token: int | None = None
    logical_block: int | None = None
    slot_index: int | None = None
    expected: int | None = None
    actual: int | None = None
    other_row: int | None = None
    other_token: int | None = None

    @property
    def ok(self) -> bool:
        return self.kind == "ok"

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, **asdict(self)}

    def __str__(self) -> str:
        if self.ok:
            return "OK  KV slots agree with the block table"
        where = f"row {self.row}, token {self.token}"
        if self.kind == "missing_block":
            reason = f"missing logical block {self.logical_block}"
        elif self.kind == "invalid_block":
            reason = f"logical block {self.logical_block} maps to invalid block {self.actual}"
        else:
            where += f", slot_mapping[{self.slot_index}]"
            reason = (
                f"slot {self.actual}"
                if self.expected == self.actual
                else f"expected slot {self.expected}, got {self.actual}"
            )
            if self.kind == "bounds":
                reason += " outside the pool"
            elif self.kind in ("prefix", "duplicate"):
                owner = "cached" if self.kind == "prefix" else "already written"
                reason += (
                    f" ({owner} by row {self.other_row}, token {self.other_token})"
                )
        return f"{self.kind.upper()}  {where}  {reason}"

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(str(self))


def _sequence(name: str, value: object) -> None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence")


def _integers(name: str, values: Sequence[int]) -> list[int]:
    _sequence(name, values)
    return [_integer(f"{name}[{i}]", value) for i, value in enumerate(values)]


def check_paged_kv(
    *,
    block_table: Sequence[Sequence[int]],
    lengths: Sequence[int],
    block_size: int,
    num_blocks: int,
    slot_mapping: Sequence[int],
    prefix_lengths: Sequence[int] | None = None,
) -> PagedKVCheck:
    """Check physical KV slots for a request-major batch of appended tokens.

    lengths includes cached tokens. Each request appends positions from
    prefix_lengths[row] (default zero) up to lengths[row], exclusive.
    slot_mapping contains only those writes, in increasing position order.
    Pass host-side integer sequences. Unused table columns are ignored.

    Check all active block IDs first. Then report the first write outside
    the pool, into a cached prefix, into a previous write or to a wrong slot.
    Prefixes may share physical slots. Malformed metadata raises an exception.
    """
    size = _integer("block_size", block_size)
    blocks = _integer("num_blocks", num_blocks)
    if size < 1 or blocks < 1:
        raise ValueError("block_size and num_blocks must be positive")

    _sequence("block_table", block_table)
    ends = _integers("lengths", lengths)
    starts = (
        [0] * len(ends)
        if prefix_lengths is None
        else _integers("prefix_lengths", prefix_lengths)
    )
    if not ends or len(ends) != len(block_table) or len(ends) != len(starts):
        raise ValueError(
            "block_table, lengths and prefixes need the same nonzero row count"
        )
    for row, (start, end) in enumerate(zip(starts, ends, strict=True)):
        if not 0 <= start <= end:
            raise ValueError(f"row {row} needs 0 <= prefix length <= length")
    _sequence("slot_mapping", slot_mapping)
    writes = sum(ends) - sum(starts)
    if len(slot_mapping) != writes:
        raise ValueError(f"slot_mapping needs {writes} entries for appended tokens")
    slots = _integers("slot_mapping", slot_mapping)

    # Prefixes cover [0, used) in each physical block. The largest range
    # covers the union, including prefixes belonging to later requests.
    cached: dict[int, tuple[int, int, int]] = {}
    pages: list[list[int]] = []
    for row, table in enumerate(block_table):
        _sequence(f"block_table[{row}]", table)
        pages.append([])
        for logical in range((ends[row] + size - 1) // size):
            token = logical * size
            if logical >= len(table):
                return PagedKVCheck("missing_block", row, token, logical)
            physical = _integer(f"block_table[{row}][{logical}]", table[logical])
            if not 0 <= physical < blocks:
                return PagedKVCheck(
                    "invalid_block", row, token, logical, actual=physical
                )
            pages[row].append(physical)
            used = min(size, starts[row] - token)
            if used > 0 and (physical not in cached or used > cached[physical][0]):
                cached[physical] = (used, row, token)

    seen: dict[int, tuple[int, int]] = {}
    index = 0
    for row, (start, end) in enumerate(zip(starts, ends, strict=True)):
        for token in range(start, end):
            logical, offset = divmod(token, size)
            expected = pages[row][logical] * size + offset
            actual = slots[index]
            at = (row, token, logical, index, expected, actual)
            if not 0 <= actual < blocks * size:
                return PagedKVCheck("bounds", *at)
            physical, within = divmod(actual, size)
            owner = cached.get(physical)
            if owner is not None and within < owner[0]:
                return PagedKVCheck("prefix", *at, owner[1], owner[2] + within)
            if actual in seen:
                return PagedKVCheck("duplicate", *at, *seen[actual])
            if actual != expected:
                return PagedKVCheck("slot", *at)
            seen[actual] = (row, token)
            index += 1
    return PagedKVCheck("ok")
