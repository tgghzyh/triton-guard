"""Reconstruct scatter writes from the instrumented address stream."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_MAX = 2**64 - 1


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("scatter evidence disagrees with the launch or word state")


def bind(
    events: list[dict[str, Any]], take: Callable[..., int | bool]
) -> tuple[str, int | None]:
    """Consume the complete launch up to an invalid route or first failing snapshot."""
    previous = None
    for row in events:
        step = row["step"]
        width = row["width"]
        slots = take("slot", row["num_blocks"], row["block_size"], 0)
        _require(slots == row["num_blocks"] * row["block_size"])
        words = take("slot", slots, width, 0)
        _require(words == slots * width == len(row["before"]) == len(row["after"]))
        if previous is not None:
            for i, seen in enumerate(row["before"]):
                prior = previous[i]
                status = take("scatter_effect", 0, i, i, 0, 0, prior, seen)
                _require(status == (0 if seen == prior else 2))
                if status:
                    return "state_mismatch", step

        # Use the observed address to index the output and reconstruct
        # each source position by division. Consume the returned receipt
        # at readback, rather than keeping the producer's writer map.
        receipts = [0] * words
        for source, destination in enumerate(row["addresses"]):
            token, lane = divmod(source, width)
            mapped = row["slot_mapping"][token]
            active = mapped >= 0
            _require(take("slot", token, width, lane) == source)
            route = take(
                "scatter_route",
                int(active),
                mapped if active else 0,
                slots,
                width,
                lane,
                destination if destination >= 0 else _MAX,
            )
            if not active:
                _require(route == (0 if destination < 0 else 2))
                if route:
                    return "unexpected_write", step
                continue
            if mapped >= slots:
                _require(route == 1)
                return "slot_out_of_bounds", step
            if destination < 0:
                _require(route == 3)
                return "missing_write", step
            if divmod(destination, width) != (mapped, lane):
                _require(route == 4)
                return "wrong_address", step
            _require(route == 0 and 0 <= destination < words)
            prior = receipts[destination]
            value = row["source"][source]
            claim = take("scatter_claim", prior, source, value)
            if prior:
                _require(claim == _MAX)
                return "duplicate_write", step
            _require(divmod(claim, 2**32) == (source + 1, value))
            receipts[destination] = claim

        first = None
        for address, receipt in enumerate(receipts):
            before, actual = row["before"][address], row["after"][address]
            source = value = 0
            if receipt:
                encoded, value = divmod(receipt, 2**32)
                source = encoded - 1
                _require(0 <= source < len(row["source"]))
                _require(
                    row["addresses"][source] == address
                    and row["source"][source] == value
                )
            args = (receipt, address, address, source, value, before)
            expected = take("scatter_word", *args)
            _require(expected == (value if receipt else before))
            status = take("scatter_effect", *args, actual)
            if expected == actual:
                _require(status == 0)
            else:
                _require(status == (1 if receipt else 2))
                if first is None:
                    first = "value_mismatch" if status == 1 else "untouched_changed"
        if first:
            return first, step
        previous = row["after"]
    return "ok", None
