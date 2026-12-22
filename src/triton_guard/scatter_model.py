"""Check word-addressed KV cache scatters against synchronized snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .ownership_model import _compare

_Record = dict[str, Any]
_MASK = 2**64 - 1
_LIMIT = 65536
_FIELDS = {
    "step",
    "num_blocks",
    "block_size",
    "width",
    "slot_mapping",
    "source",
    "before",
    "after",
    "addresses",
}
_ROUTES = (
    "ok",
    "slot_out_of_bounds",
    "unexpected_write",
    "missing_write",
    "wrong_address",
)


def _validate(events: list[_Record]) -> None:
    """Validate all records, including any tail after an address failure."""
    if not events:
        raise ValueError("expected at least one scatter launch")
    previous = None
    pool = None
    cells = 0
    for index, row in enumerate(events):
        if not isinstance(row, dict) or set(row) != _FIELDS:
            raise ValueError(f"scatter launch {index} has missing or unexpected fields")
        for key in ("step", "num_blocks", "block_size", "width"):
            value = row[key]
            if type(value) is not int or not int(key != "step") <= value < 2**32:
                raise ValueError(f"invalid u32 scatter {key} at launch {index}")
        if previous is not None and row["step"] != previous + 1:
            raise ValueError("scatter steps must be consecutive")
        previous = row["step"]
        shape = row["num_blocks"], row["block_size"], row["width"]
        if pool is not None and shape != pool:
            raise ValueError("scatter pool geometry changed")
        pool = shape
        for key in ("slot_mapping", "source", "addresses", "before", "after"):
            values = row[key]
            low = -1 if key in ("slot_mapping", "addresses") else 0
            if (
                not isinstance(values, list)
                or not values
                or any(type(x) is not int or not low <= x < 2**32 for x in values)
            ):
                raise ValueError(f"invalid scatter {key} at launch {index}")
        words = row["num_blocks"] * row["block_size"] * row["width"]
        lanes = len(row["slot_mapping"]) * row["width"]
        if words != len(row["before"]) or words != len(row["after"]):
            raise ValueError("scatter snapshots must cover every physical word")
        if lanes != len(row["source"]) or lanes != len(row["addresses"]):
            raise ValueError(
                "scatter needs a source value and an address for every lane"
            )
        cells += words + lanes
        if cells > _LIMIT:
            raise ValueError("too many scatter words for one proof")


@dataclass
class _Proof:
    calls: list[tuple[str, list[int], int]] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)

    def record(self, name: str, args: list[int], answer: int, *facts: str) -> None:
        if max(len(self.calls) + 1, len(self.goals) + len(facts)) > _LIMIT:
            raise ValueError("too many scatter obligations for one proof")
        self.calls.append((name, args, answer))
        self.goals.extend(facts)

    def result(self, kind: str, step: int | None, detail: str) -> _Record:
        return dict(
            kind=kind, step=step, detail=detail, calls=self.calls, goals=self.goals
        )

    def check(self, row: _Record, previous: list[int] | None) -> _Record | None:
        step = row["step"]
        blocks, size, width = row["num_blocks"], row["block_size"], row["width"]
        slots = blocks * size
        self.record("slot", [blocks, size, 0], slots)
        self.record("slot", [slots, width, 0], len(row["before"]))
        if previous is not None:
            for address, old in enumerate(previous):
                seen = row["before"][address]
                issue = 2 if seen != old else 0
                self.record(
                    "scatter_effect",
                    [0, address, address, 0, 0, old, seen],
                    issue,
                    _compare(old, seen),
                )
                if issue:
                    return self.result(
                        "state_mismatch",
                        step,
                        f"word {address} changed between launches from {old} to {seen}",
                    )

        # Each destination stores the receipt of its sole writer. A duplicate
        # fails before any readback comparison, even for identical payloads.
        writers: dict[int, tuple[int, int]] = {}
        for token, slot in enumerate(row["slot_mapping"]):
            for lane in range(width):
                source = token * width + lane
                self.record("slot", [token, width, lane], source)
                actual = row["addresses"][source]
                observed = _MASK if actual == -1 else actual
                active = slot != -1
                target = slot * width + lane
                if not active:
                    issue = 2 if actual != -1 else 0
                elif slot >= slots:
                    issue = 1
                elif actual == -1:
                    issue = 3
                else:
                    issue = 4 if actual != target else 0
                facts = [_compare(observed, _MASK)]
                if active:
                    facts.append(_compare(slot, slots))
                    if slot < slots:
                        facts.append(
                            _compare(target, observed, f"({slot} * {width} + {lane})")
                        )
                self.record(
                    "scatter_route",
                    [int(active), max(slot, 0), slots, width, lane, observed],
                    issue,
                    *facts,
                )
                if issue:
                    return self.result(
                        _ROUTES[issue],
                        step,
                        f"token {token}, lane {lane}, slot {slot}, observed address {actual}",
                    )
                if not active:
                    continue
                prior, other = writers.get(target, (0, 0))
                value = row["source"][source]
                receipt = _MASK if prior else ((source + 1) << 32) + value
                self.record(
                    "scatter_claim",
                    [prior, source, value],
                    receipt,
                    f"0 < {prior}"
                    if prior
                    else f"Equal ({source + 1} * 4294967296 + {value}) {receipt}",
                )
                if prior:
                    return self.result(
                        "duplicate_write",
                        step,
                        f"source words {other} and {source} both target cache word {target}",
                    )
                writers[target] = receipt, source

        # A value disagreement still permits checking every later cache word.
        first = None
        for address, old in enumerate(row["before"]):
            receipt, source = writers.get(address, (0, 0))
            value = row["source"][source] if receipt else 0
            target = row["addresses"][source] if receipt else address
            args = [receipt, address, target, source, value, old]
            expected = value if receipt else old
            actual = row["after"][address]
            issue = 0 if actual == expected else 1 if receipt else 2
            self.record(
                "scatter_word",
                args,
                expected,
                f"Equal {address} {target}",
                f"Equal {expected} {value if receipt else old}",
            )
            self.record(
                "scatter_effect", [*args, actual], issue, _compare(expected, actual)
            )
            if issue and first is None:
                first = (
                    "value_mismatch" if receipt else "untouched_changed",
                    f"word {address} expected {expected}, observed {actual}",
                )
        if first:
            return self.result(first[0], step, first[1])
        return None


def analyze(events: list[_Record]) -> _Record:
    """Check complete launches in issue order, stopping at the first bad one."""
    _validate(events)
    proof = _Proof()
    previous = None
    for row in events:
        failure = proof.check(row, previous)
        if failure is not None:
            return failure
        previous = row["after"]
    return proof.result(
        "ok",
        None,
        f"{len(events)} scatter launch(es), {sum(len(row['after']) for row in events)} cache words checked",
    )
