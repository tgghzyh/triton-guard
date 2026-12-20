"""Recover generation witnesses directly from reduced pool histories."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_Record = dict[str, Any]
_BASE = {"step", "request", "generation", "op"}
_PAGE = _BASE | {"block"}
_ROW = _BASE | {"row"}
_FIELDS = {
    "lifetime": {
        **dict.fromkeys(("alloc", "release", "share", "write", "read"), _PAGE),
        "detach": _PAGE | {"target", "target_generation"},
    },
    "rollback": {
        "verify": _ROW | {"capacity", "parents"},
        "resolve": _ROW | {"accepted"},
        "copy": _ROW | {"source_generation", "slot"},
    },
}


def _natural(value: Any) -> bool:
    return type(value) is int and value >= 0


def _records(command: str, events: list[_Record]) -> None:
    """Check the entire supporting history, including earlier operations."""
    if command not in ("lifetime", "rollback") or not events:
        raise ValueError("expected a lifetime or rollback history")
    previous = -1
    for event in events:
        op = event.get("op") if isinstance(event, dict) else None
        if not isinstance(op, str) or event.keys() != _FIELDS[command].get(op):
            raise ValueError("missing or invalid state evidence")
        for key, value in event.items():
            if key in ("parents", "accepted"):
                if not isinstance(value, list) or any(
                    type(n) is not int for n in value
                ):
                    raise ValueError("expected integer node indices")
            elif key == "request":
                if not isinstance(value, str) or not re.fullmatch(r"r[0-9]+", value):
                    raise ValueError("invalid request alias")
            elif key != "op" and not _natural(value):
                raise ValueError(f"invalid {key} in state evidence")
        if event["step"] < previous:
            raise ValueError("out-of-order state evidence")
        previous = event["step"]


def _match(finding: _Record, **observed: Any) -> None:
    # Dict equality alone conflates integer tags and booleans.
    if finding != observed or any(
        type(finding[k]) is not type(v) for k, v in observed.items()
    ):
        raise ValueError("state evidence disagrees with the diagnostic")


@dataclass
class _Allocation:
    index: int
    generation: int
    holders: set[str]
    shared: bool = False


def _write(events: list[_Record], finding: _Record) -> dict[str, int]:
    write = events[-1]
    if write["op"] != "write":
        raise ValueError("expected a final write")
    target, actual = write["block"], write["generation"]
    pages: dict[int, _Allocation] = {}
    producer = retired = -1
    reuses = 0
    for index, e in enumerate(events[:-1]):
        op, request = e["op"], e["request"]
        block, tag = e["block"], e["generation"]
        if op != "alloc":
            page = pages.get(block)
            if not page or not page.holders or tag != page.generation:
                raise ValueError("missing live allocation before write")
            if op == "share":
                if request in page.holders:
                    raise ValueError("duplicate page reference")
                page.holders.add(request)
                page.shared = True
                continue
            if request not in page.holders or (op == "write" and page.shared):
                raise ValueError("invalid page access before write")
            if op in ("release", "detach"):
                page.holders.remove(request)
                if not page.holders and page.index == producer:
                    retired = index
            if op != "detach":
                continue
            if e["target"] == block:
                raise ValueError("detach must change the physical block")
            block, tag = e["target"], e["target_generation"]
        # A detach creates a private allocation just like an alloc.
        old = pages.get(block)
        if old and (old.holders or tag != old.generation + 1):
            raise ValueError("invalid page reuse")
        pages[block] = _Allocation(index, tag, {request})
        if block == target:
            if tag == actual and request == write["request"]:
                producer = index
            elif producer >= 0:
                reuses += 1
    if producer < 0 or retired < 0 or not reuses:
        raise ValueError(
            "need the writer's allocation, retirement and subsequent reuse"
        )
    current = pages[target]
    _match(
        finding,
        op="write",
        block=target,
        request=write["request"],
        step=write["step"],
        kind="stale_write",
        ok=False,
        expected=current.generation,
        actual=actual,
    )
    return dict(
        producer_index=producer,
        retirement_index=retired,
        current_index=current.index,
        failure_index=len(events) - 1,
        block=target,
        reuses=reuses,
        actual=actual,
        expected=current.generation,
    )


@dataclass
class _Round:
    index: int
    request: str
    generation: int
    parents: list[int]
    resolved: int = -1
    node: int = -1
    closed: bool = False


def _copy(events: list[_Record], finding: _Record) -> dict[str, int]:
    copy = events[-1]
    if copy["op"] != "copy":
        raise ValueError("expected a final copy")
    actual = copy["source_generation"]
    capacity = 0
    rows: dict[int, _Round] = {}
    producer = None
    for index, e in enumerate(events):
        op, request, row, tag = e["op"], e["request"], e["row"], e["generation"]
        current = rows.get(row)
        if op == "verify":
            if current and (not current.closed or tag <= current.generation):
                raise ValueError("invalid row reuse")
            if not capacity:
                capacity = e["capacity"]
            parents = e["parents"]
            if (
                e["capacity"] != capacity
                or not 0 < len(parents) <= capacity
                or any(not -1 <= parent < i for i, parent in enumerate(parents))
            ):
                raise ValueError("invalid candidate tree or capacity")
            rows[row] = _Round(index, request, tag, parents)
            if row == copy["row"] and tag == actual:
                producer = rows[row]
            continue
        if (
            not current
            or current.closed
            or current.request != request
            or current.generation != tag
        ):
            raise ValueError("operation outside its verify round")
        if op == "resolve":
            if current.resolved >= 0:
                raise ValueError("duplicate resolution")
            for node in e["accepted"]:
                if (
                    not 0 <= node < len(current.parents)
                    or current.parents[node] != current.node
                ):
                    raise ValueError("invalid accepted path")
                current.node = node
            current.resolved = index
            current.closed = current.node == -1
            continue
        node = current.node
        if node < 0 or e["slot"] != row * capacity + node:
            raise ValueError("copy must select the last accepted node")
        if index < len(events) - 1:
            if e["source_generation"] != tag:
                raise ValueError("earlier generation mismatch")
            current.closed = True
            continue
        if actual >= tag or producer is None or node >= len(producer.parents):
            raise ValueError("need an older observed producer for this slot")
        _match(
            finding,
            ok=False,
            kind="stale_source",
            request=request,
            step=e["step"],
            generation=tag,
            row=row,
            slot=e["slot"],
            node=node,
            actual=actual,
            expected=tag,
        )
        return dict(
            producer_index=producer.index,
            current_index=current.index,
            resolution_index=current.resolved,
            failure_index=index,
            row=row,
            capacity=capacity,
            node=node,
            slot=e["slot"],
            actual=actual,
            expected=tag,
            producer_nodes=len(producer.parents),
            current_nodes=len(current.parents),
        )
    raise ValueError("missing final copy")


def state_witness(
    command: str, events: list[_Record], finding: _Record
) -> dict[str, int]:
    """Verify the event chain without relying on the replay checker."""
    _records(command, events)
    return _write(events, finding) if command == "lifetime" else _copy(events, finding)


def state_goals(command: str, witness: dict[str, int]) -> str:
    """Render arithmetic over numeric observations using trusted goal templates."""
    common = {"actual", "expected", "producer_index", "current_index", "failure_index"}
    if command == "lifetime":
        fields = {"block", "retirement_index", "reuses"}
    elif command == "rollback":
        fields = {
            "resolution_index",
            "row",
            "capacity",
            "slot",
            "node",
            "producer_nodes",
            "current_nodes",
        }
    else:
        raise ValueError("unsupported state proof")
    if witness.keys() != common | fields or not all(map(_natural, witness.values())):
        raise ValueError("expected a numeric state witness")
    w = witness
    goals = [("stale", f"{w['actual']} < {w['expected']}")]
    if command == "lifetime":
        order = ("producer_index", "retirement_index", "current_index", "failure_index")
        goals.append(
            ("reuses", f"Equal ({w['actual']} + {w['reuses']}) {w['expected']}")
        )
    else:
        order = ("producer_index", "current_index", "resolution_index", "failure_index")
        for label in ("producer", "current"):
            count = w[label + "_nodes"]
            goals.append((label + "_live", f"{w['node']} < {count}"))
            goals.append((label + "_capacity", f"{count} < {w['capacity']} + 1"))
        goals.append(
            ("slot", f"Equal ({w['row']} * {w['capacity']} + {w['node']}) {w['slot']}")
        )
    for i, (a, b) in enumerate(zip(order[:-1], order[1:], strict=True)):
        goals.append((f"order_{i}", f"{w[a]} < {w[b]}"))
    return "\n".join(
        f"pub state_{label} : {claim}\nstate_{label} = omega\n"
        for label, claim in goals
    )
