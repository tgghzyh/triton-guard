"""Consume a ticket proof with an independent set of live ticket IDs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ._ownership_binding import _reader

_ACTIONS = {"plan": 1, "complete": 2, "cancel": 3}
_TRANSITIONS = {
    # phase: expected results for plan, complete, cancel with matching fields
    0: (1, 5, 5),
    1: (4, 2, 3),
    2: (4, 9, 10),
    3: (4, 11, 12),
}
_FAILURES = {
    4: "duplicate_ticket",
    5: "unknown_ticket",
    6: "wrong_ticket_owner",
    7: "wrong_ticket_block",
    8: "wrong_ticket_generation",
    9: "duplicate_complete",
    10: "cancel_after_complete",
    11: "complete_after_cancel",
    12: "duplicate_cancel",
}


def _require(value: bool) -> None:
    if not value:
        raise ValueError("ticket decision disagrees with the issued write history")


def bind(
    events: list[dict[str, Any]], take: Callable[..., int | bool]
) -> tuple[str, int | None]:
    """Track immutable issuance tuples and require exactly one terminal action."""
    admit, blocked = _reader(take)
    aliases: dict[str, int] = {}
    tickets: dict[int, int] = {}
    finished: dict[int, int] = {}
    outstanding: set[int] = set()
    queues: dict[int, set[int]] = {}
    receipts: dict[int, int] = {}
    for index, event in enumerate(events):
        op, step = event["op"], int(event["step"])
        if op == "gap" or op == "write":
            raise ValueError("incomplete ticket history")
        block = event["block"]
        actor = aliases.setdefault(event["request"], len(aliases))
        queue = queues.setdefault(block, set())
        if op not in _ACTIONS:
            target = len(queues.get(event["target"], set())) if op == "detach" else 0
            if queue:
                blocked(
                    block, event["generation"], index + 1, len(queue), op == "alloc"
                )
            elif target:
                blocked(
                    event["target"], event["target_generation"], index + 1, target, True
                )
            issue = take("ticket_fence", len(queue), target)
            _require(issue == (1 if queue else 2 if target else 0))
            if issue:
                return ("pending_write" if issue == 1 else "pending_target"), step
            kind = admit(event, index + 1, 0, 0)
            if kind != "ok":
                return kind, step
            continue

        action, number = _ACTIONS[op], event["ticket"]
        phase = 1 if number in outstanding else finished.get(number, 0)
        origin = tickets.get(number, index)
        plan = events[origin]
        prior = None
        if phase:
            _require(
                origin < index and plan["op"] == "plan" and plan["ticket"] == number
            )
            prior = (aliases[plan["request"]], plan["block"], plan["generation"])
        else:
            _require(number not in tickets)
        owner, page, tag = prior or (0, 0, 0)
        before = receipts.get(number, 0)
        if phase == 1:
            _require(divmod(before, 2**32) == (origin + 1, number))
        else:
            _require(before == int(phase != 0))
        receipt = take(
            "ticket_span",
            before,
            phase,
            action,
            number,
            plan["ticket"],
            index + 1,
            origin + 1,
            owner,
            actor,
            page,
            block,
            tag,
            event["generation"],
        )
        _require(type(receipt) is int)
        link = take("ticket_link", phase, action, number, plan["ticket"], index, origin)
        permitted = (phase, action) in ((0, 1), (1, 2), (1, 3))
        _require(type(link) is int and link == (origin if permitted else 2**32))
        identity = (actor, block, event["generation"])
        result = take(
            "ticket_step",
            phase,
            action,
            owner,
            actor,
            page,
            block,
            tag,
            event["generation"],
        )
        expected = _TRANSITIONS[phase][action - 1]
        if prior is not None and action != 1 and prior != identity:
            expected = next(
                code
                for code, (issued, observed) in enumerate(
                    zip(prior, identity, strict=True), 6
                )
                if issued != observed
            )
        _require(result == expected)
        if result in _FAILURES:
            _require(receipt == 2**64 - 1)
            return _FAILURES[result], step

        _require(result == action and link == origin)
        if action == 1:
            _require(prior is None)
            _require(divmod(receipt, 2**32) == (index + 1, number))
        else:
            _require(prior == identity and number in queue and number in outstanding)
            _require(receipt == 1)
        row = {k: v for k, v in event.items() if k != "ticket"}
        row["op"] = "read" if action == 3 else "write"
        kind = admit(row, index + 1, action, len(queue))
        if kind != "ok":
            return kind, step
        receipts[number] = receipt

        page_count = take("ticket_count", action, len(queue))
        total_count = take("ticket_count", action, len(outstanding))
        if action == 1:
            tickets[number] = link
            queue.add(number)
            outstanding.add(number)
        else:
            finished[number] = result
            queue.remove(number)
            outstanding.remove(number)
        _require((page_count, total_count) == (len(queue), len(outstanding)))

    _require(bool(tickets) and not outstanding and tickets.keys() == finished.keys())
    _require(all(receipt == 1 for receipt in receipts.values()))
    _require(take("ticket_fence", len(outstanding), 0) == 0)
    return "ok", None
