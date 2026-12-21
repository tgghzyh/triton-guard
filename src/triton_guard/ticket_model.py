"""Track issued KV writes through completion or cancellation in one closed pool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

from .lifetime import LifetimeTrace, _PlannedWrite
from .ownership_model import _check_events, _compare, _History, _word

_Record = dict[str, Any]
_ACTION = {"plan": 1, "complete": 2, "cancel": 3}
_ISSUES = {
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


@dataclass(frozen=True, slots=True)
class _Ticket:
    number: int
    write: _PlannedWrite


class TicketTrace:
    """Record ticket identity plus the original owner, block and generation.

    Use one instance per pool. Pass the ticket returned by plan_write to
    complete or cancel. Duplicate callbacks are recorded for diagnosis.
    """

    def __init__(self) -> None:
        self._pool = LifetimeTrace()
        self._next = 0
        self._operations: dict[int, tuple[str, int]] = {}

    def allocate(self, step: int, request: str, block: int) -> None:
        self._pool.allocate(step, request, block)

    def share(self, step: int, request: str, block: int) -> None:
        self._pool.share(step, request, block)

    def read(self, step: int, request: str, block: int) -> None:
        self._pool.read(step, request, block)

    def release(self, step: int, request: str, block: int) -> None:
        self._pool.release(step, request, block)

    def detach(self, step: int, request: str, block: int, target: int) -> None:
        """Enrich the returned events with synchronized snapshots before export."""
        self._pool.detach(step, request, block, target)

    def gap(self, step: int) -> None:
        self._pool.gap(step)

    def _record(self, step: int, op: str, ticket: _Ticket) -> None:
        if not isinstance(ticket, _Ticket):
            raise ValueError("expected a TicketTrace write ticket")
        # LifetimeTrace validates the source pool and stamps the event
        # with the original alias and generation, even on delayed callbacks.
        self._pool.complete(step, ticket.write)
        self._operations[len(self._pool._events) - 1] = (op, ticket.number)

    def plan_write(self, step: int, request: str, block: int) -> _Ticket:
        ticket = _Ticket(self._next, self._pool.plan_write(request, block))
        self._record(step, "plan", ticket)
        self._next += 1
        return ticket

    def complete(self, step: int, ticket: _Ticket) -> None:
        self._record(step, "complete", ticket)

    def cancel(self, step: int, ticket: _Ticket) -> None:
        """Record a cancellation after confirming the write can no longer run."""
        self._record(step, "cancel", ticket)

    @property
    def events(self) -> list[_Record]:
        records = self._pool.events
        for index, (op, number) in self._operations.items():
            records[index].update(op=op, ticket=number)
        return records


class _Issued(NamedTuple):
    phase: int
    owner: int
    block: int
    generation: int
    issued_at: int
    receipt: int


def _project(event: _Record) -> _Record:
    if not isinstance(event, dict) or not isinstance(event.get("op"), str):
        raise ValueError("expected a ticket event with a string op")
    op = event["op"]
    if op == "write":
        raise ValueError("ticket traces require plan and complete for each write")
    if op not in _ACTION:
        return event
    row = event.copy()
    if not _word(row.pop("ticket", None)):
        raise ValueError(f"{op} needs a u32 ticket ID")
    # Plan checks write permission without invalidating the snapshot.
    # Cancellation revalidates the reference without recording a store.
    row["op"] = "read" if op == "cancel" else "write"
    return row


def _step(prior: _Issued, action: int, actor: int, block: int, tag: int) -> int:
    if action == 1:
        return 4 if prior.phase else 1
    if not prior.phase:
        return 5
    if actor != prior.owner:
        return 6
    if block != prior.block:
        return 7
    if tag != prior.generation:
        return 8
    if prior.phase == 2:
        return 9 if action == 2 else 10
    if prior.phase == 3:
        return 11 if action == 2 else 12
    return action


def analyze(events: list[_Record]) -> _Record:
    """Require a complete ledger, starting and ending with no pending writes."""
    metadata = [_project(event) for event in events]
    _check_events(metadata)
    history = _History()
    proof = history.evidence
    issued: dict[int, _Issued] = {}
    pending: dict[int, int] = {}
    total = 0

    def advance(action: int, before: int) -> int:
        after = before + (1 if action == 1 else -1)
        if not _word(after):
            raise ValueError("ticket count outside u32")
        proof.calls.append(("ticket_count", [action, before], after))
        lo, hi = sorted((before, after))
        proof.goals.append(f"Equal ({lo} + 1) {hi}")
        return after

    for index, (event, row) in enumerate(zip(events, metadata, strict=True)):
        proof._bound()
        op, step = event["op"], event["step"]
        if op == "gap":
            return proof.result("incomplete", step, "missing ticket history")
        block, tag = event["block"], event["generation"]
        actor = history.aliases.setdefault(event["request"], len(history.aliases))
        action = _ACTION.get(op)
        if action is None:
            src = pending.get(block, 0)
            dst = pending.get(event["target"], 0) if op == "detach" else 0
            issue = 1 if src else 2 if dst else 0
            if issue:
                page = block if src else event["target"]
                history.edge(
                    page,
                    tag if src else event["target_generation"],
                    index + 1,
                    src or dst,
                    0,
                    issue == 2 or op == "alloc",
                )
            proof.calls.append(("ticket_fence", [src, dst], issue))
            proof.goals.extend((_compare(src, 0), _compare(dst, 0)))
            if issue:
                return proof.result(
                    "pending_write" if src else "pending_target",
                    step,
                    f"{op} blocked by {src or dst} pending write(s) on block {page}",
                )
        else:
            ticket = event["ticket"]
            prior = issued.get(ticket, _Issued(0, 0, 0, 0, index, 0))
            # Position in the full file, not the step number or a per-page
            # cursor. Preserve the original plan even after the first close.
            origin = events[prior.issued_at]
            if prior.phase and (
                prior.issued_at >= index
                or origin["op"] != "plan"
                or origin["ticket"] != ticket
                or history.aliases[origin["request"]] != prior.owner
                or origin["block"] != prior.block
                or origin["generation"] != prior.generation
            ):
                raise ValueError("ticket origin disagrees with its recorded plan")
            matches = (
                (prior.phase == 0 and prior.issued_at == index)
                if action == 1
                else (prior.phase == 1 and prior.issued_at < index)
            )
            link = prior.issued_at if matches else 2**32
            phase = _step(prior, action, actor, block, tag)
            receipt = ((index + 1) << 32) + ticket if action == 1 else 1
            if phase in _ISSUES:
                receipt = 2**64 - 1
            proof.calls.append(
                (
                    "ticket_span",
                    [
                        prior.receipt,
                        prior.phase,
                        action,
                        ticket,
                        origin["ticket"],
                        index + 1,
                        prior.issued_at + 1,
                        prior.owner,
                        actor,
                        prior.block,
                        block,
                        prior.generation,
                        tag,
                    ],
                    receipt,
                )
            )
            if prior.phase == 1:
                proof.goals.append(
                    f"Equal ({prior.issued_at + 1} * 4294967296 + {ticket}) {prior.receipt}"
                )
            if phase == 1:
                proof.goals.append(
                    f"Equal ({index + 1} * 4294967296 + {ticket}) {receipt}"
                )
            elif phase in (2, 3):
                proof.goals.append(f"Equal {receipt} 1")
            proof.calls.append(
                (
                    "ticket_link",
                    [
                        prior.phase,
                        action,
                        ticket,
                        origin["ticket"],
                        index,
                        prior.issued_at,
                    ],
                    link,
                )
            )
            proof.goals.extend(
                (_compare(ticket, origin["ticket"]), _compare(prior.issued_at, index))
            )
            args = [
                prior.phase,
                action,
                prior.owner,
                actor,
                prior.block,
                block,
                prior.generation,
                tag,
            ]
            proof.calls.append(("ticket_step", args, phase))
            proof.goals.extend((_compare(prior.phase, 0), _compare(phase, 3)))
            if action != 1 and prior.phase:
                proof.goals.extend(
                    (
                        _compare(prior.owner, actor),
                        _compare(prior.block, block),
                        _compare(prior.generation, tag),
                    )
                )
            if phase in _ISSUES:
                return proof.result(
                    _ISSUES[phase],
                    step,
                    f"ticket {ticket} cannot {op} on block {block} at generation {tag}",
                )
            if not _word(link):
                raise ValueError("successful ticket step lacks an ordered plan")

        failure = history.admit(row, index + 1, action or 0, pending.get(block, 0))
        if failure is not None:
            return failure
        if action is not None:
            issued[event["ticket"]] = _Issued(phase, actor, block, tag, link, receipt)
            pending[block] = advance(action, pending.get(block, 0))
            total = advance(action, total)
            proof.goals.append(f"{pending[block]} < {total} + 1")

    if not issued or total:
        detail = (
            f"{total} unfinished write(s)" if total else "no write tickets observed"
        )
        return proof.result("incomplete", events[-1]["step"], detail)
    proof.calls.append(("ticket_fence", [total, 0], 0))
    proof.goals.append(f"Equal {total} 0")
    return proof.result("ok", None, f"{len(issued)} write tickets closed exactly once")
