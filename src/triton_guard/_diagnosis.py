"""Causal anchors and a payload-free projection of a checked recording."""

from __future__ import annotations

import re
from typing import Any

from .continuity import check_continuity
from .counterexample import _context
from .rollback import check_rollback

_Row = dict[str, Any]
_Reasons = dict[int, str]
_CAUSE = {
    "prefix_overwrite": "An intervening write touched a cached slot before the request resumed.",
    "prefix_length": "The resume length differs from the previous end of the request.",
    "page_changed": "A retained logical page moved to a different physical page.",
    "source_changed": "The retained page differs from a recorded source snapshot.",
    "copy_mismatch": "The detached page differs from the source snapshot.",
    "busy": "A new allocation overlapped a page with live references.",
    "released": "An operation used a page after its last reference was released.",
    "not_holder": "The requesting actor did not own a reference to this page.",
    "duplicate_share": "A share attempted to add a reference the actor already held.",
    "shared_write": "A write targeted a page still protected by sharing.",
    "stale_write": "The write targets an older page generation.",
    "stale_generation": "The generation conflicts with the current resource lifetime.",
    "pending_write": "The page still had an outstanding write when this operation arrived.",
    "pending_target": "A detach targeted a page with an outstanding write.",
    "duplicate_ticket": "A write reused an issued ticket identifier.",
    "unknown_ticket": "The callback has no preceding plan for its ticket.",
    "wrong_ticket_owner": "The callback actor differs from the planned writer.",
    "wrong_ticket_block": "The callback page differs from the planned page.",
    "wrong_ticket_generation": "The callback generation differs from the planned generation.",
    "duplicate_complete": "A second completion arrived for an already completed ticket.",
    "duplicate_cancel": "A second cancellation arrived for an already cancelled ticket.",
    "complete_after_cancel": "A completion followed a cancellation for the same ticket.",
    "cancel_after_complete": "A cancellation followed a completion for the same ticket.",
    "duplicate_copy": "The same speculative round was copied twice.",
    "duplicate_resolve": "The same speculative round was resolved twice.",
    "wrong_request": "The observation belongs to a different actor than the active round.",
    "node": "A selected node is outside the verified draft.",
    "path": "A selected edge disagrees with the verified parent relation.",
    "stale_source": "The copy names an older producer generation than the active round.",
    "future_source": "The copy names a producer generation newer than the active round.",
    "wrong_row": "The copy reads a different state row.",
    "padding": "The selected state lies in the padding beyond the live draft.",
    "slot": "The copy did not select the final accepted node.",
    "rolled_back": "The copy selected a node outside the accepted path.",
    "unexpected_copy": "A copy followed an empty accepted path.",
    "missing_write": "An active lane has no observed destination.",
    "wrong_address": "A lane landed at a different address than the scheduled slot requires.",
    "slot_out_of_bounds": "The scheduled slot lies outside the captured pool.",
    "unexpected_write": "A masked lane has an observed destination.",
    "duplicate_write": "Two source lanes claim the same physical word.",
    "state_mismatch": "The next input snapshot differs from the preceding output.",
    "value_mismatch": "An active word differs from its expected source bits.",
    "untouched_changed": "A word outside the scheduled destinations changed.",
}


def _pages(events: list[_Row], line: int, kind: str) -> _Reasons:
    """Keep actual issuing, closing and lifetime events even for equal steps."""
    fault = events[line - 1]
    pending: dict[int, int] = {}
    anchors: _Reasons = {}
    page = fault["target"] if kind == "pending_target" else fault["block"]
    latest: dict[str, int] = {}
    for i, event in enumerate(events[: line - 1], 1):
        op = event["op"]
        if "ticket" in event:
            ticket = event["ticket"]
            if ticket == fault.get("ticket"):
                anchors[i] = "Ticket issued" if op == "plan" else "Earlier callback"
            if event["block"] == page:
                if op == "plan":
                    pending[ticket] = i
                else:
                    pending.pop(ticket, None)
        if (op == "alloc" and event["block"] == page) or event.get("target") == page:
            latest = {"Allocation": i}
        if event.get("target") == fault.get("target") and "target" in fault:
            latest["Destination allocation"] = i
        if "target" in fault and event["block"] == fault["target"] and op == "alloc":
            latest["Destination allocation"] = i
        if page not in (event["block"], event.get("target")):
            continue
        if op == "detach":
            latest["Earlier snapshot"] = i
        if op == "share":
            latest["Page shared"] = i
        if op in ("release", "detach") and event["block"] == page:
            latest["Reference dropped"] = i
    if kind in ("pending_write", "pending_target"):
        anchors.update({i: "Outstanding write" for i in pending.values()})
    if kind == "unknown_ticket":
        return anchors
    for role, i in latest.items():
        if (
            role == "Allocation"
            or (
                role == "Destination allocation"
                and kind in ("busy", "stale_generation")
            )
            or (role == "Earlier snapshot" and kind == "source_changed")
            or (role == "Page shared" and kind == "shared_write")
            or (role == "Reference dropped" and kind in ("released", "not_holder"))
        ):
            anchors.setdefault(i, role)
    return anchors


def explain(model: str, events: list[_Row], finding: _Row) -> tuple[_Row, _Reasons]:
    kind, line = finding["kind"], finding["line"]
    fault = events[line - 1]
    clues: dict[str, int] = {}
    links: _Reasons = {}
    if model == "prefix":
        result = check_continuity(events)
        for i in _context(model, events, line, kind):
            links[i] = (
                "Intervening write"
                if events[i - 1]["step"] == result.write_step
                else "Previous prefix"
            )
        for field in ("logical_block", "slot", "expected", "actual"):
            number = getattr(result, field)
            if type(number) is int:
                clues[field] = number
    elif model == "scatter":
        raw = finding["detail"]
        route = re.fullmatch(
            r"token (\d+), lane (\d+), slot (-?\d+), observed address (-?\d+)", raw
        )
        if route:
            token, lane, slot, observed = map(int, route.groups())
            clues.update(token=token, lane=lane, slot=slot)
            if 0 <= slot < fault["block_size"] * fault["num_blocks"]:
                clues["expected_address"] = slot * fault["width"] + lane
            clues["observed_address"] = observed
        word = re.search(r"\bword (\d+)", raw)
        if word:
            clues["word_index"] = int(word[1])
        if kind == "state_mismatch":
            links[line - 1] = "Previous output"
    elif model == "speculation":
        result_rollback = check_rollback(events)
        for i in _context(model, events, line, kind):
            earlier = events[i - 1]
            if earlier["op"] == "verify" and earlier["generation"] == fault.get(
                "source_generation"
            ):
                links[i] = "Named producer"
            else:
                links[i] = {
                    "verify": "Round opened",
                    "resolve": "Path selected",
                    "copy": "Previous copy",
                }[earlier["op"]]
        for key in ("row", "generation", "source_generation", "slot"):
            if type(fault.get(key)) is int:
                clues[key] = fault[key]
        if result_rollback.node is not None:
            clues["node"] = result_rollback.node
        if type(result_rollback.expected) is int:
            clues["expected"] = result_rollback.expected
        if type(result_rollback.actual) is int:
            clues["actual"] = result_rollback.actual
    else:
        links = _pages(events, line, kind)
        for key in ("block", "generation", "target", "target_generation"):
            if key in fault:
                clues[key] = fault[key]
        word = re.search(r"\bword (\d+)", finding["detail"])
        if word:
            clues["word_index"] = int(word[1])
    return dict(summary=_CAUSE[kind], coordinates=clues), links


def timeline(
    events: list[_Row], line: int, links: _Reasons, kept: list[int]
) -> list[_Row]:
    """Render only known structural metadata. Never serialize a snapshot or a source alias."""
    aliases: dict[str, int] = {}
    tickets: dict[int, int] = {}
    positions = {source: i for i, source in enumerate(kept, 1)}
    rows = []
    for i, event in enumerate(events, 1):
        if "addresses" in event:
            op = "scatter"
            detail = (
                f"{len(event['slot_mapping'])} tokens · {event['width']} words per slot"
            )
        elif "requests" in event:
            op = "batch"
            names = [
                f"A{aliases.setdefault(name, len(aliases) + 1)}"
                for name in event["requests"]
            ]
            detail = ", ".join(names[:6])
            if len(names) > 6:
                detail += f" +{len(names) - 6}"
            detail += f" · {len(event['slot_mapping'])} writes"
        else:
            op = event["op"]
            detail = ""
            if "request" in event:
                actor = aliases.setdefault(event["request"], len(aliases) + 1)
                resource = "block" if "block" in event else "row"
                detail = f"A{actor} · {resource} {event[resource]} · generation {event['generation']}"
                if "target" in event:
                    detail += f" → block {event['target']}"
                if "ticket" in event:
                    detail += (
                        f" · T{tickets.setdefault(event['ticket'], len(tickets) + 1)}"
                    )
        role = (
            "fault"
            if i == line
            else "cause"
            if i in links
            else "kept"
            if i in positions
            else "removed"
        )
        rows.append(
            dict(
                line=i,
                step=event["step"],
                witness_line=positions.get(i),
                op=op,
                description=detail,
                role=role,
                relation=links.get(i),
            )
        )
    return rows
