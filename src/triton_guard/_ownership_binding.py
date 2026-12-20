"""Replay ordered ownership calls, using their returns as the next inputs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_REJECT = 1 << 32
_ACTIONS = {"alloc": 0, "share": 1, "release": 2, "detach": 2, "read": 3, "write": 4}


def bind(events: list[dict[str, Any]], take: Callable[..., int | bool]) -> int | None:
    """Audit a validated recording independently of the certificate extractor.

    Each block stores the last generation, count and read-only flag returned
    by the driver. Keep the alias bits separately. Release to zero clears
    the last bit, so a reused destination has no surviving aliases.
    """
    pages: dict[int, tuple[int, int, int]] = {}
    members: dict[tuple[int, int], int] = {}
    aliases: dict[str, int] = {}
    snapshots: dict[int, list[int]] = {}

    def apply(action: int, block: int, tag: int, actor: int) -> bool:
        current, refs, frozen = pages.get(block, (0, 0, 0))
        member = members.get((block, actor), 0)
        if action == 0:
            known = block in pages
            stamp = take("owner_stamp", int(known), refs, current, tag)
            if known and take("reusable", refs, current, tag) != (stamp != _REJECT):
                raise ValueError("inconsistent allocation decisions")
            if stamp == _REJECT:
                return False
            if stamp != tag:
                raise ValueError("allocation tag disagrees with the recording")
            current = stamp
        elif block not in pages:
            raise ValueError("missing ownership history")

        count = take("owner_refs", action, tag, current, refs, member, frozen)
        if action == 4:
            valid = take("writable", tag, current, refs, member, frozen)
        elif action:
            valid = take("reference", tag, current, refs, member, int(action == 1))
        else:
            valid = True
        if valid != (count != _REJECT):
            raise ValueError("inconsistent ownership decisions")
        if not valid:
            return False
        held = take("owner_member", action, actor, actor, member)
        locked = take("owner_frozen", action, frozen)
        if held not in (0, 1) or locked not in (0, 1):
            raise ValueError("non-binary ownership state")
        if refs + held != count + member:
            raise ValueError("ownership count violates reference conservation")
        pages[block] = current, count, locked
        if held:
            members[block, actor] = held
        else:
            members.pop((block, actor), None)
        return True

    for event in events:
        op = event["op"]
        if op not in _ACTIONS:
            raise ValueError("incomplete ownership history")
        actor = aliases.setdefault(event["request"], len(aliases))
        source = event["block"]
        if not apply(_ACTIONS[op], source, event["generation"], actor):
            return int(event["step"])
        if op in ("alloc", "write"):
            snapshots.pop(source, None)
        if op != "detach":
            continue

        # Each failure ends this local replay. No partially completed
        # detach can supply state to a later operation.
        target = event["target"]
        if not apply(0, target, event["target_generation"], actor):
            return int(event["step"])
        old = snapshots.get(source)
        words = event.get("words")
        vectors = [event.get(k) for k in ("before", "retained", "copied")]
        if (
            not words
            or any(not isinstance(v, list) or len(v) != words for v in vectors)
            or (old is not None and len(old) != words)
        ):
            raise ValueError("incomplete ownership snapshot")
        for i in range(words):
            retained, copied = event["retained"][i], event["copied"][i]
            if not take("cow", source, target, event["before"][i], retained, copied):
                return int(event["step"])
            if old is not None and not take(
                "cow", source, target, old[i], retained, copied
            ):
                return int(event["step"])
        snapshots[source] = event["retained"]
        snapshots[target] = event["copied"]
    return None
