"""Replay ordered ownership calls, using their returns as the next inputs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

_REJECT = 1 << 32
_ACTIONS = {"alloc": 0, "share": 1, "release": 2, "detach": 2, "read": 3, "write": 4}
_ISSUES = (
    "ok",
    "busy",
    "stale_generation",
    "stale_write",
    "released",
    "duplicate_share",
    "not_holder",
    "shared_write",
)
_COPY_ISSUES = ("ok", "source_changed", "copy_mismatch")


class _Next(NamedTuple):
    block: int
    actor: int
    old_refs: int
    generation: int
    refs: int
    member: int
    frozen: int


def _reader(
    take: Callable[..., int | bool],
) -> tuple[
    Callable[[dict[str, Any], int, int, int], str],
    Callable[[int, int, int, int, bool], None],
]:
    """Audit a validated recording independently of the certificate extractor.

    Each block stores the last generation, count and read-only flag returned
    by the driver. Keep the alias bits separately. Release to zero clears
    the last bit, so a reused destination has no surviving aliases.
    """
    pages: dict[int, tuple[int, int, int]] = {}
    members: dict[tuple[int, int], int] = {}
    aliases: dict[str, int] = {}
    snapshots: dict[int, list[int]] = {}
    positions: dict[int, int] = {}
    carried: dict[int, int] = {}

    def edge(
        block: int, tag: int, position: int, action: int, pending: int, allocation: bool
    ) -> int:
        current, refs, _ = pages.get(block, (0, 0, 0))
        previous = positions.get(block, 0)
        mode = (1 if previous else 0) if allocation else (2, 3, 4, 5)[action]
        after = (0, pending + 1, pending - 1, pending - 1)[action]
        word = carried.get(block, 0)
        if divmod(word, 2**32) != (current, pending) or previous >= position:
            raise ValueError("previous page state disagrees with the recording")
        result = take(
            "page_chain",
            word,
            block,
            block,
            previous,
            position,
            current,
            tag,
            refs,
            pending,
            after,
            mode,
        )
        blocked = not action and bool(pending)
        if (
            type(result) is not int
            or (blocked and result != 2**64 - 1)
            or (not blocked and divmod(result, 2**32) != (tag, after))
        ):
            raise ValueError("inconsistent page chain result")
        return result

    def blocked(
        block: int, tag: int, position: int, pending: int, allocation: bool
    ) -> None:
        if (
            not pending
            or edge(block, tag, position, 0, pending, allocation) != 2**64 - 1
        ):
            raise ValueError("a pending page must reject early reuse")

    def stage(action: int, block: int, tag: int, actor: int) -> _Next | str:
        current, refs, frozen = pages.get(block, (0, 0, 0))
        member = members.get((block, actor), 0)
        known = int(block in pages)
        issue = take("owner_issue", action, known, tag, current, refs, member, frozen)
        if type(issue) is not int or not 0 <= issue < len(_ISSUES):
            raise ValueError("incomplete or unknown ownership diagnosis")
        if action == 0:
            stamp = take("owner_stamp", known, refs, current, tag)
            if known and take("reusable", refs, current, tag) != (stamp != _REJECT):
                raise ValueError("inconsistent allocation decisions")
            if (stamp == _REJECT) != bool(issue):
                raise ValueError("inconsistent allocation diagnosis")
            if stamp == _REJECT:
                return _ISSUES[issue]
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
        if valid != (count != _REJECT) or valid != (issue == 0):
            raise ValueError("inconsistent ownership decisions")
        if not valid:
            return _ISSUES[issue]
        held = take("owner_member", action, actor, actor, member)
        locked = take("owner_frozen", action, frozen)
        if held not in (0, 1) or locked not in (0, 1):
            raise ValueError("non-binary ownership state")
        if refs + held != count + member:
            raise ValueError("ownership count violates reference conservation")
        if not take("owner_post", action, refs, member, frozen, count, held, locked):
            raise ValueError("inconsistent ownership post-state")
        return _Next(block, actor, refs, current, count, held, locked)

    def publish(change: _Next) -> None:
        pages[change.block] = change.generation, change.refs, change.frozen
        key = (change.block, change.actor)
        if change.member:
            members[key] = change.member
        else:
            members.pop(key, None)

    def copy(event: dict[str, Any], src: _Next, dst: _Next) -> str:
        old = snapshots.get(src.block)
        words = event.get("words")
        vectors = [event.get(k) for k in ("before", "retained", "copied")]
        if (
            not words
            or any(not isinstance(v, list) or len(v) != words for v in vectors)
            or (old is not None and len(old) != words)
        ):
            raise ValueError("incomplete ownership snapshot")
        verified = 0
        issue = 0
        for i in range(words):
            retained, copied = event["retained"][i], event["copied"][i]
            sources = [event["before"][i]]
            if old is not None:
                sources.append(old[i])
            for value in sources:
                issue = take("cow_issue", value, retained, copied)
                if type(issue) is not int or not 0 <= issue < len(_COPY_ISSUES):
                    raise ValueError("unknown copy diagnosis")
                valid = take("cow", src.block, dst.block, value, retained, copied)
                if valid != (issue == 0):
                    raise ValueError("inconsistent copy decisions")
                if issue:
                    break
            if issue:
                break
            verified += 1
        accepted = take(
            "detach_commit",
            src.block,
            dst.block,
            src.actor,
            dst.actor,
            src.old_refs,
            src.refs,
            src.member,
            dst.refs,
            dst.member,
            dst.frozen,
            words,
            verified,
        )
        if accepted != (issue == 0):
            raise ValueError("inconsistent atomic detach decision")
        return _COPY_ISSUES[issue]

    def admit(event: dict[str, Any], position: int, action: int, pending: int) -> str:
        op = event["op"]
        if op not in _ACTIONS:
            raise ValueError("incomplete ownership history")
        actor = aliases.setdefault(event["request"], len(aliases))
        source = event["block"]
        src = stage(_ACTIONS[op], source, event["generation"], actor)
        if isinstance(src, str):
            return src
        if op == "alloc" or (op == "write" and action != 1):
            snapshots.pop(source, None)
        if op != "detach":
            carried[source] = edge(
                source, src.generation, position, action, pending, op == "alloc"
            )
            positions[source] = position
            publish(src)
            return "ok"

        # Each failure ends this local replay. No partially completed
        # detach can supply state to a later operation.
        target = event["target"]
        dst = stage(0, target, event["target_generation"], actor)
        if isinstance(dst, str):
            return dst
        first = edge(source, src.generation, position, 0, 0, False)
        second = edge(target, dst.generation, position, 0, 0, True)
        kind = copy(event, src, dst)
        if kind != "ok":
            return kind
        publish(src)
        publish(dst)
        carried[source], carried[target] = first, second
        positions[source] = positions[target] = position
        snapshots[source] = event["retained"]
        snapshots[target] = event["copied"]
        return "ok"

    return admit, blocked


def bind(
    events: list[dict[str, Any]], take: Callable[..., int | bool]
) -> tuple[str, int | None]:
    admit, _ = _reader(take)
    for position, event in enumerate(events, 1):
        kind = admit(event, position, 0, 0)
        if kind != "ok":
            return kind, int(event["step"])
    return "ok", None
