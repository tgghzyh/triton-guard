"""Recover mandatory arithmetic from the independently consumed Rattle inputs."""

from __future__ import annotations

from collections.abc import Iterator

_Call = tuple[str, tuple[int, ...], int | bool]


def _relation(a: int, b: int, expression: str | None = None) -> str:
    left = expression or str(a)
    if a == b:
        return f"Equal {left} {b}"
    return f"{left} < {b}" if a < b else f"{b} < {left}"


def _required(calls: list[_Call]) -> Iterator[str]:
    # Keep every occurrence until after the check. Only the input stream
    # is available here, never the model's state or its fact list.
    for name, args, result in calls:
        if name == "mapped":
            pos, _, _, logical, size, offset, page, _, _, physical = args
            yield f"Equal ({logical} * {size} + {offset}) {pos}"
            yield f"Equal ({page} * {size} + {offset}) {physical}"
        elif name == "extent":
            length, base, size = args
            yield f"0 < {result}"
            yield f"{result} < {size} + 1"
            yield f"{base} + {result} < {length} + 1"
        elif name == "remaps":
            prior = args[0]
            yield (
                f"Equal {prior} {result}"
                if prior == result
                else f"Equal ({prior} + 1) {result}"
            )
        elif name == "conflict":
            size, start, stop = args[:3]
            older, write, resume = args[-3:]
            yield f"{older} < {write}"
            yield f"{write} < {resume}"
            yield f"{start} < {stop}"
            yield f"{stop} < {size} + 1"
        elif name == "hits":
            before, start, stop, cached = args
            if start < cached:
                yield f"{start} < {cached}"
                yield f"Equal ({before} + {min(stop, cached)}) ({result} + {start})"
            else:
                yield f"{cached} < {start} + 1"
                yield f"Equal {before} {result}"
        elif name == "owner_issue":
            action, known, tag, current, refs, member, frozen = args
            if action == 0:
                yield _relation(refs, 0)
                if known:
                    yield _relation(current + 1, tag, f"({current} + 1)")
            elif action == 4:
                yield _relation(tag, current)
                yield _relation(refs, 1)
                yield _relation(member, 1)
                yield _relation(frozen, 0)
            else:
                join = int(action == 1)
                yield _relation(tag, current)
                yield _relation(refs, 0)
                yield _relation(member + join, 1, f"({member} + {join})")
        elif name == "owner_post":
            _, refs, member, _, count, held, _ = args
            yield f"Equal ({refs} + {held}) ({count} + {member})"
        elif name == "cow_issue":
            expected, retained, copied = args
            yield _relation(expected, retained)
            yield _relation(expected, copied)
        elif name == "detach_commit":
            _, _, actor, owner, refs, remaining, _, joined, _, _, words, verified = args
            yield f"Equal {actor} {owner}"
            yield f"Equal {refs} ({remaining} + {joined})"
            yield _relation(verified, words)
        elif name == "open_round":
            _, _, _, _, row, pool, width, live = args
            yield f"0 < {live}"
            yield f"{live} < {width} + 1"
            yield f"Equal {pool} {width}"
            if result != 2**64 - 1:
                yield f"Equal ({row} * {width}) {result}"
        elif name == "draft_parent":
            _, child, code = args
            yield f"{code} < {child} + 1"
        elif name == "extend":
            live, child, parent, prior = args
            if child >= live:
                yield f"{live} < {child} + 1"
            else:
                yield f"{child} < {live}"
                yield f"{parent} < {child} + 1"
                yield _relation(parent, prior)
                if result:
                    yield f"Equal ({child} + 1) {result}"
                    yield f"{prior} < {result}"
        elif name == "select":
            row, width, code = args
            yield f"Equal ({row} * {width} + {code}) ({result} + 1)"
            yield f"Equal ({row} * {width} + {code - 1}) {result}"
        elif name == "newer":
            previous, proposed = args
            if previous > proposed:
                yield f"{proposed} < {previous} + 1"
                yield f"Equal {previous} ({proposed} + {previous - proposed})"
            else:
                yield _relation(previous, proposed)
        elif name == "ticket_link":
            _, _, number, original, index, issued = args
            yield _relation(number, original)
            yield _relation(issued, index)
        elif name == "ticket_step":
            phase, action, owner, actor, page, block, issued_tag, tag = args
            yield _relation(phase, 0)
            yield _relation(result, 3)
            if phase and action != 1:
                yield _relation(owner, actor)
                yield _relation(page, block)
                yield _relation(issued_tag, tag)
        elif name == "ticket_count":
            action, prior = args
            lo, hi = (prior, result) if action == 1 else (result, prior)
            yield f"Equal ({lo} + 1) {hi}"


def _additional(calls: list[_Call]) -> Iterator[str]:
    # Generate these even if the original model stopped at the first fault.
    for name, args, value in calls:
        if name == "event_order":
            older, newer, consecutive = args
            if consecutive:
                yield f"Equal ({older} + 1) {newer}"
            else:
                yield f"{older} < {newer} + 1"
        elif name == "ordered":
            yield f"{args[0]} < {args[1]}"
        elif name == "transition":
            older, newer, length, prefix, end, remaps, hits = args
            yield f"{older} < {newer}"
            yield _relation(length, prefix)
            yield f"{prefix} < {end} + 1"
            yield _relation(remaps, 0)
            yield _relation(hits, 0)
        elif name == "slot":
            page, width, offset = args
            yield f"Equal ({page} * {width} + {offset}) {value}"
        elif name == "planned_row":
            previous, owner, actor, start, end, actual_start, actual_end = args
            yield f"Equal {owner} {actor}"
            yield f"Equal {start} {actual_start}"
            yield f"Equal {end} {actual_end}"
            yield f"{start} < {end} + 1"
            yield f"Equal ({value} + {start}) ({previous} + {end})"
        elif name == "snapshot_extent":
            words, *lengths = args
            yield f"0 < {words}"
            for length in lengths:
                yield f"Equal {words} {length}"
        elif name == "consume":
            cursor, total, index, expected, step, planned, width = args
            yield f"{cursor} < {total}"
            yield f"Equal {cursor} {index}"
            yield f"Equal {expected} {step}"
            yield f"Equal {planned} {width}"
            yield f"Equal ({cursor} + 1) {value}"
        elif name == "round_issue":
            base, row, width = args[:3]
            yield f"Equal ({row} * {width}) {base}"
        elif name == "ticket_fence":
            yield _relation(args[0], 0)
            yield _relation(args[1], 0)


def bind_claims(calls: list[_Call], goals: list[str]) -> list[str]:
    """Require an ordered subsequence among the producer's finer-grained facts."""
    remaining = iter(goals)
    found = False
    for required in _required(calls):
        found = True
        if required not in remaining:
            raise ValueError(
                f"missing or out-of-order arithmetic obligation: {required}"
            )
    if not found:
        # An empty old row can disagree with a new prefix even if no
        # physical write or protected page exists in either event.
        for name, args, _ in calls:
            if name == "transition":
                older, newer = args[:2]
                if f"{older} < {newer}" not in remaining:
                    raise ValueError("missing prefix transition arithmetic")
                found = True
        if not found:
            raise ValueError("no independently reconstructed arithmetic obligations")
    combined = goals.copy()
    for extra in _additional(calls):
        if len(combined) >= 65536:
            raise ValueError("too many arithmetic obligations for one proof")
        combined.append(extra)
    return combined
