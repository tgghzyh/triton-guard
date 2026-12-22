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
        if name == "scatter_route":
            active, slot, bound, width, lane, observed = args
            yield _relation(observed, 2**64 - 1)
            if active:
                yield _relation(slot, bound)
                if slot < bound:
                    yield _relation(
                        slot * width + lane, observed, f"({slot} * {width} + {lane})"
                    )
        elif name == "scatter_claim":
            prior, source, value = args
            yield (
                f"0 < {prior}"
                if prior
                else f"Equal ({source + 1} * 4294967296 + {value}) {result}"
            )
        elif name == "scatter_word":
            receipt, address, target, _, value, before = args
            yield f"Equal {address} {target}"
            yield f"Equal {result} {value if receipt else before}"
        elif name == "scatter_effect":
            receipt, _, _, _, value, before, observed = args
            yield _relation(value if receipt else before, observed)
        elif name == "prefix_entry":
            yield f"Equal ({args[0]} * 4294967296 + {args[1]}) {result}"
        elif name == "prefix_chain":
            prior, _, _, old, step, length, covered, _, end, _, _ = args
            yield f"Equal ({old} * 4294967296 + {length}) {prior}"
            yield f"Equal {length} {covered}"
            yield _relation(prior, result)
            if result != prior:
                yield f"Equal ({step} * 4294967296 + {end}) {result}"
        elif name == "mapped":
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
        elif name == "round_chain":
            prior, _, _, last, position, _, tag, _, _, mode, code = args
            yield f"{last} < {position}"
            if result != 2**64 - 1:
                low = 0 if mode == 0 else code if mode == 1 and code else 2**32 - 2
                yield f"Equal ({tag} * 4294967296 + {low}) {result}"
                if last:
                    yield f"{prior} < {result}"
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
        elif name == "page_chain":
            prior, source, block, previous, position, tag, new, _, pending, after, _ = (
                args
            )
            yield f"Equal {source} {block}"
            yield f"{previous} < {position}"
            yield f"Equal ({tag} * 4294967296 + {pending}) {prior}"
            if result != 2**64 - 1:
                yield f"Equal ({new} * 4294967296 + {after}) {result}"
        elif name == "ticket_span":
            prior, phase, action, number, _, position, issued = args[:7]
            if phase == 1:
                yield f"Equal ({issued} * 4294967296 + {number}) {prior}"
            if result != 2**64 - 1:
                if action == 1:
                    yield f"Equal ({position} * 4294967296 + {number}) {result}"
                else:
                    yield f"Equal {result} 1"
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


def _history(calls: list[_Call]) -> Iterator[str]:
    """Instantiate cumulative invariants from the independently bound stream.

    Keep per-key totals so intervening operations on unrelated keys cannot
    contribute to a page's balance, request length or draft round distance.
    """
    counts: dict[int, tuple[int, int, int]] = {}
    pinned: dict[int, int] = {}
    growth: dict[int, tuple[int, int]] = {}
    rounds: dict[int, tuple[int, int]] = {}
    retired: dict[int, int] = {}
    for name, args, value in calls:
        if name == "page_chain":
            block, current, tag = args[2], args[5], args[6]
            pending, after, mode = args[-3:]
            if mode <= 2 and block not in counts:
                continue
            issued, done, stopped = counts.get(block, (0, 0, 0))
            yield f"Equal ({pending} + {done} + {stopped}) {issued}"
            if pending:
                yield f"Equal {pinned[block]} {current}"
            if value == 2**64 - 1:
                yield f"({done} + {stopped}) < {issued}"
                continue
            if mode <= 2:
                yield f"Equal ({done} + {stopped}) {issued}"
                continue
            if pending:
                yield f"Equal {pinned[block]} {tag}"
            else:
                pinned[block] = tag
            issued += int(mode == 3)
            done += int(mode == 4)
            stopped += int(mode == 5)
            counts[block] = issued, done, stopped
            yield f"Equal ({after} + {done} + {stopped}) {issued}"
        elif name == "prefix_chain":
            prior, owner, _, _, _, length, _, prefix, end, _, _ = args
            initial, written = growth.get(owner, (length, 0))
            yield f"Equal ({initial} + {written}) {length}"
            if prior < value:
                written += end - prefix
                growth[owner] = initial, written
                yield f"Equal ({initial} + {written}) {end}"
        elif name == "round_chain" and value != 2**64 - 1:
            row, tag = args[2], args[6]
            initial, distance = rounds.get(row, (value, 0))
            yield f"({initial} + {distance}) < {value} + 1"
            rounds[row] = initial, distance + 1
            if row in retired:
                yield f"{retired[row]} < {tag}"
            if value % 2**32 == 2**32 - 2:
                retired[row] = tag


def _additional(calls: list[_Call]) -> Iterator[str]:
    # Generate these even if the original model stopped at the first fault.
    for name, args, value in calls:
        if name == "scatter_route":
            active, slot, slots, width, lane, destination = args
            yield f"{lane} < {width}"
            if active and not value:
                yield f"{destination} < {slots} * {width}"
        elif name == "scatter_word" and args[0]:
            receipt, _, _, source, payload, _ = args
            yield f"Equal ({source + 1} * 4294967296 + {payload}) {receipt}"
        elif name == "event_order":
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
        elif name == "page_chain":
            # The inputs used to instantiate the finite-history premises
            # must agree even when a release precedes an unfinished write.
            _, _, _, _, _, current, tag, refs, pending, after, mode = args
            if value == 2**64 - 1:
                yield f"0 < {pending}"
                yield f"{mode} < 3"
                continue
            if mode <= 2:
                yield f"Equal {pending} 0"
                yield f"Equal {after} 0"
            if mode <= 1:
                yield f"Equal {refs} 0"
                if mode == 1:
                    yield f"Equal ({current} + 1) {tag}"
            else:
                yield f"Equal {current} {tag}"
                yield f"0 < {refs}"
            if mode > 2:
                yield f"Equal {refs} 1"
                if pending:
                    yield f"0 < {pending}"
                    yield f"2 < {mode}"
                if mode == 3:
                    yield f"Equal ({pending} + 1) {after}"
                else:
                    yield f"Equal ({after} + 1) {pending}"
        elif name == "prefix_chain" and args[0] < value:
            _, owner, actor, _, _, length, _, prefix, end, changes, hits = args
            yield f"Equal {owner} {actor}"
            yield f"Equal {length} {prefix}"
            yield f"Equal ({length} + {end - prefix}) {end}"
            yield f"Equal {changes} 0"
            yield f"Equal {hits} 0"
        elif name == "round_chain" and value != 2**64 - 1:
            prior, previous, row, last, _, current, tag, owner, actor, mode, code = args
            yield f"Equal {previous} {row}"
            yield f"{code} < 4294967294"
            if mode == 0:
                if last:
                    yield f"Equal ({current} * 4294967296 + 4294967294) {prior}"
                    yield f"{current} < {tag}"
                else:
                    yield f"Equal {prior} 0"
            else:
                yield f"Equal {owner} {actor}"
                yield f"Equal {current} {tag}"
                low = 0 if mode == 1 else code
                yield f"Equal ({current} * 4294967296 + {low}) {prior}"
                if mode == 2:
                    yield f"0 < {code}"
        elif name == "ticket_span" and value != 2**64 - 1:
            receipt, phase, action, ticket, issued, at, origin = args[:7]
            yield f"Equal {ticket} {issued}"
            yield f"0 < {origin}"
            if action == 1:
                yield f"Equal {phase} 0"
                yield f"Equal {receipt} 0"
                yield f"Equal {at} {origin}"
                yield f"1 < {value}"
            else:
                yield f"Equal {phase} 1"
                yield f"1 < {receipt}"
                yield f"{origin} < {at}"
                for k in (7, 9, 11):
                    yield f"Equal {args[k]} {args[k + 1]}"
    yield from _history(calls)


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
