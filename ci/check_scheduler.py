"""Differential test of the compiled scheduler primitives on fixed finite domains."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triton_guard.proof import _invoke  # noqa: E402
from triton_guard.proof_suite import _batches, _decision  # noqa: E402
from triton_guard.schedule import _PHASE, OPS, _Machine  # noqa: E402

MAX = (1 << 32) - 1
REJECT = MAX + 1
COUNTS = (*range(33), MAX - 1, MAX)
POSITIONS = (0, 1, 2, 511, 512, MAX - 1, MAX)
IDS = (0, 1, 2, MAX - 1, MAX)
# Vary identity, block and generation matches independently. Include both
# directions of the off-by-one errors at each end of the unsigned range.
PAIRS = ((0, 0), (1, 1), (MAX, MAX), (0, 1), (1, 0), (MAX - 1, MAX), (MAX, MAX - 1))
BITS = (0, 1)
PAGES = range(4, 11)
# Each Cartesian product stays inside the respective Rattle preconditions.
DOMAINS = {
    "sched_phase": (range(4), range(11)),
    "sched_fence": (range(4), COUNTS, COUNTS),
    "kv_refs": (PAGES, COUNTS, BITS, BITS),
    "kv_pending": (PAGES, BITS),
    "kv_epoch": (COUNTS, COUNTS, BITS),
    "capture_position": (POSITIONS,) * 5,
    "capture_field": (POSITIONS,) * 3,
    "owner_member": ((0, 1, 2, 3, 4, MAX), IDS, IDS, (0, 1, 2, MAX)),
    "ticket_link": (range(4), range(1, 4), IDS, IDS, POSITIONS, POSITIONS),
    "joined": (POSITIONS,) * 2,
    "sched_commit": (
        range(4),
        range(4),
        COUNTS,
        (0, 1, 2, 32, MAX),
        (0, 1, 2, 3, 4, MAX),
    ),
    "kv_commit": (range(4), PAGES, COUNTS, BITS, BITS, BITS),
    "kv_visible": (PAGES, COUNTS[1:], COUNTS, BITS),
    "kv_consume": (PAGES, COUNTS, COUNTS, BITS),
    "kv_origin": (PAGES, POSITIONS, POSITIONS, POSITIONS),
    "kv_completion": (PAGES, IDS, IDS, PAIRS, PAIRS, PAIRS),
}
# owner_member and kv_visible update state and have no rejection value. A
# successful last release has zero refs, whereas a successful first issue
# at event zero has ticket origin zero.
INVALID = {
    "sched_phase": 4,
    "sched_fence": False,
    "kv_refs": REJECT,
    "kv_pending": 2,
    "kv_epoch": 0,
    "capture_position": 0,
    "capture_field": False,
    "ticket_link": REJECT,
    "joined": False,
    "sched_commit": False,
    "kv_commit": False,
    "kv_consume": False,
    "kv_origin": False,
    "kv_completion": False,
}


def reference(name, args):
    """Independent scalar expectations, using unbounded integer arithmetic."""
    if name == "sched_phase":
        phase, op = args
        transitions = {(0, 0): 1, (1, 1): 2, (2, 2): 1, (1, 3): 3}
        return 1 if phase == 1 and op in PAGES else transitions.get(args, 4)
    if name == "sched_fence":
        op, held, pending = args
        return pending == 0 and (held == 0 or op in (1, 2))
    if name == "kv_epoch":
        previous, tag, fresh = args
        return tag if tag > 0 and tag - previous == fresh else 0
    if name == "kv_refs":
        op, refs, member, peer = args
        allowed = {
            4: (refs, member) == (0, 0),
            5: 0 < refs < MAX and member and not peer,
            6: refs > 0 and member,
            10: refs > 0 and member,
        }
        if not allowed.get(op, refs == member == 1):
            return REJECT
        return refs + int(op in (4, 5)) - int(op == 10)
    if name == "kv_pending":
        op, busy = args
        # Each operation lists results for an idle and a pinned page.
        return {8: (1, 2), 9: (2, 0)}.get(op, (0, 2))[busy]
    if name == "kv_visible":
        op, generation, published, last = args
        if op in (7, 9):
            return generation
        return 0 if op in (4, 8) or (op == 10 and last) else published
    if name == "kv_consume":
        op, generation, published, pending = args
        return op not in (5, 6) or (pending == 0 and generation == published > 0)
    if name == "kv_origin":
        op, seq, prior, source = args
        # The producer at event i is represented by i + 1. Event zero is
        # therefore distinguishable from a missing producer.
        return 0 < source == prior <= seq if op in (5, 6) else source == 0
    if name == "kv_completion":
        op, pending, observed, actor, issuer, block, issued_block, tag, issued_tag = (
            args
        )
        if op == 9:
            return pending > 0 and (pending, actor, block, tag) == (
                observed,
                issuer,
                issued_block,
                issued_tag,
            )
        return pending == 0 and (observed > 0) == (op == 8)
    if name == "capture_position":
        cursor, planned, worker, observer, seal = args
        if cursor < seal and {planned, worker, observer} == {cursor}:
            return cursor + 1
        return 0
    if name == "capture_field":
        return len(set(args)) == 1
    if name == "owner_member":
        action, actor, tracked, prior = args
        if action == 0:
            return int(tracked == actor)
        if tracked == actor and action in (1, 2):
            return int(action == 1)
        return prior
    if name == "ticket_link":
        phase, action, ticket, issued_ticket, index, origin = args
        issue = (phase, action) == (0, 1) and origin == index
        settle = phase == 1 and action in (2, 3) and origin < index
        return origin if ticket == issued_ticket and (issue or settle) else REJECT
    if name == "joined":
        expected, observed = args
        return expected == observed and expected != 0
    if name == "sched_commit":
        phase, op, held, pending, observed = args
        # Positive edges only: a pair of matching rejection codes is never
        # an admissible observation.
        return pending == 0 and (
            (phase, op, observed) in {(1, 1, 2), (2, 2, 1)}
            or (held == 0 and (phase, op, observed) in {(0, 0, 1), (1, 3, 3)})
        )
    if name == "kv_commit":
        phase, op, refs, member, peer, pending, after_phase, count, busy = args
        # Compare the measured successor using conservation equations.
        # No production transition function or scalar oracle supplies it.
        if not (
            phase == after_phase == 1 and pending == (op == 9) and busy == (op == 8)
        ):
            return False
        if op == 4:
            return (refs, member, count) == (0, 0, 1)
        if not (member and refs):
            return False
        if op == 5:
            return peer == 0 and count - refs == 1
        if op == 10:
            return refs - count == 1
        return refs == count and (op == 6 or refs == 1)
    raise ValueError(f"no independent oracle for {name}")


def samples(name, axes):
    if name == "kv_completion":
        for op, pending, observed, actors, blocks, tags in product(*axes):
            yield (op, pending, observed, *actors, *blocks, *tags)
        return
    if name != "kv_commit":
        yield from product(*axes)
        return
    # Exhaust the six input axes. For each input use ten candidate successor
    # triples: try all lifecycle outcomes and perturb one measured field at
    # a time. A wrapped count is deliberately proposed on under/overflow.
    for state in product(*axes):
        _, op, refs, *_ = state
        count = (refs + {4: 1, 5: 1, 10: -1}.get(op, 0)) & MAX
        busy = int(op == 8)
        for phase in (0, 1, 2, 3, 4, MAX):
            yield (*state, phase, count, busy)
        yield (*state, 1, count ^ 1, busy)
        for altered in (busy ^ 1, 2, MAX):
            yield (*state, 1, count, altered)


def finite_cases():
    if OPS != tuple(
        "start preempt resume finish alloc share read write issue complete release".split()
    ):
        raise ValueError("scheduler operation numbering changed")
    if len(_PHASE) != 4 or any(len(row) != 11 for row in _PHASE):
        raise ValueError("scheduler phase table shape changed")
    calls = []
    counts = Counter()
    rejected = Counter()
    for name, axes in DOMAINS.items():
        for args in samples(name, axes):
            want = reference(name, args)
            if name == "sched_phase" and _PHASE[args[0]][args[1]] != want:
                raise ValueError(f"_PHASE{args} differs from expected {want}")
            calls.append(_decision(name, list(args), want))
            counts[name] += 1
            if name in INVALID and want == INVALID[name]:
                rejected[name] += 1
    for name in INVALID:
        if not 0 < rejected[name] < counts[name]:
            raise ValueError(f"missing positive or rejection cases for {name}")
    return calls, counts, rejected


def history():
    """Drive the actual Python emitter through a full 32-holder lifecycle."""
    actors = [*range(1, 32), MAX]
    machine = _Machine()
    events = []

    def add(op, actor, phase=1, generation=0, refs=0, peer=0, ticket=0):
        block = MAX if generation else 0
        row = [len(events), op, actor, block, generation, peer, ticket]
        events.append((row, row + [phase, refs, int(op == 8)]))

    for actor in actors:
        add(0, actor)
    add(4, 1, generation=1, refs=1)
    add(7, 1, generation=1, refs=1)
    for count, peer in enumerate(actors[1:], 2):
        add(5, 1, generation=1, refs=count, peer=peer)
    add(1, MAX, phase=2)
    add(2, MAX)
    add(6, MAX, generation=1, refs=32)
    for remaining, actor in zip(range(31, 0, -1), actors[1:], strict=True):
        add(10, actor, generation=1, refs=remaining)
    for actor, generation, ticket in [(1, 1, MAX), (MAX, 2, 1)]:
        if generation == 2:
            add(4, actor, generation=generation, refs=1)
        add(7, actor, generation=generation, refs=1)
        add(8, actor, generation=generation, refs=1, ticket=ticket)
        add(9, actor, generation=generation, refs=1, ticket=ticket)
        add(6, actor, generation=generation, refs=1)
        add(10, actor, generation=generation)
    for actor in actors:
        add(3, actor, phase=3)
    # The same physical block carries both a generation and a one-based
    # producer position. Follow the two publications independently.
    published = stamp = 0
    for row, obs in events:
        start = len(machine.calls)
        machine.step(len(events), row, row.copy(), obs)
        seq, op, _, _, tag, _, _ = row
        if op not in PAGES:
            continue
        observed = machine.calls[start:]
        last = int(op == 10 and obs[8] == 0)
        visible = Counter(args for name, args, _ in observed if name == "kv_visible")
        if visible != Counter([(op, tag, published, last), (op, seq + 1, stamp, last)]):
            raise ValueError(f"event {seq}: incomplete generation or producer update")
        for guard in ("kv_consume", "kv_origin", "kv_completion"):
            calls = [args for name, args, _ in observed if name == guard]
            if len(calls) != 1 or calls[0][0] != op:
                raise ValueError(f"event {seq}: missing or duplicated {guard} check")
        if op in (4, 8) or last:
            published = stamp = 0
        elif op in (7, 9):
            published, stamp = tag, seq + 1
    machine.finish(len(events))
    if (machine.peak, machine.reuses, machine.completed) != (32, 1, {1, MAX}):
        raise ValueError("incomplete scheduler lifecycle")
    if {name for name, _, _ in machine.calls} != DOMAINS.keys():
        raise ValueError("incomplete scheduler command coverage")
    commits = [name for name, _, _ in machine.calls if name.endswith("_commit")]
    if commits != ["sched_commit" if row[1] < 4 else "kv_commit" for row, _ in events]:
        raise ValueError("each event requires its own commit check in order")
    for call in machine.calls:
        name, args, actual = call
        want = reference(name, args)
        if actual != want or type(actual) is not type(want):
            raise ValueError(f"Python scheduler emitted {call}, expected {want}")
    return len(events), machine.calls


def compare(driver, calls):
    seen = batches = 0
    with TemporaryDirectory() as tmp:
        for args, expected in _batches(calls):
            batches += 1
            code, text = _invoke(driver, args, Path(tmp))
            if code:
                raise ValueError(f"driver exit {code} in batch {batches}: {text[:250]}")
            actual = text.split("\n")
            if len(actual) != len(expected):
                raise ValueError(
                    f"batch {batches}: {len(actual)} responses, expected {len(expected)}"
                )
            if actual != expected:
                starts = [
                    i for i, token in enumerate(args) if not token.isdecimal()
                ] + [len(args)]
                for i, (answer, goal) in enumerate(zip(actual, expected, strict=True)):
                    if answer != goal:
                        command = " ".join(args[starts[i] : starts[i + 1]])
                        raise ValueError(
                            f"{command}: got {answer!r}, expected {goal!r}"
                        )
            seen += len(expected)
    # _batches prepends a pair of driver controls per primitive.
    controls = 2 * len(DOMAINS)
    if seen != controls + len(calls):
        raise ValueError("incomplete scheduler replay")
    return batches, controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", nargs="?", type=Path, default=os.getenv("RATTLE_BIN"))
    args = parser.parse_args()
    if not args.driver or not args.driver.is_absolute() or not args.driver.is_file():
        parser.error("pass an absolute path to the built driver or set RATTLE_BIN")
    calls, counts, rejected = finite_cases()
    events, emitted = history()
    batches, controls = compare(args.driver, calls + emitted)
    print(
        json.dumps(
            dict(
                ok=True,
                cases=len(calls),
                per_primitive=counts,
                rejections=rejected,
                events=events,
                emitted=len(emitted),
                controls=controls,
                batches=batches,
                driver_answers=len(calls) + len(emitted) + controls,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
