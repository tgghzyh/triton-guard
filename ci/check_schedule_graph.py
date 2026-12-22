"""Exhaust the finite control graph of two callers sharing a single KV page."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict, deque
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ci"))

from check_scheduler import compare  # noqa: E402

from triton_guard.schedule import OPS, _Machine, _projection  # noqa: E402


class State(NamedTuple):
    phase: tuple[int, int] = (0, 0)
    holders: int = 0
    epoch: int = 0
    writer: int = 0
    waiting: int = 0
    used: int = 0


def actions():
    # Enumerate both valid and mistimed generations and ticket identities.
    for who, op in product((1, 2), range(11)):
        for epoch in (1, 2) if op >= 4 else (0,):
            for ticket in (1, 2) if op in (8, 9) else (0,):
                yield who, op, epoch, ticket


def edge(s, action):
    """Independent bit-mask semantics. Predict a receipt even for illegal actions."""
    who, op, tag, ticket = action
    phase = s.phase[who - 1]
    mask = 1 << (who - 1)
    h = s.holders
    owner = bool(mask & h)
    busy = owner and bool(s.waiting)
    ready = phase == 1
    sole = h == mask
    valid = (
        phase == 0,
        ready and not busy,
        phase == 2 and not busy,
        ready and not owner,
        h == 0 and tag == s.epoch + 1,
        sole and s.phase[2 - who] == 1 and bool(s.writer),
        owner and bool(s.writer),
        sole,
        sole and not (s.used & (1 << ticket)),
        sole and ticket == s.waiting,
        owner,
    )[op]
    if op >= 4:
        valid = bool(
            valid
            and ready
            and (op == 4 or tag == s.epoch)
            and (op == 9 or not s.waiting)
        )
    phase_after = list(s.phase)
    phase_after[who - 1] = (1, 2, 1, 3)[op] if op < 4 else 1
    if op == 4:
        h = mask
    if op == 5:
        h = 3
    if op == 10:
        h &= ~mask
    writer = s.writer
    if op in (4, 8) or not h:
        writer = 0
    if op in (7, 9):
        writer = who
    wait = ticket if op == 8 else 0 if op == 9 else s.waiting
    ns = State(
        tuple(phase_after),
        h,
        tag if op == 4 else s.epoch,
        writer,
        wait,
        s.used | (1 << ticket) if op == 8 else s.used,
    )
    return valid, ns


def inspect(machine):
    p = machine.pages.get(1)
    owners = sum(1 << (r - 1) for r in p.owners) if p else 0
    writer = 0
    if p and p.stamp:
        event = machine.receipts[p.stamp - 1]
        if (
            event[1] not in (7, 9)
            or event[4] != p.generation
            or p.published != p.generation
        ):
            raise ValueError("producer not live in the current generation")
        writer = event[2]
    elif p and p.published:
        raise ValueError("publication has no source")
    waiting = p.ticket if p else 0
    if set(machine.issued) - machine.completed != ({waiting} if waiting else set()):
        raise ValueError("unmatched ticket accounting")
    return State(
        tuple(machine.phases.get(r, 0) for r in (1, 2)),
        owners,
        p.generation if p else 0,
        writer,
        waiting,
        sum(1 << k for k in machine.issued),
    )


def transition(machine, s, action):
    who, op, epoch, ticket = action
    expected, target = edge(s, action)
    m = deepcopy(machine)
    i = m.position
    row = [i, op, who, int(op >= 4), epoch, 3 - who if op == 5 else 0, ticket]
    receipt = row + [
        target.phase[who - 1],
        target.holders.bit_count() if op >= 4 else 0,
        int(bool(target.waiting)) if op >= 4 else 0,
    ]
    try:
        m.step(512, row, row.copy(), receipt)
    except ValueError as error:
        if expected:
            raise ValueError(f"unexpected rejection at {s} {action}") from error
        return None
    if not expected or inspect(m) != target:
        raise ValueError(f"unexpected successor at {s} {action}, observed {inspect(m)}")
    if op in (5, 6):
        result = m.consumptions[-1]
        if (
            result["writer"] != s.writer
            or result["generation"] != s.epoch
            or result["producer"] >= i
        ):
            raise ValueError("read or share credited to the wrong producer")
    return target, m


def explore():
    initial = State()
    queue = deque([(initial, _Machine())])
    seen = {initial}
    reverse = defaultdict(set)
    finished = set()
    calls = {}
    accepted = Counter()
    rejected = 0
    longest = 0
    while queue:
        state, m = queue.popleft()
        longest = max(longest, m.position)
        if state.phase == (3, 3):
            if state.holders or state.waiting or state.writer:
                raise ValueError("terminal state still holds a live resource")
            finished.add(state)
            if state.epoch:
                m.finish(m.position)
                _projection(m.receipts)
                calls.update(dict.fromkeys(m.calls))
                m.calls.clear()
                m.claims.clear()
        for action in actions():
            result = transition(m, state, action)
            if result is None:
                rejected += 1
                continue
            target, successor = result
            accepted[OPS[action[1]]] += 1
            reverse[target].add(state)
            calls.update(dict.fromkeys(successor.calls))
            if target not in seen:
                seen.add(target)
                successor.calls.clear()
                successor.claims.clear()
                queue.append((target, successor))
    # Existential reachability only. Cyclic paths need fairness to terminate.
    distance = {s: 0 for s in finished}
    todo = deque(finished)
    while todo:
        child = todo.popleft()
        for parent in reverse[child]:
            if parent not in distance:
                distance[parent] = distance[child] + 1
                todo.append(parent)
    if distance.keys() != seen or set(accepted) != set(OPS):
        raise ValueError("unreachable retirement or missing action coverage")
    return dict(
        states=len(seen),
        checked=len(seen) * len(list(actions())),
        accepted=sum(accepted.values()),
        rejected=rejected,
        terminal_states=len(finished),
        max_steps_to_drain=max(distance.values()),
        max_representative_depth=longest,
        per_action=dict(accepted),
        decisions=len(calls),
    ), list(calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    driver = parser.parse_args().driver
    if not driver.is_absolute() or not driver.is_file():
        parser.error("provide the absolute path of the compiled replay driver")
    report, calls = explore()
    report["batches"], report["controls"] = compare(driver, calls)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
