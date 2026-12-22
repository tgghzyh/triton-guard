"""Compare the eight inference predicates with independent finite oracles."""

import itertools
import subprocess
import sys
from collections import Counter
from pathlib import Path

from triton_guard._decisions import DECISIONS


def cases():
    bit = (0, 1)
    small = range(6)
    for row, k, width, live in itertools.product(small, small, small, bit):
        visible = (
            range(row + 1) if not width else range(max(0, row + 1 - width), row + 1)
        )
        yield "attention_visible", (row, k, width, live), bool(live and k in visible)
    for (i, j), (s, t) in itertools.product(itertools.combinations(small, 2), repeat=2):
        overlap = set(range(i, j)) & set(range(s, t))
        for a, b, ab, ba in itertools.product(bit, repeat=4):
            yield (
                "memory_race",
                (i, j, s, t, a, b, ab, ba),
                bool(overlap and (a or b) and not (ab or ba)),
            )
    for a, b, x, y in itertools.product(small, repeat=4):
        # The corners attain the exact maximum over the rectangular error set.
        delta = max(abs((a + u) * (b + v) - a * b) for u in (-x, x) for v in (-y, y))
        yield "quant_bound", (a, b, x, y), delta
    for n in range(18):
        for count in range(n + 2):
            yield "quorum", (n, count), count in range(n // 2 + 1, n + 1)
    for a, b, i, j in itertools.product(range(4), repeat=4):
        for live, match in itertools.product(bit, repeat=2):
            yield (
                "replica_ack",
                (a, b, i, j, live, match),
                bool(a and (a, i + 1, 1, 1) == (b, j, live, match)),
            )
        for k in range(4):
            yield (
                "recover_tip",
                (a, b, i, j, k),
                bool(a and a == b and len({i, j, k}) == 1),
            )
    for depth, period in itertools.product(range(8), range(1, 9)):
        for age in range(period):
            # Count ticks in the latest possible legal service schedule.
            since, remaining, ticks = age, depth + 1, 0
            while remaining:
                since += 1
                ticks += 1
                if since == period:
                    since = 0
                    remaining -= 1
            yield "queue_budget", (depth, period, age), ticks
            for pick in (0, 1, 2):
                yield (
                    "queue_head",
                    (1, pick, period, age),
                    pick in ({1} if age == period - 1 else {0, 1}),
                )


def run(driver):
    totals = Counter()
    argv = []
    answers = []

    def flush():
        proc = subprocess.run(
            [str(driver), *argv], capture_output=True, text=True, timeout=30, check=True
        )
        if proc.stdout.splitlines() != answers:
            raise ValueError(
                f"Rattle mismatch in batch ending at case {sum(totals.values())}"
            )
        argv.clear()
        answers.clear()

    for name, args, answer in cases():
        actual = DECISIONS[name](*args)
        if type(actual) is not type(answer) or actual != answer:
            raise ValueError(f"Python mismatch for {name}{args}")
        argv.extend((name, *map(str, args)))
        answers.append(str(answer).lower())
        totals[name] += 1
        if len(answers) == 128:
            flush()
    if answers:
        flush()
    print("Matched", sum(totals.values()), "independent cases", dict(totals))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python ci/check_inference.py /path/to/replay")
    run(Path(sys.argv[1]).resolve(strict=True))
