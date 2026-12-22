"""Compare boundary inputs against the compiled Rattle driver and the Python image."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triton_guard import _decisions as image  # noqa: E402
from triton_guard.proof_suite import _batches, _Call, _decision  # noqa: E402


def _boundaries(value: int, width: int) -> list[int]:
    maximum = (1 << width) - 1
    return sorted(
        {
            0,
            1,
            2,
            2**30 - 1,
            2**30,
            2**31 - 1,
            2**31,
            2**32 - 1,
            maximum - 1,
            maximum,
            max(0, value - 1),
            min(maximum, value + 1),
        }
    )


def _direct() -> tuple[list[_Call], dict[str, int]]:
    # Keep the original golden answers. For neighbors, compare two executions
    # of the same contract. A one-field change can leave the verified domain.
    calls: dict[_Call, None] = {}
    arity: dict[str, int] = {}
    for fixture in ("model-cases.json", "layout-cases.json"):
        path = ROOT / "rattle/replay" / fixture
        for name, args, answer in json.loads(path.read_text("utf-8")):
            calls[_decision(name, args, answer)] = None
            arity[name] = len(args)
            function = image.DECISIONS[name]
            for i, value in enumerate(args):
                width = 64 if i in image.WIDE_ARGS.get(name, ()) else 32
                for other in _boundaries(value, width):
                    candidate = args.copy()
                    candidate[i] = other
                    try:
                        expected = function(*candidate)
                    except ValueError as exc:
                        # An internal callee violating its domain is a regression.
                        if (
                            str(exc)
                            != f"{function.__name__} outside Rattle preconditions"
                        ):
                            raise
                        continue
                    calls[_decision(name, candidate, expected)] = None
    if arity.keys() != image.DECISIONS.keys() or len(calls) < 32779:
        raise ValueError(
            f"incomplete coverage: {len(arity)} commands, {len(calls)} vectors"
        )
    return list(calls), arity


def _layouts() -> Iterator[tuple[list[str], str]]:
    # Five functions share a legacy request. Exercise both start-address
    # branches, both gap branches and each signed product limit.
    sizes = (1, 2, 3, 2**31 - 1, 2**31, 2**32 - 1)
    for rows, stride, pitch, bits in itertools.product(
        (2, 3, 2**31, 2**32 - 1), sizes, sizes, (32, 64)
    ):
        for active in sorted({1, stride, max(1, stride - 1)}):
            request = [rows, active, stride, pitch, bits]
            agrees = image.row_one_matches(rows, active, stride, pitch)
            start = (
                image.row_offset(1, 0, active, stride)
                if stride < 2**31
                else image.wide_product(1, stride)
            )
            gap = image.packed_gap(rows, 0, active, stride) if active < stride else 0
            last = image.wide_product(rows - 1, pitch)
            fits = image.product_fits(last, bits)
            actual = f"{agrees} {fits} {last} {start} {gap}".lower()
            product = (rows - 1) * pitch
            expected = (
                f"{pitch == stride} {product < 2 ** (bits - 1)} {product} "
                f"{stride} {stride - active}"
            ).lower()
            if actual != expected:
                raise ValueError(
                    f"Python layout {request}: expected {expected}, got {actual}"
                )
            yield list(map(str, request)), expected


def _compare(
    driver: Path, args: list[str], answers: list[str], arity: dict[str, int]
) -> None:
    run = subprocess.run(
        [str(driver), *args], capture_output=True, text=True, timeout=30
    )
    outputs = run.stdout.splitlines()
    cursor = 0
    for i, expected in enumerate(answers):
        size = arity[args[cursor]] + 1 if arity else 5
        if i >= len(outputs) or outputs[i] != expected:
            actual = outputs[i][:240] if i < len(outputs) else "<missing>"
            command = " ".join(args[cursor : cursor + size])
            raise ValueError(
                f"Rattle {command}: expected {expected!r}, got {actual!r} {run.stderr[:240]}"
            )
        cursor += size
    if run.returncode or cursor != len(args) or len(outputs) != len(answers):
        raise ValueError(
            f"Rattle exit {run.returncode}, expected {len(answers)} answers, "
            f"got {len(outputs)} {run.stderr[:240]}"
        )


def run(driver: Path) -> None:
    calls, arity = _direct()
    checked = 0
    for args, answers in _batches(calls):
        _compare(driver, args, answers, arity)
        checked += len(answers)
    # The production batcher prepends two controls per command.
    if checked != len(calls) + 2 * len(arity):
        raise ValueError("incomplete direct replay")
    layouts = list(_layouts())
    if len(layouts) != 720:
        raise ValueError("incomplete composite layout replay")
    for start in range(0, len(layouts), 128):
        batch = layouts[start : start + 128]
        args = [arg for request, _ in batch for arg in request]
        _compare(driver, args, [answer for _, answer in batch], {})
    print(
        f"Matched {len(calls)} distinct inputs across {len(arity)} direct commands, "
        f"{checked - len(calls)} controls and {len(layouts)} composite layouts"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "driver", type=Path, help="absolute path to the Rattle replay executable"
    )
    path = parser.parse_args().driver
    if not path.is_absolute() or not path.is_file():
        parser.error("expected an absolute path to the Rattle replay executable")
    try:
        run(path)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"{exc}\n")
