"""Compare the Rattle driver with Python using fixtures or trusted JSON Lines."""

import json
import subprocess
import sys
from pathlib import Path

from triton_guard import (
    check_continuity,
    check_layout,
    check_lifetime,
    check_paged_kv,
    check_rollback,
    check_speculative,
)
from triton_guard.cli import _cases, _records

Request = tuple[tuple[str | int, ...], str | int]
KINDS = {"ok": 0, "layout": 1, "bounds": 2, "overflow": 3}


def compare_batch(binary: Path, label: str, requests: list[Request]) -> None:
    args = [str(arg) for command, _ in requests for arg in command]
    run = subprocess.run(
        [binary, *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        timeout=30,
    )
    actual = run.stdout.splitlines()
    if not requests or len(actual) != len(requests):
        raise ValueError(
            f"{label}: expected {len(requests)} decisions, observed {len(actual)}"
        )
    for (command, answer), got in zip(requests, actual, strict=True):
        want = str(answer).lower()
        if got != want:
            raise ValueError(f"{label} {command}: expected {want}, got {got!r}")


def compare(binary: Path, label: str, data: dict, recorded: str | None = None) -> None:
    reference = check_layout(**data)
    rows, active = data["rows"], data["cols"]
    stride, pitch = data["stride"], data["kernel_stride"]
    bits, storage = reference.bits, reference.storage
    if max(rows, stride, pitch) >= 2**32 or storage >= 2**64:
        raise ValueError(f"{label} requires u32 dimensions and u64 storage")
    if recorded is not None and reference.kind != recorded:
        raise ValueError(f"{label}: python={reference.kind}, fixture={recorded}")

    # Ask Rattle to decide the failure class and first row independently.
    # A clean view uses the zero sentinel since both bases are zero.
    args = (rows, stride, pitch, bits)
    requests: list[Request] = [
        (("layout_inside", rows, active, stride, storage), True),
        (("layout_inside", rows, active, pitch, storage), reference.all_in_bounds),
        (("layout_last_safe", pitch, bits), reference.max_safe_rows - 1),
        (("layout_first", *args), reference.row or 0),
        (("layout_kind", *args, storage), KINDS[reference.kind]),
    ]
    # Verify Python's proposed boundary by adjacent products whenever a
    # u32 row can overflow, even if this particular view is shorter.
    if reference.max_safe_rows < 2**32:
        requests.append(
            (("layout_boundary", pitch, bits, reference.max_safe_rows), True)
        )
    if reference.row is not None:
        if reference.col != 0 or reference.actual is None or reference.expected is None:
            raise ValueError(f"{label}: missing row-start witness")
        requests.extend(
            [
                (("slot", reference.row, stride, 0), reference.expected),
                (("slot", reference.row, pitch, 0), reference.actual),
            ]
        )
    last = (rows - 1) * pitch
    if rows > 1:
        # Retain the original row-one, gap and product checks on their domain.
        expected = f"{pitch == stride} {reference.product_fits} {last} {stride} {stride - active}"
        requests.append(((rows, active, stride, pitch, bits), expected))
    else:
        # The row-one probe is undefined here. One live element per row
        # checks just the base against the exclusive signed limit.
        requests.append(
            (("layout_inside", rows, 1, pitch, 1 << (bits - 1)), reference.product_fits)
        )
    compare_batch(binary, label, requests)
    witness = "" if reference.ok else f" at row {reference.row}, column 0"
    print(f"{label}  {reference.kind}{witness}  last row product {last}")


def compare_slots(binary: Path) -> None:
    # Each record selects one slot inside a physical block. No storage
    # allocation depends on the physical row number or the block width.
    records = [
        (0, 1, 0),
        (1, 8, 2),
        (5, 4, 1),
        (8, 4, 2),
        (2**31, 16, 3),
        (2**32 - 1, 2**32 - 1, 2**32 - 2),
    ]
    for block, capacity, offset in records:
        run = subprocess.run(
            [binary, "slot", str(block), str(capacity), str(offset)],
            text=True,
            check=True,
            stdout=subprocess.PIPE,
            timeout=30,
        )
        slot = int(run.stdout.strip())
        if slot != block * capacity + offset:
            raise ValueError(f"unexpected slot {slot}")
        check_paged_kv(
            block_table=[[block]],
            lengths=[offset + 1],
            prefix_lengths=[offset],
            block_size=capacity,
            num_blocks=block + 1,
            slot_mapping=[slot],
        ).require_ok()
        if offset <= 3:
            check_speculative(
                parents=[[-1] * (offset + 1)],
                accepted=[[offset]],
                committed_slots=[slot],
                cache_rows=[block],
                capacity=capacity,
            ).require_ok()
        print(f"block {block}  capacity {capacity}  offset {offset}  slot {slot}")
    print(f"Matched {len(records)} physical slot calculations")


def compare_copies(binary: Path) -> None:
    # A valid address alone does not identify the producer of a snapshot.
    cases = [
        (1, 8, 8, 10),
        (1, 8, 7, 10),
        (1, 8, 9, 10),
        (1, 8, 8, 9),
        (1, 8, 8, 2),
        (2**32 - 1, 2**32 - 1, 2**32 - 1, (2**32 - 1) * 8 + 2),
    ]
    for row, current, source, slot in cases:
        key = dict(step=5, request="r0", row=row, generation=current)
        result = check_rollback(
            [
                dict(**key, op="verify", capacity=8, parents=[-1, 0, 0, 2]),
                dict(**key, op="resolve", accepted=[0, 2]),
                dict(**key, op="copy", source_generation=source, slot=slot),
            ]
        )
        args = [row, 8, 2, current, source, slot]
        run = subprocess.run(
            [binary, "copy", *map(str, args)],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            timeout=30,
        )
        if run.stdout.strip() != str(result.ok).lower():
            raise ValueError(f"copy {args}: got {run.stdout!r}, python={result.kind}")
        print(
            f"row {row}  slot {slot}  generation {current}  source {source}  {result.kind}"
        )
    print(f"Matched {len(cases)} speculative copy decisions")


def decision(binary: Path, name: str, expected: bool, *args: int) -> None:
    run = subprocess.run(
        [binary, name, *map(str, args)],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        timeout=30,
    )
    if run.stdout.strip() != str(expected).lower():
        raise ValueError(f"{name} {args}: got {run.stdout!r}, expected {expected}")


def compare_conflicts(binary: Path) -> None:
    # The first row matches examples/prefix-overwrite.jsonl. Vary each
    # input to the decision independently, including both timing boundaries.
    m = 2**32 - 1
    cases = [
        (4, 0, 1, 2, 2, 2, 2, 0, 1, 0, 1, 2),
        (4, 1, 4, 2, 2, 2, 2, 1, 0, 3, 7, 9),
        (m, m - 1, m, m, m, m, m, m, 0, m - 2, m - 1, m),
        (4, 2, 3, 2, 2, 2, 2, 0, 1, 0, 1, 2),
        (4, 0, 1, 0, 2, 2, 2, 0, 1, 0, 1, 2),
        (4, 0, 1, 2, 5, 2, 2, 0, 1, 0, 1, 2),
        (4, 0, 1, 2, 2, 5, 2, 0, 1, 0, 1, 2),
        (4, 0, 1, 2, 2, 2, 5, 0, 1, 0, 1, 2),
        (4, 0, 1, 2, 2, 2, 2, 0, 0, 0, 1, 2),
        (4, 0, 1, 2, 2, 2, 2, 0, 1, 1, 1, 2),
        (4, 0, 1, 2, 2, 2, 2, 0, 1, 0, 2, 2),
        (4, 0, 1, 2, 2, 2, 2, 0, 1, 2, 1, 3),
        (4, 0, 1, 2, 2, 2, 2, 0, 1, 0, 3, 2),
    ]
    for args in cases:
        size, start, stop, count, old, page, new, owner, writer, prev, step, end = args
        # Enumerate only the small write, without allocating the prefix.
        prior = range(old * size, old * size + count)
        resumed = range(new * size, new * size + count)
        written = range(page * size + start, page * size + stop)
        hit = (
            owner != writer
            and prev < step < end
            and any(slot in prior and slot in resumed for slot in written)
        )
        decision(binary, "conflict", hit, *args)
    print(f"Matched {len(cases)} combined prefix conflict decisions")


def compare_history(binary: Path) -> None:
    # Keep every actual write range small, even at the u32 limit.
    limit = 2**32 - 1
    writes = [
        (4, 0, 1, 2),
        (4, 2, 3, 2),
        (4, 1, 4, 2),
        (4, 3, 4, 1),
        (1, 0, 1, 0),
        (1, 0, 1, 1),
        (limit, limit - 1, limit, limit),
        (limit, limit - 1, limit, limit - 1),
    ]
    for capacity, start, stop, cached in writes:
        hit = any(i in range(cached) for i in range(start, stop))
        decision(binary, "overlap", hit, capacity, start, stop, cached)
    print(f"Matched {len(writes)} prefix intersections")

    pages = [
        (2, 2, 4, 0),
        (2, 5, 4, 0),
        (5, 2, 4, 3),
        (0, 0, 1, 0),
        (limit, limit, limit, limit - 1),
        (limit, limit - 1, limit, limit - 1),
    ]
    for prior, current, capacity, offset in pages:
        # Observe the same sequence twice without any further writes.
        batch = dict(
            version=1,
            requests=["r0"],
            block_size=capacity,
            num_blocks=max(prior, current) + 1,
            prefix_lengths=[offset + 1],
            lengths=[offset + 1],
            slot_mapping=[],
        )
        result = check_continuity(
            [
                dict(**batch, step=0, block_table=[[prior]]),
                dict(**batch, step=1, block_table=[[current]]),
            ]
        )
        if result.kind not in ("page_changed", "ok"):
            raise ValueError(str(result))
        decision(binary, "page", result.ok, prior, current, capacity, offset)
    print(f"Matched {len(pages)} historical page comparisons")

    stamps = [(0, 0), (1, 2), (2, 1), (limit - 1, limit), (limit, limit)]
    for producer, current in stamps:
        event = dict(request="r0", block=2)
        lifetime = check_lifetime(
            [
                dict(**event, step=0, op="alloc", generation=current),
                dict(**event, step=1, op="write", generation=producer),
            ]
        )
        decision(binary, "generation", lifetime.ok, producer, current)
    print(f"Matched {len(stamps)} generation comparisons")


def compare_models(binary: Path) -> None:
    for name, label in [("model", "history"), ("layout", "layout")]:
        path = Path(__file__).with_name(f"{name}-cases.json")
        rows = json.loads(path.read_text("utf-8"))
        requests = [((command, *values), answer) for command, values, answer in rows]
        compare_batch(binary, label, requests)
        print(f"Matched {len(rows)} {label} controls in one batch")


def main(binary: Path, path: str | None = None) -> None:
    if path is not None:
        count = 0
        for data in _records(path):
            compare(binary, data.pop("name"), data)
            count += 1
        print(f"Matched {count} user views")
        return

    cases = _cases()
    if not cases:
        raise ValueError("empty replay corpus")
    for case in cases:
        for stage in ("before", "after"):
            recorded = case["expected"] if stage == "before" else "ok"
            compare(binary, f"{case['id']} {stage}", case[stage], recorded)
    print(f"Matched {2 * len(cases)} fixture variants")

    # The two row products straddle the signed limit without allocating storage.
    for bits, stride in [(32, 1), (64, 2**32 - 1)]:
        safe_rows = ((1 << (bits - 1)) - 1) // stride + 1
        for rows, outcome in [(safe_rows, "ok"), (safe_rows + 1, "overflow")]:
            spec = dict(
                rows=rows, cols=1, stride=stride, kernel_stride=stride, bits=bits
            )
            compare(binary, f"i{bits} {rows} rows", spec, outcome)
    print("Matched 4 width controls")

    # Exercise precedence and padding with complete views as well as the
    # individual arithmetic controls in layout-cases.json.
    controls = [
        (1, 1, 1, 2**32 - 1, 32, 1, "ok"),
        (2, 1, 1, 2**31, 32, 2, "overflow"),
        (2, 1, 1, 2**31, 64, 2, "bounds"),
        (2, 2, 2, 4, 32, 4, "bounds"),
        (2, 2, 2, 4, 32, 5, "layout"),
        (2**31, 3, 4, 6, 32, 2**33, "layout"),
    ]
    for i, (rows, cols, stride, pitch, bits, storage, outcome) in enumerate(controls):
        spec = dict(
            rows=rows,
            cols=cols,
            stride=stride,
            kernel_stride=pitch,
            bits=bits,
            storage=storage,
        )
        compare(binary, f"layout {i}", spec, outcome)
    print(f"Matched {len(controls)} layout precedence controls")
    compare_slots(binary)
    compare_copies(binary)
    compare_history(binary)
    compare_conflicts(binary)
    compare_models(binary)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: compare.py PATH_TO_REPLAY_BINARY [views.jsonl]")
    main(Path(sys.argv[1]).resolve(strict=True), *sys.argv[2:])
