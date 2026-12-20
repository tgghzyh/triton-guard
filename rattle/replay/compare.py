"""Compare the Rattle driver with Python using fixtures or trusted JSON Lines."""

import subprocess
import sys
from pathlib import Path

from triton_guard import check_layout, check_paged_kv, check_rollback, check_speculative
from triton_guard.cli import _cases, _records


def compare(binary: Path, label: str, data: dict, recorded: str | None = None) -> None:
    reference = check_layout(**data)
    rows, active = data["rows"], data["cols"]
    stride, pitch = data["stride"], data["kernel_stride"]
    if rows < 2 or max(rows, stride, pitch) >= 2**32:
        raise ValueError(f"{label} requires at least two rows and u32 dimensions")
    args = [rows, active, stride, pitch, reference.bits]
    run = subprocess.run(
        [binary, *map(str, args)],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        timeout=30,
    )
    expected = (
        f"{str(pitch == stride).lower()} {str(reference.product_fits).lower()} "
        f"{(rows - 1) * pitch} {stride} {stride - active}"
    )
    if run.stdout.strip() != expected:
        raise ValueError(f"{label}: got {run.stdout!r}, expected {expected!r}")
    agrees, fits, last, *_ = run.stdout.split()
    # The driver reports agreement and width. Resolve the first failure
    # in Python, using the caller's storage length and overflow priority.
    if agrees == "true":
        kind = "ok" if fits == "true" else "overflow"
    elif pitch >= (1 << (reference.bits - 1)):
        kind = "overflow"
    else:
        kind = "bounds" if pitch >= reference.storage else "layout"
    if kind != reference.kind or (recorded is not None and kind != recorded):
        raise ValueError(
            f"{label}: replay={kind}, python={reference.kind}, fixture={recorded}"
        )
    print(f"{label}  {kind}  last row product {last}")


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
    compare_slots(binary)
    compare_copies(binary)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: compare.py PATH_TO_REPLAY_BINARY [views.jsonl]")
    main(Path(sys.argv[1]).resolve(strict=True), *sys.argv[2:])
