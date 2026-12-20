"""Check two Mamba-style row offsets against actual, bounded Triton stores."""

import json

from _runtime import load_backend, metadata, parse_args

from triton_guard import check_layout, check_writes

# Select interpreter mode before importing Triton.
options = parse_args(__doc__) if __name__ == "__main__" else None
torch, triton, tl = load_backend(options.device if options else None)


@triton.jit
def _write_steps(buffer, active, pitch, size):
    row = tl.program_id(0)
    step = tl.arange(0, 8)
    index = row * pitch + step
    valid = (step < active) & (index >= 0) & (index < size)
    # A distinct integer per live state makes misplaced writes visible even
    # when the wrong destination is another live slot.
    tl.store(buffer + tl.where(valid, index, 0), row * active + step, mask=valid)


def compare(rows, device):
    stats = {
        "shapes": 0,
        "old_mismatches": 0,
        "corrected_mismatches": 0,
        "guard_disagreements": 0,
        "old_live_errors": 0,
        "old_unused_overwrites": 0,
    }
    for capacity in range(2, 9):
        for active in range(1, capacity + 1):
            stats["shapes"] += 1
            expected = torch.full(
                (rows, capacity), -1, device=device, dtype=torch.int32
            )
            expected[:, :active] = torch.arange(
                rows * active, device=device, dtype=torch.int32
            ).reshape(rows, active)
            for name in ("old", "corrected"):
                buffer = torch.full_like(expected, -1)
                stride = buffer.stride(0)
                pitch = active if name == "old" else stride
                guard = check_layout(
                    rows=rows, cols=active, stride=stride, kernel_stride=pitch, bits=32
                )
                _write_steps[(rows,)](
                    buffer, active, pitch, buffer.numel(), num_warps=1
                )

                writes = check_writes(buffer, expected, active=active)
                live = writes.live_errors
                unused = writes.padding_errors
                mismatch = not writes.ok
                stats[f"{name}_mismatches"] += mismatch
                if name == "old":
                    stats["old_live_errors"] += live
                    stats["old_unused_overwrites"] += unused

                # Check each shape individually. Aggregate counts alone could
                # hide a false positive paired with a false negative.
                shifted = name == "old" and rows == 2 and active < capacity
                expected_live = active if shifted else 0
                expected_unused = min(active, capacity - active) if shifted else 0
                expected_kind = "layout" if mismatch else "ok"
                disagreement = guard.ok != (not mismatch) or guard.kind != expected_kind
                stats["guard_disagreements"] += disagreement
                if disagreement or (live, unused) != (expected_live, expected_unused):
                    stats.setdefault(
                        "first_error",
                        {
                            "case": name,
                            "rows": rows,
                            "capacity": capacity,
                            "active": active,
                            "guard": guard.as_dict(),
                            "expected": expected.tolist(),
                            "actual": buffer.tolist(),
                        },
                    )
    return stats


def main(args):
    groups = {"two_rows": compare(2, args.device), "one_row": compare(1, args.device)}
    passed = all("first_error" not in stats for stats in groups.values())
    if args.json:
        print(json.dumps({"passed": passed, **metadata(args.device), **groups}))
    else:
        print("Triton CPU interpreter" if args.device == "cpu" else "Triton CUDA")
        for group, stats in groups.items():
            print(
                f"{group} ({stats['shapes']} shapes)  "
                f"old mismatches {stats['old_mismatches']}  "
                f"corrected mismatches {stats['corrected_mismatches']}  "
                f"guard disagreements {stats['guard_disagreements']}"
            )
            if "first_error" in stats:
                print(json.dumps(stats["first_error"], indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(options))
