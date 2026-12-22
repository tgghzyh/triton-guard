"""Record raw KV word writes from a diagnostic Triton kernel.

Use a new directory for each run. CPU execution uses the Triton interpreter.
The faulty variants are bounded writes in an isolated, synthetic cache.
"""

import argparse
import json
import os
from pathlib import Path

_CASES = ("ok", "missing_write", "wrong_address", "value_mismatch", "untouched_changed")
# Includes the two physical extremes, padding, a repeated destination in a
# later launch, and a partial final tile for widths that are not powers of two.
_SLOTS = ((11, 0, -1, 3), (4, 11, 6), (-1, 8, 1, 7))


def _words(tensor):
    return [value & 0xFFFFFFFF for value in tensor.cpu().flatten().tolist()]


def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def scatter(
        Source,
        Slots,
        Pool,
        Addresses,
        WIDTH: tl.constexpr,
        TILE: tl.constexpr,
        FAULT: tl.constexpr,
    ):
        token = tl.program_id(0)
        slot = tl.load(Slots + token)
        lane = tl.arange(0, TILE)
        index = token * WIDTH + lane
        active = (lane < WIDTH) & (slot >= 0)
        # Only the second launch can request a fault. Slot 10 is unused.
        chosen = (token == 0) & (lane == 0)
        addr = tl.maximum(slot, 0) * WIDTH + lane
        value = tl.load(Source + index, mask=lane < WIDTH, other=0)
        if FAULT == 1:
            active = active & ~chosen
        if FAULT == 2:
            addr = tl.where(chosen, 10 * WIDTH, addr)
        if FAULT == 3:
            value = tl.where(chosen, value ^ 1, value)
        tl.store(Pool + addr, value, mask=active)
        tl.store(Addresses + index, addr, mask=active)
        if FAULT == 4:
            # Deliberately unreported extra write, caught by full readback.
            tl.store(Pool + (10 * WIDTH + lane), 19, mask=chosen)

    return scatter


def capture(out, device, case, width):
    import torch
    import triton

    kernel = _kernel()
    schedule = [
        dict(step=i, num_blocks=3, block_size=4, width=width, slot_mapping=list(row))
        for i, row in enumerate(_SLOTS)
    ]
    out.mkdir(mode=0o700, parents=True)
    with (out / "plan.jsonl").open("x", encoding="utf-8") as plan:
        for item in schedule:
            print(json.dumps(item), file=plan)

    # int32 is only a transport for the two halves of a K/V pair. Include
    # zeros, sign bits, quiet NaNs and the all-ones pattern without FP casts.
    pool = torch.arange(12 * width, dtype=torch.int32, device=device) - 4096
    with (out / "trace.jsonl").open("x", encoding="utf-8") as events:
        for item in schedule:
            step = item["step"]
            slots = torch.tensor(item["slot_mapping"], device=device, dtype=torch.int32)
            size = len(slots) * width
            data = [step * 4096 + i for i in range(size)]
            if step == 0:
                data[:4] = [0, -(2**31), 0x7FC00001, -1]
            src = torch.tensor(data, device=device, dtype=torch.int32)
            before = _words(pool)
            addresses = torch.full_like(src, -1)
            kernel[(len(slots),)](
                src,
                slots,
                pool,
                addresses,
                WIDTH=width,
                TILE=triton.next_power_of_2(width),
                FAULT=_CASES.index(case) if step == 1 else 0,
            )
            record = dict(
                item,
                source=_words(src),
                before=before,
                after=_words(pool),
                addresses=addresses.cpu().tolist(),
            )
            print(json.dumps(record), file=events)
    print(
        json.dumps(
            dict(
                device=device,
                torch=torch.__version__,
                triton=triton.__version__,
                case=case,
                launches=len(schedule),
                width=width,
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--case", choices=_CASES, default="ok")
    parser.add_argument("--width", type=int, choices=(2, 6, 8, 16), default=8)
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["TRITON_INTERPRET"] = "1"
    elif os.environ.get("TRITON_INTERPRET", "0") != "0":
        parser.error("unset TRITON_INTERPRET for a CUDA run")
    capture(args.out, args.device, args.case, args.width)


if __name__ == "__main__":
    main()
