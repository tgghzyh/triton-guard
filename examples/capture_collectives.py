"""Launch a local PyTorch process group and record three asynchronous SUMs."""

import argparse
import os
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from triton_guard.distributed_capture import AllReduceCapture


def _worker(rank, size, backend, folder):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(
        backend=backend,
        init_method=(folder / "rendezvous").as_uri(),
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=90),
    )
    try:
        lane = torch.arange(64, dtype=torch.float32, device=device)
        first = lane + rank + 1
        second = (lane + 3) * (rank + 1)
        total = size * (size + 1) // 2
        host = torch.arange(64, dtype=torch.float32)

        with AllReduceCapture(folder / f"rank-{rank}.jsonl") as trace:
            a = trace.enqueue(first, key=77)
            b = trace.enqueue(second, key=78)
            # Both requests have been submitted. Ranks can observe completion
            # in different orders while keeping the same collective order.
            for handle in (a, b) if rank % 2 == 0 else (b, a):
                handle.wait()
            torch.testing.assert_close(first.cpu(), host * size + total, rtol=0, atol=0)
            torch.testing.assert_close(second.cpu(), (host + 3) * total, rtol=0, atol=0)
            first.copy_(rank + 1 - lane)
            trace.enqueue(first, key=79).wait()
            torch.testing.assert_close(first.cpu(), total - host * size, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def main():
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", required=True, type=Path, help="New recording directory"
    )
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    args = parser.parse_args()
    if not 2 <= args.world_size <= 128:
        parser.error("--world-size must be between 2 and 128")
    if not dist.is_available():
        parser.error("install a PyTorch build with distributed support")
    if args.backend == "nccl":
        if not dist.is_nccl_available() or torch.cuda.device_count() < args.world_size:
            parser.error("NCCL requires one visible CUDA device per rank")
    elif not dist.is_gloo_available():
        parser.error("Gloo is unavailable in this PyTorch build")
    if os.path.lexists(args.out):
        parser.error("--out must name a new directory")
    args.out.mkdir(mode=0o700, parents=True)
    with TemporaryDirectory(dir=args.out.resolve()) as folder:
        stage = Path(folder)
        mp.spawn(
            _worker, args=(args.world_size, args.backend, stage), nprocs=args.world_size
        )
        for rank in range(args.world_size):
            name = f"rank-{rank}.jsonl"
            os.link(stage / name, args.out / name)
    print(
        f"Verified 3 SUMs on {args.world_size} ranks with {args.backend}. Wrote {args.out}"
    )


if __name__ == "__main__":
    main()
