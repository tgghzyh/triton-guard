"""Collect one two-node torchrun experiment into separate node-local directories."""

import argparse
import json
import os
import secrets
import socket
import time
from datetime import timedelta
from pathlib import Path

from triton_guard.distributed_capture import AllReduceCapture
from triton_guard.multinode import (
    _WORDS,
    _check_rank,
    _config,
    _decode,
    _encode,
    _identity,
    _manifest,
    _session,
    _sha,
)


def _layout(args):
    try:
        rank, size, node, local, n = (
            int(os.environ[k])
            for k in (
                "RANK",
                "WORLD_SIZE",
                "GROUP_RANK",
                "LOCAL_RANK",
                "LOCAL_WORLD_SIZE",
            )
        )
    except (KeyError, ValueError) as exc:
        raise ValueError("launch this script with torchrun on two nodes") from exc
    _config(args.run_id, args.backend, n)
    if (
        size != 2 * n
        or not 0 <= rank < size
        or divmod(rank, n) != (node, local)
        or args.local_rank not in (None, local)
        or int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")) != 0
    ):
        raise ValueError("expected two equal torchrun nodes without worker restarts")
    return rank, node, local, n


def _worker(torch, args, rank, local, n):
    # Fingerprints allow host and process comparisons without exporting
    # machine names, kernel identifiers, CUDA UUIDs or PIDs.
    name = socket.gethostname()
    boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    if not name or not boot:
        raise ValueError("capture needs a Linux hostname and kernel boot ID")

    def tag(*parts):
        return _sha(_encode([args.run_id, *parts]))

    fields = dict(
        host=tag("host", name),
        boot=tag("boot", boot),
        process=tag("process", boot, os.getpid()),
        nonce=secrets.token_hex(32),
    )
    if args.backend == "nccl":
        props = torch.cuda.get_device_properties(local)
        uuid = getattr(props, "uuid", None)
        if uuid:
            fields["gpu"] = tag("uuid", str(uuid))
        else:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            index = str(local) if visible is None else visible.split(",")[local].strip()
            fields["gpu"] = tag("visible device", index)
    return _identity(rank, args.run_id, args.backend, n, **fields)


def _exchange(torch, device, payload):
    # Fixed-size byte tensors work with NCCL and Gloo and avoid pickled objects.
    if len(payload) > 1024:
        raise ValueError("oversized worker metadata")
    data = torch.tensor(
        list(payload.ljust(1024, b"\0")), dtype=torch.uint8, device=device
    )
    dist = torch.distributed
    results = [torch.empty_like(data) for _ in range(dist.get_world_size())]
    dist.all_gather(results, data)
    return [bytes(row.cpu().tolist()).rstrip(b"\0") for row in results]


def _experiment(torch, device, identity, session, path):
    rank = identity["rank"]
    tag = int(session[8:12], 16) + 1
    group = int(session[:8], 16)
    lane = torch.arange(_WORDS, device=device, dtype=torch.float32)
    first = lane + (1 << rank)
    second = (lane + 3) * (rank + 1) + tag
    inputs = [first.cpu().tolist(), second.cpu().tolist()]
    timing = []
    start = time.perf_counter_ns()

    def timed(op, seq, fn, *values, **kwargs):
        begin = time.perf_counter_ns() - start
        result = fn(*values, **kwargs)
        end = time.perf_counter_ns() - start
        timing.append(dict(op=op, seq=seq, begin_ns=begin, end_ns=end))
        return result

    with AllReduceCapture(path, group=group) as trace:
        a = timed("enqueue", 0, trace.enqueue, first, key=group ^ 77)
        b = timed("enqueue", 1, trace.enqueue, second, key=group ^ 78)
        for seq in (0, 1) if rank % 2 == 0 else (1, 0):
            timed("complete", seq, (a, b)[seq].wait)
        outputs = [first.cpu().tolist(), second.cpu().tolist()]
        first.copy_((1 << rank) - lane * (rank + 1) - tag)
        inputs.append(first.cpu().tolist())
        c = timed("enqueue", 2, trace.enqueue, first, key=group ^ 79)
        timed("complete", 2, c.wait)
        outputs.append(first.cpu().tolist())
    raw = path.read_bytes()
    record = dict(
        identity=identity,
        trace_sha256=_sha(raw),
        timing=timing,
        inputs=inputs,
        outputs=outputs,
    )
    _check_rank(record, raw, rank, identity["world_size"], session)
    return _encode(record)


def capture(args):
    rank, node, local, n = _layout(args)
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    if not dist.is_available():
        raise ValueError("install PyTorch with distributed support")
    if args.backend == "nccl":
        if not dist.is_nccl_available() or torch.cuda.device_count() < n:
            raise ValueError("NCCL needs one visible CUDA device per local process")
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        if not dist.is_gloo_available():
            raise ValueError("Gloo is unavailable in this PyTorch build")
        device = torch.device("cpu")
    identity = _worker(torch, args, rank, local, n)
    dist.init_process_group(
        backend=args.backend,
        init_method="env://",
        timeout=timedelta(seconds=args.timeout_seconds),
    )
    try:
        if (dist.get_rank(), dist.get_world_size()) != (rank, 2 * n):
            raise ValueError("process group layout differs from torchrun")
        roster = [_decode(raw) for raw in _exchange(torch, device, _encode(identity))]
        session = _session(roster, args.run_id, args.backend, n)
        if roster[rank] != identity:
            raise ValueError("local worker identity disagrees with process group")
        if local == 0:
            args.out.mkdir(mode=0o700, parents=True)
        dist.barrier()
        record = _experiment(
            torch, device, identity, session, args.out / f"rank-{rank}.jsonl"
        )
        with (args.out / f"rank-{rank}.json").open("xb") as stream:
            stream.write(record)
        receipts = [
            r.decode("ascii")
            for r in _exchange(torch, device, _sha(record).encode("ascii"))
        ]
        if local == 0:
            for i in range(node * n, (node + 1) * n):
                if _sha((args.out / f"rank-{i}.json").read_bytes()) != receipts[i]:
                    raise ValueError(f"rank {i} receipt differs from node-local data")
            with (args.out / "node.json").open("xb") as stream:
                stream.write(_encode(_manifest(node, session, receipts)))
        dist.barrier()
        if local == 0:
            print(
                json.dumps(
                    dict(
                        node_rank=node,
                        run_id=args.run_id,
                        session_sha256=session,
                        ranks=n,
                        backend=args.backend,
                        out=str(args.out),
                    )
                ),
                flush=True,
            )
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", required=True, type=Path, help="New directory local to this node"
    )
    parser.add_argument("--backend", required=True, choices=("gloo", "nccl"))
    parser.add_argument(
        "--run-id", required=True, help="Same fresh label on both nodes"
    )
    parser.add_argument(
        "--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS
    )
    parser.add_argument("--timeout-seconds", type=int, default=120)
    args = parser.parse_args()
    if not 1 <= args.timeout_seconds <= 1800:
        parser.error("--timeout-seconds must be between 1 and 1800")
    try:
        capture(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
