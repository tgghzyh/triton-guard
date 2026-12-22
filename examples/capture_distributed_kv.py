"""Record a three-step, two-node sharded KV experiment via torchrun."""

import argparse
import json
from datetime import timedelta
from pathlib import Path

from capture_multinode import _exchange, _layout, _worker

from triton_guard.distributed_capture import AllReduceCapture
from triton_guard.distributed_kv import _manifest, _plan
from triton_guard.multinode import _decode, _encode, _session, _sha


def _receipts(torch, device, raw):
    return [
        value.decode("ascii")
        for value in _exchange(torch, device, _sha(raw).encode("ascii"))
    ]


def _experiment(torch, device, identity, plan, path):
    rank = identity["rank"]
    head = plan["shards"][rank][0]
    root = _sha(_encode(plan))
    previous = root
    group = int(root[:8], 16)
    cache = torch.zeros(64, device=device, dtype=torch.float32)
    reduction = torch.empty_like(cache)
    owners = torch.zeros(4, device=device, dtype=torch.int64)
    generations = torch.zeros_like(owners)
    history = []

    def bits(tensor):
        return tensor.view(torch.int32).cpu().tolist()

    with AllReduceCapture(path, group=group) as trace:
        for step, mapping in enumerate(plan["slots"]):
            operations = []

            def event(op, block, step=step, operations=operations):
                operations.append(
                    dict(
                        step=step,
                        op=op,
                        block=block,
                        request=f"req-{int(owners[block])}",
                        generation=int(generations[block]),
                    )
                )

            if step == 0:
                for block in (0, 1):
                    owners[block] = 11
                    generations[block] += 1
                    event("alloc", block)
            elif step == 2:
                event("release", 0)
                owners[0] = 29
                generations[0] += 1
                event("alloc", 0)

            slots = torch.tensor(mapping, dtype=torch.int64, device=device)
            addresses = (slots[:, None] * 4 + torch.arange(4, device=device)).flatten()
            base = 1 + int(root[8:12], 16) + head * 512 + step * 64
            source = torch.arange(16, dtype=torch.float32, device=device) + base
            before = bits(cache)
            for block in sorted({slot // 4 for slot in slots.cpu().tolist()}):
                event("write", block)
            # Record exactly the index tensor used by this scatter and every
            # word before/after, including the two pages never touched.
            cache.scatter_(0, addresses, source)
            launch = dict(
                step=step,
                num_blocks=4,
                block_size=4,
                width=4,
                slot_mapping=slots.cpu().tolist(),
                addresses=addresses.cpu().tolist(),
                source=bits(source),
                before=before,
                after=bits(cache),
            )
            for block in (0, 1):
                event("read", block)
            reduction.copy_(cache)
            inputs = reduction.cpu().tolist()
            trace.enqueue(reduction, key=group ^ (step + 1)).wait()
            turn = dict(
                previous=previous,
                ownership=operations,
                scatter=launch,
                owners=owners.cpu().tolist(),
                generations=generations.cpu().tolist(),
                inputs=inputs,
                outputs=reduction.cpu().tolist(),
            )
            history.append(turn)
            # No worker starts the next write until it has received every
            # worker's digest after observing that worker's local wait.
            previous = _sha(_encode(_receipts(torch, device, _encode(turn))))
    return _encode(
        dict(
            identity=identity,
            shard=[head, head + 1],
            steps=history,
            final=previous,
            trace_sha256=_sha(path.read_bytes()),
        )
    )


def capture(args):
    rank, node, local, n = _layout(args)
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    if args.backend == "nccl":
        if not dist.is_nccl_available() or torch.cuda.device_count() < n:
            raise ValueError("NCCL needs one visible GPU per local rank")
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
        plan = _plan(_session(roster, args.run_id, args.backend, n), 2 * n)
        if roster[rank] != identity:
            raise ValueError("rank identity mismatch")
        if local == 0:
            args.out.mkdir(mode=0o700, parents=True)
        if len(set(_receipts(torch, device, _encode(plan)))) != 1:
            raise ValueError("workers disagree on the KV plan")
        record = _experiment(
            torch, device, identity, plan, args.out / f"rank-{rank}.jsonl"
        )
        with (args.out / f"rank-{rank}.json").open("xb") as stream:
            stream.write(record)
        receipts = _receipts(torch, device, record)
        manifest = _manifest(node, plan, receipts)
        if local == 0:
            for i in range(node * n, (node + 1) * n):
                if _sha((args.out / f"rank-{i}.json").read_bytes()) != receipts[i]:
                    raise ValueError(f"rank {i} local receipt mismatch")
            with (args.out / "node.json").open("xb") as stream:
                stream.write(_encode(manifest))
        session = manifest["session_sha256"]
        if len(set(_exchange(torch, device, session.encode("ascii")))) != 1:
            raise ValueError("workers disagree on final receipts")
        if local == 0:
            print(
                json.dumps(
                    dict(
                        node_rank=node,
                        run_id=args.run_id,
                        session_sha256=session,
                        ranks=n,
                        backend=args.backend,
                    )
                ),
                flush=True,
            )
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("gloo", "nccl"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument(
        "--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if not 1 <= args.timeout_seconds <= 1800:
        parser.error("--timeout-seconds must be between 1 and 1800")
    try:
        capture(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
