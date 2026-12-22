"""Record a controlled single-device PyTorch preemption and page reuse run.

Use a fresh output directory. On CUDA select one allocated, idle device
with CUDA_VISIBLE_DEVICES. A pending write waits for acknowledgement.
Its computation may finish before the callback. This is a correctness
experiment with synthetic pages, not a measurement of kernel overlap.
"""

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_OPS = (
    "start",
    "preempt",
    "resume",
    "finish",
    "alloc",
    "share",
    "read",
    "write",
    "issue",
    "complete",
    "release",
)


def _schedule():
    rows = []

    def add(op, request, block=0, generation=0, *, peer=0, ticket=0):
        rows.append(
            dict(
                seq=len(rows),
                op=op,
                request=request,
                block=block,
                generation=generation,
                peer=peer,
                ticket=ticket,
            )
        )

    add("start", 1)
    add("start", 2)
    add("start", 3)
    add("alloc", 1, 1, 1)
    add("write", 1, 1, 1)
    add("share", 1, 1, 1, peer=2)
    add("read", 2, 1, 1)
    add("preempt", 1)
    add("alloc", 2, 2, 1)
    add("issue", 2, 2, 1, ticket=1)
    add("alloc", 3, 3, 1)
    add("write", 3, 3, 1)
    add("read", 3, 3, 1)
    add("complete", 2, 2, 1, ticket=1)
    add("read", 2, 2, 1)
    add("read", 2, 1, 1)
    add("resume", 1)
    add("read", 1, 1, 1)
    add("release", 2, 1, 1)
    add("release", 1, 1, 1)
    add("release", 3, 3, 1)
    add("finish", 3)
    add("preempt", 2)
    add("alloc", 1, 3, 2)
    add("resume", 2)
    add("issue", 1, 3, 2, ticket=2)
    add("read", 2, 2, 1)
    add("complete", 1, 3, 2, ticket=2)
    add("read", 1, 3, 2)
    add("release", 1, 3, 2)
    add("release", 2, 2, 1)
    add("finish", 1)
    add("finish", 2)
    return rows


def _line(record):
    return (json.dumps(record, separators=(",", ":")) + "\n").encode("ascii")


class _Worker:
    """Dispatch to real page storage. The observer reads the device ledger."""

    def __init__(self, torch, device, executor):
        self.torch = torch
        self.device = device
        self.executor = executor
        self.stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        # Index zero is a sentinel for non-applicable fields.
        self.phase = torch.zeros(4, device=device, dtype=torch.int64)
        self.generation = torch.zeros_like(self.phase)
        self.pending = torch.zeros_like(self.phase)
        self.holders = torch.zeros((4, 4), device=device, dtype=torch.int64)
        self.cache = torch.zeros((4, 64), device=device, dtype=torch.int32)
        self.counts = torch.zeros(2, device=device, dtype=torch.int64)
        self.expected = {}
        self.jobs = {}
        self.epochs = [0] * 4
        self.ticket = 0
        self.seq = 0

    def _write(self, block, base):
        self.cache[block].copy_(
            self.torch.arange(64, device=self.device, dtype=self.torch.int32) + base
        )

    def _launch(self, block, base):
        if self.stream is None:
            return self.executor.submit(self._write, block, base).result
        self.stream.wait_stream(self.torch.cuda.current_stream(self.device))
        with self.torch.cuda.stream(self.stream):
            self._write(block, base)
            done = self.stream.record_event()
        return done.synchronize

    def _read(self, block):
        base = self.expected[block]
        if self.cache[block].cpu().tolist() != list(range(base, base + 64)):
            raise RuntimeError(f"page {block} readback disagrees with the last write")

    def execute(self, op, request, block, peer):
        # The scheduler supplies the operation and resource choices only.
        # Generations, callback identities and sequence come from execution.
        code = _OPS.index(op)
        if op == "alloc":
            self.epochs[block] += 1
        generation = self.epochs[block]
        ticket = 0
        observed_ticket = self.pending[0]
        if op in ("start", "resume"):
            self.phase[request] = 1
        elif op == "preempt":
            self.phase[request] = 2
        elif op == "finish":
            self.phase[request] = 3
        elif op == "alloc":
            self.generation[block] += 1
            self.holders[block, request] = self.generation[block]
            self.cache[block].zero_()
        elif op == "share":
            self.holders[block, peer] = self.holders[block, request]
        elif op in ("write", "issue"):
            base = 10000 * generation + 1000 * block + 100 * request + self.seq
            self.expected[block] = base
            if op == "write":
                self._write(block, base)
            else:
                self.ticket += 1
                ticket = self.ticket
                self.counts[1] += 1
                self.pending[block] = self.counts[1]
                observed_ticket = self.pending[block]
                self.jobs[block] = (
                    request,
                    generation,
                    ticket,
                    self._launch(block, base),
                )
        elif op == "complete":
            owner, stamp, ticket, wait = self.jobs.pop(block)
            if (owner, stamp) != (request, generation):
                raise RuntimeError(
                    "callback no longer belongs to the issuing generation"
                )
            wait()
            self._read(block)
            observed_ticket = self.pending[block].clone()
            self.pending[block] = 0
        elif op == "read":
            self._read(block)
        elif op == "release":
            self.holders[block, request] = 0

        record = dict(
            seq=self.seq,
            op=op,
            request=request,
            block=block,
            generation=generation,
            peer=peer,
            ticket=ticket,
        )
        self.seq += 1
        # Read back the ledger after this dispatch. The write stream can
        # still be in flight. Its payload is only inspected after the fence.
        row = self.torch.tensor(
            [0, code, request, block, 0, peer, 0, 0, 0, 0],
            device=self.device,
            dtype=self.torch.int64,
        )
        row[0] = self.counts[0]
        self.counts[0] += 1
        row[4] = self.generation[block]
        row[6] = observed_ticket
        row[7] = self.phase[request]
        row[8] = self.holders[block].count_nonzero()
        row[9] = self.pending[block].ne(0)
        return record, row.cpu().tolist()


def capture(out, device):
    if device == "cuda" and not re.fullmatch(
        r"[0-9]+|(?:GPU|MIG)-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*",
        os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    ):
        raise ValueError("select one idle GPU with CUDA_VISIBLE_DEVICES")
    out.mkdir(mode=0o700, parents=True)
    plan = _schedule()
    data = b"".join(map(_line, plan))
    with (out / "plan.jsonl").open("xb") as stream:
        stream.write(data)
    print(json.dumps({"plan_sha256": hashlib.sha256(data).hexdigest()}), flush=True)

    import torch

    if device == "cuda" and (
        torch.version.cuda is None
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("PyTorch must see exactly one CUDA device")
    selected = torch.device("cuda:0" if device == "cuda" else "cpu")
    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        (out / "worker.jsonl").open("xb") as worker,
        (out / "observer.jsonl").open("xb") as observer,
    ):
        runtime = _Worker(torch, selected, executor)
        for task in plan:
            actual, post = runtime.execute(
                task["op"], task["request"], task["block"], task["peer"]
            )
            worker.write(_line(actual))
            observer.write(_line(post))
            if actual != task:
                raise RuntimeError(
                    f"dispatch diverged from plan at sequence {task['seq']}"
                )
        if runtime.jobs or runtime.holders.any().item() or runtime.pending.any().item():
            raise RuntimeError("unfinished writes or unreleased pages")
    print(
        json.dumps(
            dict(device=str(selected), torch=torch.__version__, events=len(plan))
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    try:
        capture(**vars(parser.parse_args()))
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
