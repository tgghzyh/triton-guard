"""Capture two CUDA streams transferring an eight-word synthetic buffer.

Set CUDA_VISIBLE_DEVICES to one idle GPU allocated to this process. The
only concurrent writes are disjoint. Fault injection belongs in offline
copies of the trace. All device storage is private to this experiment.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path


def capture(out):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"[0-9]+|(?:GPU|MIG)-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*", visible):
        raise ValueError("select one allocated device using CUDA_VISIBLE_DEVICES")
    if out.exists() or out.is_symlink():
        raise ValueError("choose a new --out directory")
    import torch

    if (
        torch.version.cuda is None
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("PyTorch must see exactly one CUDA GPU")
    out.mkdir(mode=0o700, parents=True)
    device = torch.device("cuda:0")
    streams = {i: torch.cuda.Stream(device=device) for i in (1, 2)}
    # Each row holds a producer sequence number and a logical u32 payload.
    cache = torch.empty((8, 2), dtype=torch.int64, device=device)
    uploads = {
        seq: torch.tensor(
            [[seq, n] for n in range(base, base + 4)], device=device, dtype=torch.int64
        )
        for seq, base in ((0, 10), (1, 20), (5, 30))
    }
    # Publish the allocations and input tensors before either stream uses them.
    ready = torch.cuda.current_stream(device).record_event()
    for stream in streams.values():
        stream.wait_event(ready)
    log = []
    snapshots = {}

    def write(stream, start):
        seq = len(log)
        data = uploads[seq]
        with torch.cuda.stream(streams[stream]):
            cache[start : start + 4].copy_(data)
        log.append(
            dict(
                seq=seq, stream=stream, op="write", space=7, start=start, end=start + 4
            )
        )

    def transfer(sender, receiver, event):
        fence = streams[sender].record_event()
        log.append(dict(seq=len(log), stream=sender, op="record", event=event))
        streams[receiver].wait_event(fence)
        log.append(dict(seq=len(log), stream=receiver, op="wait", event=event))

    def read(stream):
        with torch.cuda.stream(streams[stream]):
            snapshots[len(log)] = cache.clone()
        log.append(
            dict(seq=len(log), stream=stream, op="read", space=7, start=0, end=8)
        )

    write(1, 0)
    write(2, 4)
    transfer(1, 2, 1)
    read(2)
    write(2, 2)
    transfer(2, 1, 2)
    read(1)
    for stream in streams.values():
        stream.synchronize()
    for seq, payload in uploads.items():
        log[seq]["values"] = payload[:, 1].cpu().tolist()
    for seq, snapshot in snapshots.items():
        log[seq]["sources"], log[seq]["values"] = snapshot.cpu().T.tolist()

    data = b"".join(
        (json.dumps(row, separators=(",", ":")) + "\n").encode("ascii") for row in log
    )
    metadata = dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        streams=2,
        events=len(log),
        layout="producer sequence and u32 payload in two int64 columns",
        sha256=hashlib.sha256(data).hexdigest(),
    )
    with (out / "trace.jsonl").open("xb") as stream_file:
        stream_file.write(data)
    with (out / "capture.json").open(
        "x", encoding="utf-8", newline="\n"
    ) as stream_file:
        print(json.dumps(metadata), file=stream_file)
    print(json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    try:
        capture(parser.parse_args().out)
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
