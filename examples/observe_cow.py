"""Observe a synthetic two-word prefix copied both completely and one word short.

Run with --out NEWDIR and optionally --device cuda. Supply both trusted
tool paths with --antt and --rattle to require formal verification.
"""

import argparse
import json
from pathlib import Path

from triton_guard import LifetimeTrace, check_proof, prove_trace


def observe(device, *, short):
    import torch

    trace = LifetimeTrace()
    pool = torch.zeros((6, 2), device=device, dtype=torch.int32)
    source, target = 5, 2
    trace.allocate(0, "owner", source)
    trace.allocate(0, "scratch", target)
    pool[source].copy_(torch.tensor([41, 42], dtype=pool.dtype, device=device))
    trace.release(1, "scratch", target)
    trace.share(1, "reader", source)

    # Snapshot the values on the host at each boundary. An alias of the
    # original tensor would hide changes made during the copy.
    if pool.is_cuda:
        torch.cuda.synchronize(pool.device)
    before = pool[source].tolist()
    words = pool.size(1)
    count = words - 1 if short else words
    pool[target, :count].copy_(pool[source, :count])
    if pool.is_cuda:
        torch.cuda.synchronize(pool.device)
    retained = pool[source].tolist()
    copied = pool[target].tolist()

    trace.detach(2, "reader", source, target)
    events = trace.events
    events[-1].update(words=words, before=before, retained=retained, copied=copied)
    return events


def run(out: Path, *, device="cpu", antt=None, rattle=None):
    if (antt is None) != (rattle is None):
        raise ValueError("supply both --antt and --rattle for formal checks")
    out.mkdir(mode=0o700)
    # The planned extent is independent of both the measured tensors and
    # the count passed to copy_. Reuse the same plan for both runs.
    plan = Path(__file__).with_name("plans") / "cow.jsonl"
    cases = {}
    for name, expected in (("clean", "ok"), ("short", "copy_mismatch")):
        events = observe(device, short=name == "short")
        trace = out / f"{name}.jsonl"
        with trace.open("x", encoding="utf-8", newline="\n") as stream:
            for event in events:
                print(json.dumps(event), file=stream)
        proof = out / name
        report = prove_trace(trace, proof, model="ownership", coverage=plan)
        checked = check_proof(
            proof,
            against=trace,
            model="ownership",
            expect=expected,
            antt=antt,
            rattle=rattle,
            require_formal=antt is not None,
            coverage=plan,
            require_coverage=True,
        )
        if report != checked.report or not checked.ok:
            raise RuntimeError(str(checked))
        cases[name] = checked.as_dict()
    return {"device": device, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))
