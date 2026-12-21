"""Inject a stale candidate copy after two real SGLang Mamba verify calls.

Use --out NEWDIR to export both recordings and check their certificates.
Add --antt PATH --rattle PATH to require formal checks for each recording.
"""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from _runtime import load_backend, metadata
from sglang_mamba import SOURCES, load_update

from triton_guard import check_proof, prove_trace
from triton_guard.rollback import check_rollback, sglang_verify_events

PLAN = Path(__file__).with_name("plans") / "sglang.jsonl"


def export(trace, out, *, expected, antt=None, rattle=None):
    name = f"source-{trace[-1]['source_generation']}"
    recording = out / f"{name}.jsonl"
    with recording.open("x", encoding="utf-8", newline="\n") as stream:
        for event in trace:
            print(json.dumps(event), file=stream)
    proof = out / name
    report = prove_trace(recording, proof, model="speculation", coverage=PLAN)
    checked = check_proof(
        proof,
        against=recording,
        model="speculation",
        expect=expected,
        antt=antt,
        rattle=rattle,
        require_formal=antt is not None,
        coverage=PLAN,
        require_coverage=True,
    )
    if report != checked.report or not checked.ok:
        raise RuntimeError(str(checked))
    return checked.as_dict()


def make_run(torch, update, state, state_ids):
    """Build one Mamba fixture shared by manual and automated recording."""
    bias = state.new_zeros((1, 4))

    def run(values, **kwargs):
        x = (
            state.new_tensor(values)
            .reshape(1, -1, 1, 1)
            .expand(-1, -1, 1, 4)
            .contiguous()
        )
        out = torch.full_like(x, float("nan"))
        projection = torch.ones_like(x)
        update(
            state,
            x,
            torch.ones_like(x),
            torch.zeros_like(state[0]),
            projection,
            projection,
            D=bias,
            dt_bias=bias,
            out=out,
            state_batch_indices=state_ids,
            **kwargs,
        )
        return out

    return run


def replay(torch, update, *, device="cpu", out=None, antt=None, rattle=None):
    state = torch.zeros((1, 1, 4, 4), device=device)
    cache = state.new_full((2, 8, 1, 4, 4), -1)
    state_ids = torch.tensor([0], dtype=torch.int32, device=device)
    cache_ids = torch.tensor([1], dtype=torch.int32, device=device)
    parents = torch.tensor([[-1, 0, 0, 2]], device=device)
    run = make_run(torch, update, state, state_ids)

    events = []
    saved = []
    slot = cache_ids[0].item() * cache.shape[1] + 2
    for step, generation, values, accepted in [
        (4, 7, [1, 2, 3, 4], []),
        (5, 8, [5, 6, 7, 8], [0, 2]),
    ]:
        args = dict(
            intermediate_states_buffer=cache,
            intermediate_state_indices=cache_ids,
            retrieve_parent_token=parents,
            cache_steps=len(values),
            disable_state_update=True,
        )
        verified = run(values, **args)
        expected = state.new_tensor([1, 3, 4, 8] if step == 4 else [5, 11, 12, 20])
        torch.testing.assert_close(
            verified,
            (4 * expected).reshape(1, 4, 1, 1).expand_as(verified),
            rtol=0,
            atol=0,
        )
        predicted = torch.full_like(cache, -1)
        predicted[1, :4] = expected.reshape(4, 1, 1, 1)
        torch.testing.assert_close(cache, predicted, rtol=0, atol=0)
        torch.testing.assert_close(state, torch.zeros_like(state), rtol=0, atol=0)
        # Tag a snapshot when produced. Later the copy may select the
        # wrong snapshot even though its physical source slot is correct.
        saved.append((generation, cache.flatten(0, 1)[slot].clone()))
        events.extend(
            sglang_verify_events(
                step=step,
                requests=["r0"],
                generations=[generation],
                state_batch_indices=state_ids.tolist(),
                intermediate_state_indices=cache_ids.tolist(),
                retrieve_parent_token=parents.tolist(),
                steps=len(values),
                capacity=cache.shape[1],
            )
        )
        events.append(
            dict(
                step=step,
                op="resolve",
                request="r0",
                row=1,
                generation=generation,
                accepted=accepted,
            )
        )
    results = []
    for source, snapshot in saved:
        trace = [
            *events,
            dict(
                step=5,
                op="copy",
                request="r0",
                row=1,
                generation=8,
                slot=slot,
                source_generation=source,
            ),
        ]
        verdict = check_rollback(trace)
        state[0].copy_(snapshot)
        decoded = run([1])
        target = 20 if source == 7 else 52
        torch.testing.assert_close(
            decoded, torch.full_like(decoded, target), rtol=0, atol=0
        )
        finding = "stale_source" if source == 7 else "ok"
        result = dict(
            source_generation=source,
            slot=slot,
            verdict=verdict.kind,
            next_output=decoded.flatten()[0].item(),
            passed=verdict.kind == finding,
        )
        if out is not None:
            result["proof"] = export(
                trace, out, expected=finding, antt=antt, rattle=rattle
            )
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="Directory with the pinned after.py")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, help="New directory for both recordings")
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    args = parser.parse_args()
    if (args.antt is None) != (args.rattle is None):
        parser.error("supply both --antt and --rattle for formal checks")
    if args.antt is not None and args.out is None:
        parser.error("--antt and --rattle require --out")
    if args.device == "cpu":
        os.environ["TRITON_INTERPRET"] = "1"
    elif os.environ.get("TRITON_INTERPRET", "0") != "0":
        parser.error("Unset TRITON_INTERPRET for CUDA or choose --device cpu.")
    torch, _, _ = load_backend(args.device)
    update = load_update(args.sources, "after")
    if args.out is not None:
        args.out.mkdir(mode=0o700)
    context = (
        patch.object(torch.cpu, "device", nullcontext, create=True)
        if args.device == "cpu"
        else nullcontext()
    )
    with context:
        results = replay(
            torch,
            update,
            device=args.device,
            out=args.out,
            antt=args.antt,
            rattle=args.rattle,
        )
    passed = all(r["passed"] for r in results)
    print(
        json.dumps(
            dict(
                **metadata(args.device),
                revision=SOURCES["after"][0],
                injected_stale_copy=True,
                results=results,
                passed=passed,
            ),
            indent=2,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
