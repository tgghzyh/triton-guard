"""Inject a stale candidate copy after two real SGLang Mamba verify calls."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from _runtime import load_backend, metadata
from sglang_mamba import SOURCES, load_update

from triton_guard.rollback import check_rollback, sglang_verify_events


def replay(torch, update):
    state = torch.zeros((1, 1, 4, 4))
    cache = state.new_full((2, 8, 1, 4, 4), -1)
    state_ids = torch.tensor([0], dtype=torch.int32)
    cache_ids = torch.tensor([1], dtype=torch.int32)
    parents = torch.tensor([[-1, 0, 0, 2]])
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
        out = run(values, **args)
        expected = state.new_tensor([1, 3, 4, 8] if step == 4 else [5, 11, 12, 20])
        torch.testing.assert_close(
            out, (4 * expected).reshape(1, 4, 1, 1).expand_as(out), rtol=0, atol=0
        )
        torch.testing.assert_close(
            cache[1, :4],
            expected.reshape(4, 1, 1, 1).expand_as(cache[1, :4]),
            rtol=0,
            atol=0,
        )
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
        results.append(
            dict(
                source_generation=source,
                slot=slot,
                verdict=verdict.kind,
                next_output=decoded.flatten()[0].item(),
                passed=verdict.kind == ("stale_source" if source == 7 else "ok"),
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="Directory with the pinned after.py")
    args = parser.parse_args()
    os.environ["TRITON_INTERPRET"] = "1"
    torch, _, _ = load_backend("cpu")
    update = load_update(args.sources, "after")
    with patch.object(torch.cpu, "device", nullcontext, create=True):
        results = replay(torch, update)
    passed = all(r["passed"] for r in results)
    print(
        json.dumps(
            dict(
                **metadata("cpu"),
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
