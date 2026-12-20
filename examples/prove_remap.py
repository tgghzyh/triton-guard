"""Change one cached page in a copy of two observed A10 batches."""

import argparse
import json
from pathlib import Path

from triton_guard import (
    check_continuity,
    export_proof,
    minimize,
    read_events,
    replay,
    verify_proof,
)

TRACE = (
    Path(__file__).resolve().parents[1] / "docs/results/vllm-boundary/capture-0.jsonl"
)


def run(folder: Path, *, antt=None, rattle=None):
    records = list(read_events(TRACE))
    check_continuity(records).require_ok()
    example = records[:2]
    row = example[1]["requests"].index("r2")
    # Token 64 uses the new page. Redirect only the 64 earlier tokens.
    table = example[1]["block_table"][row]
    if table != [2, 5] or example[1]["prefix_lengths"][row] != 64:
        raise ValueError("unexpected reference recording")
    table[0] = 7
    replay(example).require_ok()
    change = check_continuity(example)
    if (change.kind, change.request, change.expected, change.actual) != (
        "page_changed",
        "r2",
        2,
        7,
    ):
        raise RuntimeError("expected a changed historical page")
    folder.mkdir(mode=0o700)
    injected = folder / "injected.jsonl"
    with injected.open("x", encoding="utf-8", newline="\n") as stream:
        for event in example:
            print(json.dumps(event), file=stream)
    case = folder / "case"
    proof = folder / "proof"
    minimize(injected, case, continuity=True)
    export_proof(case, proof)
    result = verify_proof(proof, against=injected, antt=antt, rattle=rattle)
    if not result.ok or verify_proof(proof, against=TRACE).ok:
        raise RuntimeError(
            f"expected evidence only for the modified recording. {result}"
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    args = parser.parse_args()
    print(run(args.out, antt=args.antt, rattle=args.rattle))
