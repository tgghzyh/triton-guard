"""Compare Triton row products with PyTorch and the guard on the packaged cases."""

import json
from importlib.resources import files

from _runtime import load_backend, metadata, parse_args

from triton_guard import check_layout

options = parse_args(__doc__) if __name__ == "__main__" else None
torch, triton, tl = load_backend(options.device if options else None)


@triton.jit
def _row_products(out, rows, pitch):
    row = tl.program_id(0) * 256 + tl.arange(0, 256)
    slot = tl.where(row < rows, row, 0)
    # Only the dense slot indexes memory. The wide product is data.
    product = slot.to(tl.int64) * pitch
    tl.store(out + slot, product, mask=row < rows)


def replay(spec, expected_kind, device):
    guard = check_layout(**spec)
    rows, pitch = spec["rows"], spec["kernel_stride"]
    if rows > 8192 or max(pitch, spec["stride"]) > 2**31 - 1:
        raise ValueError("Fixture exceeds the small, exact replay domain")

    out = torch.full((rows,), -1, device=device, dtype=torch.int64)
    _row_products[(triton.cdiv(rows, 256),)](out, rows, pitch)
    indices = torch.arange(rows, device=device, dtype=torch.int64)
    physical = indices * spec["stride"]
    exact = torch.equal(out, indices * pitch)
    overflow = out > (1 << (spec["bits"] - 1)) - 1
    bad = torch.nonzero((out != physical) | overflow).flatten()

    kind, row, actual, expected = "ok", None, None, None
    if bad.numel():
        row = bad[0].item()
        kind = "overflow" if overflow[row].item() else "layout"
        actual, expected = out[row].item(), physical[row].item()
    passed = (
        exact
        and kind == expected_kind
        and (kind, row, actual, expected)
        == (guard.kind, guard.row, guard.actual, guard.expected)
        and guard.product_fits == (not overflow.any().item())
    )
    return {
        "passed": passed,
        "rows": rows,
        "kind": kind,
        "first_row": row,
        "exact_products": exact,
    }


def main(args):
    cases = json.loads(files("triton_guard").joinpath("cases.json").read_text("utf-8"))
    results = [
        {
            "id": case["id"],
            "before": replay(case["before"], case["expected"], args.device),
            "after": replay(case["after"], "ok", args.device),
        }
        for case in cases
    ]
    runs = [pair[key] for pair in results for key in ("before", "after")]
    passed = bool(runs) and all(run["passed"] for run in runs)
    bases = sum(run["rows"] for run in runs)
    if args.json:
        print(
            json.dumps(
                {
                    "passed": passed,
                    **metadata(args.device),
                    "bases": bases,
                    "cases": results,
                }
            )
        )
    else:
        for pair in results:
            before, after = pair["before"], pair["after"]
            status = "PASS" if before["passed"] and after["passed"] else "FAIL"
            print(
                f"{status}  {pair['id']}  {before['kind']} at row {before['first_row']} -> {after['kind']}"
            )
        print(f"{args.device}  {bases} row bases across {len(results)} pairs")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(options))
