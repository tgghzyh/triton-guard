"""Small causal attention recordings and independent mathematical replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

from .numerics import _formal, _ordered, _token
from .proof_suite import _Call, _decision
from .sglang_service import _encode
from .trace import unique_fields

_Record = dict[str, Any]
_Matrix = list[list[float]]
_SCALE = 65536
_FIELDS = {
    "query": (2, 4),
    "key": (5, 4),
    "scores": (2, 5),
    "probabilities": (2, 5),
    "shifted_probabilities": (2, 5),
    "weighted": (2, 4),
    "shifted_weighted": (2, 4),
    "output": (2, 4),
}
_Q = ((3, -4, 5, 2), (-7, 3, -2, 6))
_K = ((2, -3, 4, 5), (1, 6, 0, -1), (4, 5, -1, 7), (6, -2, -5, 3), (-8, 1, 2, -6))
_V = ((1, -2, 3, 4), (5, -6, -4, 3), (-3, 2, -4, 7), (2, 7, 1, -1), (-5, 4, -8, 2))
_SCENARIOS = (
    ("causal", 2, 0, 0, [1, 0, 1, 1, 1]),
    ("rebased", 19, 17, 0, [1, 0, 1, 1, 1]),
    ("window", 35, 32, 3, [1, 1, 0, 1, 1]),
    ("padded", 7, 6, 1, [1, 1, 0, 1, 1]),
)


def attention_plans() -> list[_Record]:
    """Generate the fixed inputs shared by recorder and replay. Never trust file inputs."""
    plans = []
    for name, q0, k0, window, valid in _SCENARIOS:
        for layout in ("interleaved", "split"):
            order = (0, 1, 2, 3) if layout == "interleaved" else (0, 2, 1, 3)
            plans.append(
                {
                    "name": name,
                    "layout": layout,
                    "q0": q0,
                    "k0": k0,
                    "window": window,
                    "valid": list(valid),
                    "q": [[row[i] / 8 for i in order] for row in _Q],
                    "k": [[row[i] / 8 for i in order] for row in _K],
                    "v": [[v / 8 for v in row] for row in _V],
                }
            )
    return plans


def _rotated(rows: _Matrix, start: int, layout: str) -> _Matrix:
    result = []
    for pos, row in enumerate(rows, start):
        out = [0.0] * 4
        for i, freq in enumerate((1.0, 0.01)):
            a, b = (i, i + 2) if layout == "split" else (2 * i, 2 * i + 1)
            c, s = math.cos(pos * freq), math.sin(pos * freq)
            out[a] = row[a] * c - row[b] * s
            out[b] = row[a] * s + row[b] * c
        result.append(out)
    return result


def _relative(i: int, j: int, delta: int) -> float:
    # Independent of the layout, the absolute rotations, and the captured vectors.
    terms: list[float] = []
    for pair, freq in enumerate((1.0, 0.01)):
        x, y = _Q[i][2 * pair : 2 * pair + 2]
        u, v = _K[j][2 * pair : 2 * pair + 2]
        terms.extend(
            (
                (x * u + y * v) * math.cos(delta * freq),
                (x * v - y * u) * math.sin(delta * freq),
            )
        )
    return math.fsum(terms) / (8 * 8 * 2)


def _softmax(scores: list[float], mask: list[bool]) -> list[float]:
    if not any(mask):
        return [0.0] * len(mask)
    top = max(s for s, allowed in zip(scores, mask, strict=True) if allowed)
    mass = [
        math.exp(s - top) if allowed else 0.0
        for s, allowed in zip(scores, mask, strict=True)
    ]
    total = math.fsum(mass)
    return [w / total for w in mass]


def _reference(plan: _Record, *, direct: bool) -> _Record:
    q = _rotated(plan["q"], plan["q0"], plan["layout"])
    k = _rotated(plan["k"], plan["k0"], plan["layout"])
    mask, scores = [], []
    for i, query in enumerate(q):
        deltas = [plan["q0"] + i - plan["k0"] - j for j in range(len(k))]
        mask.append(
            [
                bool(valid and d >= 0 and (plan["window"] == 0 or d < plan["window"]))
                for valid, d in zip(plan["valid"], deltas, strict=True)
            ]
        )
        if direct:
            scores.append(
                [
                    math.fsum(a * b for a, b in zip(query, key, strict=True)) / 2
                    for key in k
                ]
            )
        else:
            scores.append([_relative(i, j, d) for j, d in enumerate(deltas)])
    case = dict(plan=plan, mask=mask, query=q, key=k, scores=scores)
    for prefix, shift in (("", 0.0), ("shifted_", 8.0)):
        p = [
            _softmax([x + shift for x in row], m)
            for row, m in zip(scores, mask, strict=True)
        ]
        case[prefix + "probabilities"] = p
        case[prefix + "weighted"] = [
            [
                math.fsum(w * v[c] for w, v in zip(row, plan["v"], strict=True))
                for c in range(4)
            ]
            for row in p
        ]
    case["output"] = case["weighted"]
    return case


def _example() -> _Record:
    return dict(
        schema=1,
        source="python",
        version="example",
        device="cpu",
        cuda="none",
        dtype="float64",
        cases=[_reference(p, direct=True) for p in attention_plans()],
    )


def _validate(data: Any) -> None:
    if (
        not isinstance(data, dict)
        or set(data)
        != {"schema", "source", "device", "cuda", "version", "dtype", "cases"}
        or type(data["schema"]) is not int
        or data["schema"] != 1
        or data["source"] != "torch"
        or data["dtype"] != "float32"
        or (data["device"] == "cpu") != (data["cuda"] == "none")
    ):
        raise ValueError("expected a PyTorch float32 attention recording")
    for name in ("version", "device", "cuda"):
        text = data[name]
        if (
            not isinstance(text, str)
            or not text.strip()
            or len(text) > 256
            or not text.isprintable()
        ):
            raise ValueError(f"invalid attention {name}")
    plans = attention_plans()
    if not isinstance(data["cases"], list) or len(data["cases"]) != len(plans):
        raise ValueError("incomplete attention plan")
    for index, (case, plan) in enumerate(zip(data["cases"], plans, strict=True)):
        if (
            not isinstance(case, dict)
            or set(case) != set(_FIELDS) | {"mask", "plan"}
            or _encode(case["plan"]) != _encode(plan)
        ):
            raise ValueError(f"invalid attention case or plan at {index}")
        for field, (rows, cols) in {**_FIELDS, "mask": (2, 5)}.items():
            matrix = case[field]
            if not isinstance(matrix, list) or len(matrix) != rows:
                raise ValueError(f"invalid {field} matrix in case {index}")
            for row in matrix:
                if not isinstance(row, list) or len(row) != cols:
                    raise ValueError(f"invalid {field} row in case {index}")
                for value in row:
                    if field == "mask":
                        if type(value) is not bool:
                            raise ValueError(f"expected boolean mask in case {index}")
                    elif (
                        type(value) is not float
                        or not math.isfinite(value)
                        or abs(value) > 16
                        or struct.unpack("!f", struct.pack("!f", value))[0] != value
                    ):
                        raise ValueError(
                            f"invalid bounded float32 {field} in case {index}"
                        )


def _read(path: Path) -> tuple[_Record, str]:
    if not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("expected an attention recording up to 1 MiB")
    raw = path.read_bytes()
    try:
        data = json.loads(raw, object_pairs_hook=unique_fields)
        if raw != _encode(data):
            raise ValueError("expected canonical attention JSON")
    except RecursionError as exc:
        raise ValueError("attention JSON nesting exceeds limit") from exc
    _validate(data)
    return data, hashlib.sha256(raw).hexdigest()


class _Checks:
    def __init__(self) -> None:
        self.calls: list[_Call] = []
        self.goals: list[str] = []
        self.first_error: _Record | None = None
        self.max_error = 0.0
        self.scalars = self.masks = self.empty = 0
        self.case = ""

    def fail(self, label: str, expected: float, actual: float) -> None:
        if self.first_error is None:
            self.first_error = dict(
                case=self.case, field=label, expected=expected, actual=actual
            )

    def visible(
        self, q: int, k: int, window: int, valid: int, actual: bool, expected: bool
    ) -> None:
        self.masks += 1
        self.calls.append(
            _decision("attention_visible", [q, k, window, valid], expected)
        )
        if not valid:
            self.goals.append(f"Equal {valid} 0")
        elif k > q:
            self.goals.append(f"{q} < {k}")
        elif expected:
            self.goals.extend(
                [
                    f"Equal {valid} 1",
                    f"{k} < ({q} + 1)",
                    f"{q} < ({k} + {window})" if window else f"Equal {window} 0",
                ]
            )
        else:
            self.goals.extend([f"0 < {window}", f"({k} + {window}) < ({q} + 1)"])
        if not _token(int(expected), int(actual), self.calls, self.goals):
            self.fail(f"mask[q={q},k={k}]", expected, actual)

    def near(
        self, label: str, actual: float, expected: float, *, exact: bool = False
    ) -> None:
        self.sum_products(label, actual, [(expected,)], exact=exact)

    def sum_products(
        self,
        label: str,
        actual: float,
        terms: list[tuple[float, ...]],
        *,
        exact: bool = False,
        measured_sum: bool = False,
    ) -> None:
        """Prove the residual of the recorded dyadic operands after clearing denominators."""
        pieces = []
        scale = _SCALE
        for term in [*terms, (-actual,)]:
            ratios = [v.as_integer_ratio() for v in term]
            den = math.prod(d for _, d in ratios)
            factors = [n for n, _ in ratios]
            pieces.append((factors, den))
            scale = max(scale, den)
        parts: list[list[str]] = [[], []]
        totals = [0, 0]
        for factors, den in pieces:
            values = [*factors, scale // den]
            self.goals.append(f"Equal ({den} * {scale // den}) {scale}")
            n = math.prod(values)
            sign = int(n < 0)
            totals[sign] += abs(n)
            parts[sign].append("(" + " * ".join(str(abs(x)) for x in values) + ")")
        expr = [" + ".join(p) or "0" for p in parts]
        low, high = (0, 1) if totals[0] <= totals[1] else (1, 0)
        diff = totals[high] - totals[low]
        limit = 0 if exact else scale // _SCALE
        self.goals.append(f"Equal (({expr[low]}) + {diff}) ({expr[high]})")
        if not exact:
            self.goals.append(f"Equal ({limit} * {_SCALE}) {scale}")
        self.goals.append(
            f"{diff} < ({limit} + 1)" if diff <= limit else f"{limit} < {diff}"
        )
        _ordered(diff, limit + 1, self.calls)
        self.scalars += 1
        self.max_error = max(self.max_error, diff / scale)
        if diff > limit:
            total = math.fsum(math.prod(t) for t in terms)
            if measured_sum:
                self.fail(label, actual, total)
            else:
                self.fail(label, total, actual)

    def interval(self, label: str, actual: float, low: float, high: float) -> None:
        # All interval endpoints are exact binary fractions (V is in eighths).
        a, b = actual.as_integer_ratio()
        lower, d = low.as_integer_ratio()
        upper, e = high.as_integer_ratio()
        for x, y, u, v in ((lower, b, a, d), (a, e, upper, b)):
            # Move negative terms across the inequality before checking it over naturals.
            small = max(x, 0) * y + max(-u, 0) * v
            big = max(u, 0) * v + max(-x, 0) * y
            self.goals.append(f"Equal ({max(x, 0)} * {y} + {max(-u, 0)} * {v}) {small}")
            self.goals.append(f"Equal ({max(u, 0)} * {v} + {max(-x, 0)} * {y}) {big}")
            self.goals.append(
                f"{small} < ({big} + 1)" if small <= big else f"{big} < {small}"
            )
            _ordered(small, big + 1, self.calls)
        if actual < low or actual > high:
            self.fail(label, low if actual < low else high, actual)


def _check_case(checks: _Checks, case: _Record, plan: _Record) -> None:
    checks.case = f"{plan['name']}/{plan['layout']}"
    ref = _reference(plan, direct=False)
    for i, mask in enumerate(ref["mask"]):
        checks.empty += int(not any(mask))
        for j, visible in enumerate(mask):
            checks.visible(
                plan["q0"] + i,
                plan["k0"] + j,
                plan["window"],
                plan["valid"][j],
                case["mask"][i][j],
                visible,
            )
    for field in _FIELDS:
        for i, row in enumerate(case[field]):
            for j, actual in enumerate(row):
                label = f"{field}[{i},{j}]"
                if field.endswith("probabilities"):
                    checks.interval(label, actual, 0.0, 1.0)
                    exact = not ref["mask"][i][j]
                else:
                    exact = field in (
                        "weighted",
                        "shifted_weighted",
                        "output",
                    ) and not any(ref["mask"][i])
                checks.near(label, actual, ref[field][i][j], exact=exact)
    for field, raw in (("query", "q"), ("key", "k")):
        for i, row in enumerate(case[field]):
            checks.sum_products(
                f"{field}_radius[{i}]",
                math.fsum(v * v for v in plan[raw][i]),
                [(v, v) for v in row],
                measured_sum=True,
            )

    for i, mask in enumerate(ref["mask"]):
        for j, key in enumerate(case["key"]):
            checks.sum_products(
                f"rotated_dot[{i},{j}]",
                case["scores"][i][j],
                [(x, y, 0.5) for x, y in zip(case["query"][i], key, strict=True)],
            )
        for prefix in ("", "shifted_"):
            probs = case[prefix + "probabilities"][i]
            checks.sum_products(
                f"{prefix}mass[{i}]",
                float(any(mask)),
                [(p,) for p in probs],
                exact=not any(mask),
                measured_sum=True,
            )
            if prefix:
                for j, p in enumerate(probs):
                    checks.near(
                        f"shift_invariance[{i},{j}]", p, case["probabilities"][i][j]
                    )
            for j, value in enumerate(case[prefix + "weighted"][i]):
                checks.sum_products(
                    f"{prefix}aggregate[{i},{j}]",
                    value,
                    [(p, v[j]) for p, v in zip(probs, plan["v"], strict=True)],
                    exact=not any(mask),
                )
                checks.near(
                    f"{prefix}output_agreement[{i},{j}]", case["output"][i][j], value
                )
                if prefix:
                    checks.near(
                        f"shift_weighted[{i},{j}]", value, case["weighted"][i][j]
                    )
                if any(mask):
                    active = [v[j] for v, m in zip(plan["v"], mask, strict=True) if m]
                    checks.interval(
                        f"{prefix}convex_hull[{i},{j}]",
                        value,
                        min(active) - 1 / _SCALE,
                        max(active) + 1 / _SCALE,
                    )


def _compare_cases(
    checks: _Checks, case: _Record, other: _Record, *, rebase: bool
) -> None:
    relation = "rebase" if rebase else "layout"
    for field in _FIELDS:
        rotated = field in ("query", "key")
        if rebase and rotated:
            continue  # Absolute rotations change under a common position offset.
        for i, row in enumerate(case[field]):
            for j, value in enumerate(row):
                col = (0, 2, 1, 3)[j] if rotated else j
                checks.near(f"{relation}_{field}[{i},{j}]", value, other[field][i][col])


def check_attention(
    path: Path | None = None,
    *,
    example: bool = False,
    expected_sha256: str | None = None,
    require_formal: bool = False,
    antt: Path | None = None,
    rattle: Path | None = None,
) -> _Record:
    """Check an explicit PyTorch recording or the generated Python example."""
    if path is not None and not example:
        data, digest = _read(path)
    elif example and path is None:
        data = _example()
        digest = hashlib.sha256(_encode(data)).hexdigest()
    else:
        raise ValueError("choose either --example or a recording")
    if expected_sha256 is not None and expected_sha256 != digest:
        raise ValueError("attention SHA-256 mismatch")
    checks = _Checks()
    prior: dict[tuple[str, str], _Record] = {}
    for case, plan in zip(data["cases"], attention_plans(), strict=True):
        _check_case(checks, case, plan)
        name, layout = plan["name"], plan["layout"]
        if layout == "split":
            _compare_cases(checks, case, prior[name, "interleaved"], rebase=False)
        if name == "rebased":
            _compare_cases(checks, case, prior["causal", layout], rebase=True)
        prior[name, layout] = case
    goals = list(dict.fromkeys(checks.goals))
    strict = require_formal or antt is not None or rattle is not None
    if strict:
        _formal(checks.calls, goals, antt, rattle)
    if path is not None and _read(path)[1] != digest:
        raise ValueError("attention evidence changed during verification")
    return dict(
        ok=checks.first_error is None,
        first_error=checks.first_error,
        full_check=strict,
        source=data["source"],
        version=data["version"],
        device=data["device"],
        cuda=data["cuda"],
        dtype=data["dtype"],
        sha256=digest,
        cases=len(data["cases"]),
        mask_decisions=checks.masks,
        empty_rows=checks.empty,
        scalar_checks=checks.scalars,
        max_abs_error=checks.max_error,
        atol=1 / _SCALE,
        antt_claims=len(goals) if strict else 0,
        rattle_decisions=len(checks.calls) if strict else 0,
    )


def register_attention(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = commands.add_parser(
        "attention",
        help="Check masks, RoPE and softmax against scaled dot product attention",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--example", action="store_true", help="Generate a CPU example in pure Python"
    )
    source.add_argument(
        "path", nargs="?", type=Path, help="PyTorch attention recording"
    )
    parser.add_argument("--expected-sha256")
    parser.add_argument("--require-formal", action="store_true")
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--json", action="store_true")


def run_attention(args: argparse.Namespace) -> int:
    report = check_attention(
        args.path,
        example=args.example,
        expected_sha256=args.expected_sha256,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(report, sort_keys=True, allow_nan=False))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        mode = "AnTT + Rattle" if report["full_check"] else "Python only"
        print(
            f"{status}  {report['source']} {report['device']}  {report['cases']} cases, "
            f"{report['mask_decisions']} mask decisions, max error {report['max_abs_error']:.6g}  {mode}"
        )
        if report["first_error"]:
            print(json.dumps(report["first_error"], sort_keys=True))
    return int(not report["ok"])
