"""Exact error propagation for bounded E4M3FN and signed INT4 dot products."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

from .numerics import _formal
from .proof_suite import _Call, _decision
from .trace import unique_fields

_ROW = dict[str, Any]
GRID = 4096
DEN = GRID * GRID
SCHEMA = "quantized_dot/v1"
FORMATS = ("fp8_e4m3fn", "int4")


def samples() -> dict[str, tuple[list[float], list[float]]]:
    """Representable inputs with ties, subnormals, cancellation and saturation."""
    return {
        "fp8_e4m3fn": (
            [
                0.0,
                -0.0,
                1 / 1024,
                -3 / 1024,
                1 / 512,
                7 / 512,
                1 / 64,
                1.0625,
                1.1875,
                -1.3125,
                -1.4375,
                447.0,
                -449.0,
                1024.0,
                -1024.0,
                1 / 4096,
            ],
            [
                1.0,
                -7.0,
                2.0,
                -0.0,
                -1 / 1024,
                1 / 64,
                1.125,
                -1.0625,
                1.1875,
                3.0,
                -0.75,
                1.25,
                -0.5,
                449.0,
                448.0,
                -1.0,
            ],
        ),
        "int4": (
            [
                -9.0,
                -2.125,
                -2.0,
                -1.875,
                -1.625,
                -1.0,
                -0.375,
                -0.125,
                -0.0,
                0.125,
                0.375,
                0.625,
                1.625,
                1.75,
                1.875,
                3.0,
            ],
            [
                0.25,
                0.375,
                -0.875,
                -2.5,
                -1.125,
                1.0,
                1.75,
                -0.125,
                0.0,
                0.625,
                -0.875,
                1.125,
                1.75,
                2.0,
                -2.0,
                -3.0,
            ],
        ),
    }


def _example() -> _ROW:
    # Frozen PyTorch 2.9.1 CPU bytes and observed prefix sums in units of 2^-24.
    records = [
        (
            "00800082010708383ababc7efe7efe00",
            "38ce4080800839b83a44b43ab07e7eb8",
            [
                0,
                0,
                0,
                0,
                0,
                3584,
                298496,
                -16478720,
                9735680,
                -53178880,
                -34304512,
                9360936448,
                13119032832,
                3380373392896,
                13119032832,
                13119032832,
            ],
        ),
        (
            "8888ca0e00227677",
            "218c4c07204c7788",
            [
                -8388608,
                -25165824,
                8388608,
                75497472,
                100663296,
                83886080,
                69206016,
                69206016,
                69206016,
                69206016,
                60817408,
                69206016,
                113246208,
                164626432,
                105906176,
                47185920,
            ],
        ),
    ]
    cases = []
    for (fmt, (a, b)), (left, right, prefix) in zip(
        samples().items(), records, strict=True
    ):
        cases.append(
            dict(
                format=fmt,
                left=a,
                right=b,
                left_bytes=list(bytes.fromhex(left)),
                right_bytes=list(bytes.fromhex(right)),
                prefix=[n / DEN for n in prefix],
            )
        )
    return dict(schema=SCHEMA, backend="cpu", torch="2.9.1+cpu", cases=cases)


def _read_number(text: str) -> float:
    # Accept shortest round-tripping binary64 measurements and equivalent
    # decimal spellings. A near-grid value must not silently collapse to zero
    # or a valid lattice point because the JSON parser rounded it.
    value = float(text)
    try:
        if math.isfinite(value) and Decimal(text) == Decimal(str(value)):
            return value
    except InvalidOperation:
        pass
    raise ValueError("expected a finite round-tripping binary64 measurement")


def _scaled(value: Any, unit: int, limit: int, where: str) -> int:
    if type(value) not in (int, float) or not -limit <= value <= limit:
        raise ValueError(f"{where}: expected a finite number in [-{limit}, {limit}]")
    num, den = value.as_integer_ratio()
    if (num * unit) % den:
        raise ValueError(f"{where}: value is off the 1/{unit} grid")
    return int(num * unit // den)


def _fp8_magnitude(code: int) -> int:
    # exp=0 is subnormal. The finite-only variant also uses exp=15.
    exponent, fraction = divmod(code, 8)
    return fraction * 8 if not exponent else (8 + fraction) << (exponent + 2)


_FP8 = tuple(_fp8_magnitude(i) for i in range(127))
_INT4 = tuple(i * (GRID // 4) for i in range(-8, 8))


def _le(left: int, right: int, calls: list[_Call], goals: list[str]) -> bool:
    ok = left <= right
    calls.append(_decision("ordered", [left, right + 1], ok))
    goals.append(f"{left} < ({right} + 1)" if ok else f"{right} < {left}")
    return ok


def _distance(a: int, b: int, goals: list[str]) -> int:
    # Natural encoding of a-b even when the two terms have opposite signs.
    lo, hi = sorted((max(a, 0) + max(-b, 0), max(-a, 0) + max(b, 0)))
    goals.append(f"Equal ({lo} + {hi - lo}) {hi}")
    return hi - lo


def _operand(
    fmt: str, value: float, code: int, where: str, calls: list[_Call], goals: list[str]
) -> tuple[int, int]:
    raw = _scaled(value, GRID, 1024, where)
    if fmt == "fp8_e4m3fn":
        idx = code & 127
        if idx == 127:
            raise ValueError(f"{where}: E4M3FN NaN encoding")
        if bool(code & 128) != (math.copysign(1, value) < 0):
            raise ValueError(f"{where}: FP8 sign mismatch, including signed zero")
        values = _FP8
        operand = abs(raw)
        result = -values[idx] if code & 128 else values[idx]
    else:
        idx = code ^ 8
        values = _INT4
        operand = raw
        result = values[idx]
    # The decoded lattice is strictly increasing. Only the two neighbors
    # can defeat a candidate, with even codes winning equal-distance ties.
    distance = _distance(operand, values[idx], goals)
    for adjacent in (idx - 1, idx + 1):
        if 0 <= adjacent < len(values):
            other = _distance(operand, values[adjacent], goals)
            if not _le(distance + (idx & 1), other, calls, goals):
                raise ValueError(
                    f"{where}: incorrect round-to-nearest-even or saturation"
                )
    if raw * result < 0:
        raise ValueError(f"{where}: quantization reversed the sign")
    return raw, result


def _codes(fmt: str, data: Any, n: int, where: str) -> list[int]:
    expected = n if fmt == "fp8_e4m3fn" else (n + 1) // 2
    if (
        not isinstance(data, list)
        or len(data) != expected
        or any(type(b) is not int or not 0 <= b < 256 for b in data)
    ):
        raise ValueError(f"{where}: expected {expected} bytes")
    if fmt == "fp8_e4m3fn":
        return list(data)
    if n % 2 and data[-1] >= 16:
        raise ValueError(f"{where}: nonzero INT4 padding nibble")
    return [part for b in data for part in (b & 15, b >> 4)][:n]


def _case(row: _ROW, limit: int | None, calls: list[_Call], goals: list[str]) -> _ROW:
    fields = {"format", "left", "right", "left_bytes", "right_bytes", "prefix"}
    if not isinstance(row, dict) or set(row) != fields or row["format"] not in FORMATS:
        raise ValueError("expected a complete fp8_e4m3fn or int4 dot")
    fmt = row["format"]
    if any(not isinstance(row[k], list) for k in ("left", "right", "prefix")):
        raise ValueError(f"{fmt}: expected vectors")
    n = len(row["left"])
    if not 1 <= n <= 64 or n != len(row["right"]) or n != len(row["prefix"]):
        raise ValueError(
            f"{fmt}: expected 1 to 64 terms with one measured prefix per term"
        )
    ca = _codes(fmt, row["left_bytes"], n, "left_bytes")
    cb = _codes(fmt, row["right_bytes"], n, "right_bytes")
    bound = left = right = ref = quant = 0
    steps = []
    first = None
    for i in range(n):
        pos = f"{fmt} term {i}"
        a, x = _operand(fmt, row["left"][i], ca[i], pos + " left", calls, goals)
        b, y = _operand(fmt, row["right"][i], cb[i], pos + " right", calls, goals)
        measured = _scaled(row["prefix"][i], DEN, 64 * 1024**2, pos + " prefix")
        u, v = abs(a), abs(b)
        da, db = abs(a - x), abs(b - y)
        inc = u * db + v * da + da * db
        calls.append(_decision("quant_bound", [u, v, da, db], inc))
        goals.append(f"Equal ({u} * {db} + {v} * {da} + {da} * {db}) {inc}")
        raw, converted = a * b, x * y
        goals.extend(
            [
                f"Equal ({u} * {v}) {abs(raw)}",
                f"Equal ({abs(x)} * {abs(y)}) {abs(converted)}",
            ]
        )
        p, q = (abs(raw), abs(converted)) if raw >= 0 else (abs(converted), abs(raw))
        goals.extend(
            [
                f"Equal ({left} + {p}) {left + p}",
                f"Equal ({right} + {q}) {right + q}",
                f"Equal ({bound} + {inc}) {bound + inc}",
            ]
        )
        left += p
        right += q
        bound += inc
        ref += raw
        quant += converted
        if left - right != ref - quant or not _le(
            _distance(left, right, goals), bound, calls, goals
        ):
            raise ValueError(f"{pos}: theoretical propagation inconsistent")
        error = _distance(ref, measured, goals)
        within = _le(error, bound, calls, goals)
        agrees = _le(_distance(quant, measured, goals), 0, calls, goals)
        allowed = limit is None or _le(error, limit, calls, goals)
        kind = (
            "bound_exceeded"
            if not within
            else "prefix_mismatch"
            if not agrees
            else "limit_exceeded"
            if not allowed
            else "ok"
        )
        step = dict(
            index=i,
            reference=ref,
            expected=quant,
            measured=measured,
            error=error,
            increment=inc,
            bound=bound,
            kind=kind,
        )
        if kind != "ok" and first is None:
            first = step
        steps.append(step)
    return dict(format=fmt, terms=n, steps=steps, first_error=first, ok=first is None)


def check_quantization(
    path: str | Path | None = None,
    *,
    expected_sha256: str | None = None,
    max_error: str | None = None,
    require_formal: bool = False,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
) -> _ROW:
    """Check every measured prefix. With no path use the frozen CPU recording."""
    limit = None
    if max_error is not None:
        if not re.fullmatch(r"[0-9]{1,9}(?:\.[0-9]{1,24})?", max_error):
            raise ValueError(
                "--max-error needs a nonnegative decimal with up to 24 places"
            )
        limit = int(Fraction(max_error) * DEN)
    if path is None:
        raw = (
            json.dumps(_example(), sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
    else:
        file = Path(path)
        if file.is_symlink() or not file.is_file():
            raise ValueError("expected a regular quantization capture")
        with file.open("rb") as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError("capture exceeds 64 KiB")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("quantization capture digest mismatch")
    try:
        doc = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_fields,
            parse_float=_read_number,
            parse_constant=_read_number,
            parse_int=lambda token: -0.0 if token == "-0" else int(token),
        )
    except RecursionError as exc:
        raise ValueError("nested quantization recording") from exc
    if (
        not isinstance(doc, dict)
        or set(doc) != {"schema", "backend", "torch", "cases"}
        or doc["schema"] != SCHEMA
        or doc["backend"] not in ("cpu", "cuda")
        or not isinstance(doc["torch"], str)
        or not re.fullmatch(r"[A-Za-z0-9.+_-]{1,96}", doc["torch"])
        or not isinstance(doc["cases"], list)
        or len(doc["cases"]) != 2
    ):
        raise ValueError("expected a complete quantized_dot/v1 recording")
    goals: list[str] = []
    calls: list[_Call] = []
    results = [_case(row, limit, calls, goals) for row in doc["cases"]]
    if tuple(r["format"] for r in results) != FORMATS:
        raise ValueError("expected FP8 and INT4 runs in order")
    strict = require_formal or antt is not None or rattle is not None
    if strict:
        _formal(
            calls, goals, Path(antt) if antt else None, Path(rattle) if rattle else None
        )
    return dict(
        ok=all(r["ok"] for r in results),
        full_check=strict,
        backend=doc["backend"],
        torch=doc["torch"],
        sha256=digest,
        denominator=DEN,
        max_error=max_error,
        cases=results,
        antt_claims=len(goals) if strict else 0,
        rattle_decisions=len(calls) if strict else 0,
    )


def register_quantization(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p = commands.add_parser(
        "quantization", help="Check FP8 and INT4 dot-product error at every prefix"
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--example", action="store_true", help="Replay the included CPU recording"
    )
    source.add_argument("path", nargs="?", type=Path)
    p.add_argument("--expected-sha256")
    p.add_argument("--max-error", help="Optional absolute limit on every prefix")
    p.add_argument("--require-formal", action="store_true")
    p.add_argument("--antt", type=Path)
    p.add_argument("--rattle", type=Path)
    p.add_argument("--json", action="store_true")


def run_quantization(args: argparse.Namespace) -> int:
    report = check_quantization(
        args.path,
        expected_sha256=args.expected_sha256,
        max_error=args.max_error,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        mode = "AnTT + Rattle" if report["full_check"] else "Python only"
        print(f"{mode}  {report['backend']}  {report['sha256']}")
        for case in report["cases"]:
            first = case["first_error"]
            item = first or case["steps"][-1]
            print(
                f"{case['format']}  {item['kind']} at term {item['index']}  "
                f"error {item['error'] / DEN:.10g}  propagated bound {item['bound'] / DEN:.10g}"
            )
    return int(not report["ok"])
