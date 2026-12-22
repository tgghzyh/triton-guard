"""Compare greedy Qwen3 tokens and selected logprobs on matching prefixes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ._numerics_capture import BACKENDS, _step, capture
from .gpu_examples import _recordings
from .proof import _check_antt, _invoke
from .proof_suite import _batches, _Call, _decision, _write_projects
from .sglang_service import OUTPUTS, PROMPTS, _encode
from .trace import unique_fields
from .verification import formal_tools

_Record = dict[str, Any]
_META = {"device", "cuda", "version", "torch", "transformers"}
_HASHES = {"model_sha256", "implementation_sha256"}


def _validate(data: Any, backend: str) -> _Record:
    fields = _META | _HASHES | {"schema", "backend", "dtype", "requests"}
    if (
        not isinstance(data, dict)
        or set(data) != fields
        or type(data["schema"]) is not int
        or data["schema"] != 1
        or data["backend"] != backend
        or data["dtype"] != ("float32" if backend == "hf" else "float16")
    ):
        raise ValueError(f"invalid {backend} capture or precision")
    for key in _META | _HASHES:
        text = data[key]
        if (
            not isinstance(text, str)
            or not text.strip()
            or not text.isprintable()
            or len(text) > 256
        ):
            raise ValueError(f"invalid {backend} {key}")
        if key in _HASHES and not re.fullmatch("[0-9a-f]{64}", text):
            raise ValueError(f"invalid {backend} {key}")
    if backend == "hf" and data["version"] != data["transformers"]:
        raise ValueError("HF reference version mismatch")
    if backend != "hf" and (data["device"] == "cpu" or data["cuda"] == "none"):
        raise ValueError(f"expected a CUDA {backend} capture")
    rows = data["requests"]
    if not isinstance(rows, list) or len(rows) != len(PROMPTS):
        raise ValueError(f"incomplete {backend} request plan")
    for request, (row, prompt) in enumerate(zip(rows, PROMPTS, strict=True)):
        if (
            not isinstance(row, dict)
            or set(row) != {"prompt", "steps"}
            or _encode(row["prompt"]) != _encode(prompt)
            or not isinstance(row["steps"], list)
            or len(row["steps"]) != OUTPUTS
        ):
            raise ValueError(f"invalid {backend} request {request}")
        for i, step in enumerate(row["steps"]):
            if (
                not isinstance(step, dict)
                or set(step) != {"step", "token", "logprob"}
                or type(step["step"]) is not int
                or step["step"] != i
            ):
                raise ValueError(f"invalid {backend} request {request} step {i}")
            try:
                _step(i, step["token"], step["logprob"])
            except ValueError as exc:
                raise ValueError(f"{backend} request {request}: {exc}") from exc
    return data


def _read(path: Path, backend: str) -> tuple[_Record, str]:
    if not path.is_file() or path.stat().st_size > 65536:
        raise ValueError(f"missing or oversized {backend} capture")
    raw = path.read_bytes()
    data = _validate(json.loads(raw, object_pairs_hook=unique_fields), backend)
    if _encode(data) != raw:
        raise ValueError(f"noncanonical {backend} capture")
    return data, hashlib.sha256(raw).hexdigest()


def _tolerance(value: str) -> Fraction:
    if not re.fullmatch(r"(?:0(?:\.[0-9]{1,6})?|1(?:\.0{1,6})?)", value):
        raise ValueError(
            "tolerances must be decimals from 0 to 1 with at most six places"
        )
    return Fraction(value)


def _ordered(a: int, b: int, calls: list[_Call]) -> None:
    """Bind a strict natural comparison to the existing Rattle u64 predicate."""
    if max(a, b) < 2**64:
        calls.append(_decision("ordered", [a, b], a < b))
        return
    # A very small subnormal can require a wide denominator. Check both
    # directions of equal leading limbs and the first unequal limb.
    for i in reversed(range((max(a, b).bit_length() + 63) // 64)):
        x, y = ((n >> (64 * i)) % 2**64 for n in (a, b))
        calls.append(_decision("ordered", [x, y], x < y))
        calls.append(_decision("ordered", [y, x], y < x))
        if x != y:
            break


def _token(reference: int, actual: int, calls: list[_Call], goals: list[str]) -> bool:
    # joined requires strictly positive IDs. Shift both IDs, including zero.
    same = reference == actual
    calls.append(_decision("joined", [reference + 1, actual + 1], same))
    lo, hi = sorted((reference, actual))
    goals.append(f"Equal {lo} {hi}" if same else f"{lo} < {hi}")
    return same


def _bound(
    reference: float,
    actual: float,
    atol: Fraction,
    rtol: Fraction,
    calls: list[_Call],
    goals: list[str],
) -> _Record:
    # Both inputs are finite and nonpositive. Their binary denominators are
    # powers of two. Work on exact absolute magnitudes, with no subtraction
    # in AnTT and no floating-point division in the decision.
    rn, rd = abs(reference).as_integer_ratio()
    xn, xd = abs(actual).as_integer_ratio()
    scale = max(rd, xd)
    r, x = rn * (scale // rd), xn * (scale // xd)
    m = math.lcm(atol.denominator, rtol.denominator)
    a, b = int(atol * m), int(rtol * m)
    lo, hi = sorted((r, x))
    delta = hi - lo
    lhs, rhs = m * delta, a * scale + b * r
    passed = lhs <= rhs
    _ordered(lhs, rhs + 1, calls)
    goals.extend(
        (
            f"Equal ({lo} + {delta}) {hi}",
            f"Equal ({m} * {delta}) {lhs}",
            f"Equal ({a} * {scale} + {b} * {r}) {rhs}",
            f"{lhs} < ({rhs} + 1)" if passed else f"{rhs} < {lhs}",
        )
    )
    return dict(
        ok=passed,
        absolute_error=delta / scale,
        limit=rhs / (scale * m),
        error_numerator=lhs,
        limit_numerator=rhs,
        denominator=scale * m,
    )


def _controls(calls: list[_Call], goals: list[str]) -> None:
    # A representable inclusive boundary and the next float outside it.
    for value, expected in ((-0.125, True), (math.nextafter(-0.125, -math.inf), False)):
        result = _bound(0.0, value, Fraction(1, 8), Fraction(1, 50), calls, goals)
        if result["ok"] != expected:
            raise ValueError("numerical boundary control failed")
    if _token(0, 1, calls, goals):
        raise ValueError("unequal token control passed")


def _formal(
    calls: list[_Call], goals: list[str], antt: Path | None, rattle: Path | None
) -> None:
    with formal_tools(antt, rattle) as tools, TemporaryDirectory() as folder:
        root = Path(folder)
        _write_projects(root, goals)
        for part in sorted(root.glob("part-*")):
            passed, code = _check_antt(tools.antt, part)
            if not passed:
                raise ValueError(
                    f"AnTT numerical check failed in {part.name} (exit {code})"
                )
        for i, (args, expected) in enumerate(_batches(calls)):
            code, output = _invoke(tools.rattle, args, root)
            if code or output != "\n".join(expected):
                raise ValueError(
                    f"Rattle numerical check failed in batch {i} (exit {code})"
                )


def check_numerics(
    *,
    hf: Path,
    vllm: Path | None = None,
    sglang: Path | None = None,
    only: str | None = None,
    atol: str = "0.05",
    rtol: str = "0.02",
    expected_sha256: str | None = None,
    require_formal: bool = False,
    antt: Path | None = None,
    rattle: Path | None = None,
) -> _Record:
    """Compare all requested engines. Single-engine checks require explicit selection."""
    absolute, relative = _tolerance(atol), _tolerance(rtol)
    if only not in (None, "vllm", "sglang"):
        raise ValueError("unknown engine for --only")
    engines = ("vllm", "sglang") if only is None else (only,)
    paths = {"hf": hf}
    for engine, candidate in (("vllm", vllm), ("sglang", sglang)):
        if candidate is not None:
            paths[engine] = candidate
    if set(paths) != {"hf", *engines}:
        raise ValueError(
            "supply both engine captures or select exactly one with --only"
        )
    recordings = {}
    sources = {}
    for name, path in paths.items():
        recording, digest = _read(path, name)
        recordings[name] = recording.pop("requests")
        sources[name] = dict(recording, sha256=digest)
    if len({row["model_sha256"] for row in sources.values()}) != 1:
        raise ValueError("different model weights or configurations")
    policy = dict(atol=str(absolute), rtol=str(relative), units="nats")
    sha = hashlib.sha256(_encode(dict(sources=sources, policy=policy))).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError("numerical capture or tolerance digest mismatch")

    calls: list[_Call] = []
    goals: list[str] = []
    _controls(calls, goals)
    comparisons = []
    for request in range(len(PROMPTS)):
        divergent = set()
        for i in range(OUTPUTS):
            ref = recordings["hf"][request]["steps"][i]
            for name in engines:
                if name in divergent:
                    continue
                step = recordings[name][request]["steps"][i]
                row = dict(
                    backend=name,
                    request=request,
                    step=i,
                    expected_token=ref["token"],
                    observed_token=step["token"],
                    reference=ref["logprob"],
                    observed=step["logprob"],
                )
                if not _token(ref["token"], step["token"], calls, goals):
                    row.update(kind="token_mismatch", ok=False)
                    divergent.add(name)
                else:
                    row.update(
                        _bound(
                            ref["logprob"],
                            step["logprob"],
                            absolute,
                            relative,
                            calls,
                            goals,
                        )
                    )
                    row["kind"] = "ok" if row["ok"] else "out_of_bounds"
                comparisons.append(row)
    failure = next((r for r in comparisons if not r["ok"]), None)
    formal = require_formal or antt is not None or rattle is not None
    if formal:
        _formal(calls, goals, antt, rattle)
    for name, path in paths.items():
        if _read(path, name)[1] != sources[name]["sha256"]:
            raise ValueError(f"{name} evidence changed during verification")
    return dict(
        ok=failure is None,
        first_error=failure,
        sha256=sha,
        policy=policy,
        sources=sources,
        engines=list(engines),
        compared_tokens=len(comparisons),
        compared_logprobs=sum(r["kind"] != "token_mismatch" for r in comparisons),
        comparisons=comparisons,
        controls=["inclusive_boundary", "one_ulp_outside", "wrong_token"],
        full_check=formal,
        antt_claims=len(goals),
        rattle_decisions=len(calls),
    )


def _arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="numeric_action", required=True)
    collect = actions.add_parser("capture", help="Run one local Qwen3-0.6B backend")
    collect.add_argument("backend", choices=BACKENDS)
    collect.add_argument("--model", type=Path, required=True)
    collect.add_argument("--out", type=Path, required=True)
    collect.add_argument("--cpu", action="store_true", help="Use CPU for HF only")
    check = actions.add_parser(
        "check", help="Compare two engines to the FP32 reference offline"
    )
    for backend in BACKENDS:
        check.add_argument("--" + backend, type=Path, required=backend == "hf")
    check.add_argument(
        "--only",
        choices=("vllm", "sglang"),
        help="Compare just the selected engine with HF",
    )
    _budgets(check)
    _budgets(
        actions.add_parser(
            "example", help="Replay vLLM, SGLang and FP32 GPU recordings"
        )
    )


def _budgets(check: argparse.ArgumentParser) -> None:
    check.add_argument(
        "--atol", default="0.05", help="Absolute tolerance in nats (default 0.05)"
    )
    check.add_argument(
        "--rtol", default="0.02", help="Relative tolerance (default 0.02)"
    )
    check.add_argument("--expected-sha256")
    check.add_argument("--require-formal", action="store_true")
    check.add_argument("--antt", type=Path)
    check.add_argument("--rattle", type=Path)
    check.add_argument("--json", action="store_true")


def register_numerics(commands: Any) -> None:
    _arguments(
        commands.add_parser("numerics", help="Compare Qwen3 selected-token logprobs")
    )


def run_numerics(args: argparse.Namespace) -> int:
    if args.numeric_action == "capture":
        if args.out.exists() or not args.out.parent.is_dir():
            raise ValueError("select a new output file in an existing directory")
        try:
            result = capture(args.backend, args.model, cpu=args.cpu)
        except (ImportError, RuntimeError) as exc:
            raise ValueError(f"{args.backend} capture failed: {exc}") from exc
        data = _encode(_validate(result, args.backend))
        with args.out.open("xb") as stream:
            stream.write(data)
        print(
            f"{args.backend} {result['version']}  {args.out}  SHA-256 {hashlib.sha256(data).hexdigest()}"
        )
        return 0
    if args.numeric_action == "example":
        folder = _recordings() / "numeric-gpu"
        args.hf = folder / "hf.json"
        args.vllm = folder / "vllm.json"
        args.sglang = folder / "sglang.json"
        args.only = None
    report = check_numerics(
        hf=args.hf,
        vllm=args.vllm,
        sglang=args.sglang,
        only=args.only,
        atol=args.atol,
        rtol=args.rtol,
        expected_sha256=args.expected_sha256,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.numeric_action == "example":
        pinned = {
            "hf": "29c411299fd27764fd3d9be3065b138a035020bc19a7c9118cfb031e3367ffae",
            "vllm": "785f5fcbc1297cff64a97ba34ecf9567bc27753ef22855d11611e38ce7390476",
            "sglang": "61c368c3118daa0bb63bf76b8016617ab5b966399ea7540428b787baad1b5289",
        }
        if {name: item["sha256"] for name, item in report["sources"].items()} != pinned:
            raise ValueError("bundled numerical capture digest mismatch")
    if args.json:
        print(json.dumps(report, sort_keys=True, allow_nan=False))
    else:
        mode = "AnTT + Rattle" if report["full_check"] else "Python only"
        status = "PASS" if report["ok"] else "FAIL"
        print(
            f"{status}  {', '.join(report['engines'])}  {report['compared_tokens']} tokens, {report['compared_logprobs']} logprobs  {mode}"
        )
        if report["first_error"]:
            print("First error  " + json.dumps(report["first_error"], sort_keys=True))
        print(f"SHA-256  {report['sha256']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _arguments(parser)
    try:
        raise SystemExit(run_numerics(parser.parse_args()))
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
