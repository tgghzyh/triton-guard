"""Replay a fixed SGLang HTTP experiment against worker and allocator observations.

The probe uses controlled, public token IDs. Never point it at a shared server.
Physical addresses come exclusively from the isolated worker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

from .proof_suite import check_proof, prove_trace
from .tools import Toolchain
from .trace import read_events
from .verification import formal_tools

_Record = dict[str, Any]
PROMPTS = ((11, 24, 37, 88), (12, 25, 38, 89, 45, 63, 77))
OUTPUTS = 4
LAYERS = 28
CAPACITY = 1024
REUSE_CAPACITY = 64
# Physical slot zero is reserved by TokenToKVPoolAllocator.
_MODELS = ("prefix", "ownership")
_RAW = ("requests", "baseline", "observed", "worker")


def service_capacity(reuse: bool) -> int:
    """Select the allocator limit from the caller's trial, never from evidence."""
    return REUSE_CAPACITY if reuse else CAPACITY


def _prompts(reuse: bool) -> tuple[tuple[int, ...], ...]:
    # Five pairs require 85 allocations. Slot zero is never available.
    return PROMPTS * 5 if reuse else PROMPTS


def _encode(record: Any) -> bytes:
    return (
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def _match(actual: Any, expected: Any, what: str) -> None:
    if _encode(actual) != _encode(expected):
        raise ValueError(f"SGLang {what} mismatch")


def _tokens(values: Any, count: int, limit: int = 151936) -> list[int]:
    if (
        not isinstance(values, list)
        or len(values) != count
        or any(type(t) is not int or not 0 <= t < limit for t in values)
    ):
        raise ValueError("invalid SGLang token or physical slot vector")
    return values


def _requests(nonce: str, *, reuse: bool = False) -> list[_Record]:
    if not isinstance(nonce, str) or not re.fullmatch("[0-9a-f]{32}", nonce):
        raise ValueError("invalid SGLang trial ID")
    return [
        dict(
            rid=f"{nonce}-{i}",
            input_ids=list(prompt),
            sampling_params=dict(
                temperature=0, max_new_tokens=OUTPUTS, ignore_eos=True
            ),
            stream=False,
        )
        for i, prompt in enumerate(_prompts(reuse))
    ]


def _planned(*, reuse: bool = False) -> Iterator[_Record]:
    for index, prompt in enumerate(_prompts(reuse)):
        for n in range(OUTPUTS):
            yield dict(
                step=index * OUTPUTS + n,
                requests=[f"r{index}"],
                prefix_lengths=[len(prompt) + n - 1 if n else 0],
                lengths=[len(prompt) + n],
                block_size=1,
                num_blocks=service_capacity(reuse) + 1,
            )


def prepare_service(out: Path, *, reuse: bool = False) -> list[_Record]:
    """Create an exclusive trial and fix its entire append plan before starting HTTP."""
    out.mkdir(mode=0o700)
    requests = _requests(secrets.token_hex(16), reuse=reuse)
    plan = list(_planned(reuse=reuse))
    for name, rows in (("requests", requests), ("prefix-plan", plan)):
        with (out / f"{name}.jsonl").open("xb") as stream:
            stream.writelines(map(_encode, rows))
    return requests


def http_result(request: _Record, response: _Record) -> _Record:
    """Keep a small, exact subset of the non-streaming HTTP response."""
    meta = response.get("meta_info")
    if not isinstance(meta, dict):
        raise ValueError("missing SGLang response metadata")
    result = dict(
        rid=meta.get("id"),
        prompt_tokens=meta.get("prompt_tokens"),
        completion_tokens=meta.get("completion_tokens"),
        output_ids=_tokens(response.get("output_ids"), OUTPUTS),
    )
    _check_result(request, result)
    return result


def _check_result(request: _Record, result: _Record) -> None:
    _match(
        result,
        dict(
            rid=request["rid"],
            prompt_tokens=len(request["input_ids"]),
            completion_tokens=OUTPUTS,
            output_ids=_tokens(result.get("output_ids"), OUTPUTS),
        ),
        "HTTP result",
    )


def _next(worker: Iterator[_Record], op: str) -> _Record:
    event = next(worker, None)
    if event is None or event.get("op") != op:
        raise ValueError(f"expected an SGLang {op} observation")
    return event


def _check_stores(stores: Any, step: int, expected: list[int]) -> None:
    """Keep exact integer/ordering checks and identify the first failed layer."""
    if not isinstance(stores, list):
        raise ValueError(f"invalid SGLang layer records at step {step}")
    for layer in range(LAYERS):
        where = f"SGLang step {step}, layer {layer}"
        if layer >= len(stores):
            raise ValueError(f"{where} expected slots {expected}, observed no write")
        pair = stores[layer]
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(
                f"{where} expected slots {expected}, observed invalid write"
            )
        index, slots = pair
        if type(index) is not int or index != layer:
            raise ValueError(
                f"{where} expected slots {expected}, observed layer {repr(index)[:32]} "
                f"with slots {repr(slots)[:160]}"
            )
        if _encode(slots) != _encode(expected):
            # Bound diagnostics even for malformed recordings.
            actual = repr(slots)[:160]
            raise ValueError(
                f"{where} expected slots {expected}, observed slots {actual}"
            )
    if len(stores) != LAYERS:
        raise ValueError(f"SGLang step {step}, unexpected layer {LAYERS}")


def _prefix(event: _Record, scheduled: _Record, layer: int) -> _Record:
    """Use this layer's observed addresses and the worker's full physical table."""
    return dict(
        scheduled,
        version=1,
        block_table=[event["table"]],
        slot_mapping=event["stores"][layer][1],
    )


def _histories(
    raw: dict[str, list[_Record]], *, reuse: bool = False
) -> dict[str, list[_Record]]:
    """Check the service boundary before producing either model's input."""
    requests = raw["requests"]
    rid = requests[0].get("rid")
    if not isinstance(rid, str):
        raise ValueError("missing SGLang trial ID")
    _match(requests, _requests(rid.removesuffix("-0"), reuse=reuse), "request plan")
    _match(raw["observed"], raw["baseline"], "greedy baseline")
    worker = iter(raw["worker"])
    prefixes = []
    ownership: list[_Record] = []
    plan: list[_Record] = []
    generations: dict[int, int] = {}
    capacity = service_capacity(reuse)
    prefix_plan = list(_planned(reuse=reuse))
    schedule = iter(prefix_plan)
    for request, response in zip(requests, raw["observed"], strict=True):
        _check_result(request, response)
        prompt = request["input_ids"]
        active: list[int] = []
        row = None
        for n, token in enumerate(response["output_ids"]):
            scheduled = next(schedule)
            step = scheduled["step"]
            seq = len(prompt) + n
            inputs = prompt if not n else [response["output_ids"][n - 1]]
            alloc = _next(worker, "alloc")
            expected = _tokens(alloc.get("slots"), len(inputs), capacity + 1)
            _match(
                alloc,
                dict(
                    op="alloc",
                    slots=expected,
                    before=capacity - len(active),
                    after=capacity - seq,
                ),
                "allocator accounting",
            )
            if 0 in expected or len(set(expected + active)) != seq:
                raise ValueError("reserved or already live SGLang allocation")
            active.extend(expected)
            for block in expected:
                generations[block] = generations.get(block, 0) + 1

            def owner(
                op: str,
                block: int,
                step: int = step,
                alias: str = scheduled["requests"][0],
            ) -> _Record:
                return dict(
                    step=step,
                    op=op,
                    request=alias,
                    block=block,
                    generation=generations[block],
                )

            # The ownership plan comes from allocation returns and the
            # prescribed request lifetime, independently of stores and frees.
            for op in ("alloc", "write"):
                plan.extend(owner(op, block) for block in expected)
            ownership.extend(owner("alloc", block) for block in expected)
            event = _next(worker, "forward")
            _check_stores(event.get("stores"), step, expected)
            if row is None:
                row = event.get("row")
                if type(row) is not int or not 0 <= row < 2**32:
                    raise ValueError("invalid SGLang request pool index")
            _match(
                event,
                dict(
                    op="forward",
                    rid=request["rid"],
                    step=step,
                    mode="DECODE" if n else "EXTEND",
                    row=row,
                    index=[row],
                    host=[seq],
                    length=[seq],
                    inputs=inputs,
                    position=list(range(seq - len(inputs), seq)),
                    table=active,
                    out=expected,
                    stores=event["stores"],
                    sample=[token],
                ),
                f"scheduler or model at step {step}",
            )
            prefix = _prefix(event, scheduled, 0)
            prefixes.append(prefix)
            ownership.extend(owner("write", block) for block in prefix["slot_mapping"])
        released = _next(worker, "release")
        slots = _tokens(released.get("slots"), len(active), capacity + 1)
        _match(
            released,
            dict(
                op="release", slots=slots, before=capacity - len(active), after=capacity
            ),
            "free accounting",
        )
        _match(sorted(slots), sorted(active), "released slots")
        plan.extend(owner("release", block) for block in sorted(active))
        ownership.extend(owner("release", block) for block in sorted(slots))
    if next(worker, None) is not None:
        raise ValueError("extra SGLang worker observation")
    return {
        "prefix": prefixes,
        "ownership": ownership,
        "ownership-plan": plan,
        "prefix-plan": prefix_plan,
    }


class _Evidence(NamedTuple):
    digest: str
    reused: int
    forwards: list[_Record]
    plan: list[_Record]


def _evidence(out: Path, create: bool, *, reuse: bool) -> _Evidence:
    if (out / "failed").exists():
        raise ValueError("failed SGLang worker capture")
    raw: dict[str, list[_Record]] = {}
    digest = hashlib.sha256()
    for name in _RAW:
        path = out / f"{name}.jsonl"
        if not path.is_file() or path.stat().st_size > 2**20:
            raise ValueError(f"missing or oversized SGLang {name} file")
        data = path.read_bytes()
        raw[name] = list(read_events(path))
        if data != b"".join(map(_encode, raw[name])):
            raise ValueError(f"SGLang {name} file differs from observations")
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    derived = _histories(raw, reuse=reuse)
    reused = sum(
        event["op"] == "alloc" and event["generation"] > 1
        for event in derived["ownership"]
    )
    if reuse and not reused:
        raise ValueError("SGLang trial did not reuse a released slot")
    for name in ("prefix-plan", "prefix", "ownership-plan", "ownership"):
        path = out / f"{name}.jsonl"
        canonical = b"".join(map(_encode, derived[name]))
        if create and name != "prefix-plan":
            with path.open("xb") as stream:
                stream.write(canonical)
        if (
            not path.is_file()
            or path.stat().st_size != len(canonical)
            or path.read_bytes() != canonical
        ):
            raise ValueError(f"SGLang {name} file differs from observations")
        digest.update(name.encode() + b"\0" + hashlib.sha256(canonical).digest())
    forwards = [event for event in raw["worker"] if event["op"] == "forward"]
    return _Evidence(digest.hexdigest(), reused, forwards, derived["prefix-plan"])


def _snapshot(out: Path, create: bool, *, reuse: bool = False) -> str:
    return _evidence(out, create, reuse=reuse).digest


def _check_layer(
    evidence: _Evidence, layer: int, tools: Toolchain, coverage_sha256: str
) -> _Record:
    # The plan was fixed before capture and compared byte-for-byte in _evidence.
    # Reconstruct from the validated snapshot, never from the layer-zero proof.
    data = b"".join(
        _encode(_prefix(event, scheduled, layer))
        for event, scheduled in zip(evidence.forwards, evidence.plan, strict=True)
    )
    with TemporaryDirectory() as folder:
        trace = Path(folder) / "prefix.jsonl"
        plan = Path(folder) / "prefix-plan.jsonl"
        proof = Path(folder) / "proof"
        trace.write_bytes(data)
        plan.write_bytes(b"".join(map(_encode, evidence.plan)))
        report = prove_trace(trace, proof, model="prefix", coverage=plan)
        result = check_proof(
            proof,
            against=trace,
            model="prefix",
            coverage=plan,
            require_coverage=True,
            require_formal=True,
            antt=tools.antt,
            rattle=tools.rattle,
        )
        if (
            not result.ok
            or not result.full_check
            or result.report != report
            or report.events != len(evidence.plan)
            or report.recording_sha256 != hashlib.sha256(data).hexdigest()
            or not coverage_sha256
            or report.coverage_sha256 != coverage_sha256
        ):
            raise ValueError(f"invalid prefix proof: {result}")
    return dict(layer=layer, **result.as_dict())


def verify_service(
    out: Path,
    *,
    create: bool = False,
    reuse: bool = False,
    all_layers: bool = False,
    expected_sha256: str | None = None,
    require_formal: bool = False,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
) -> _Record:
    """Build once or recheck existing recordings. All-layer replay is read-only."""
    if all_layers and create:
        raise ValueError("all-layer verification requires an existing capture")
    evidence = _evidence(out, create, reuse=reuse)
    if expected_sha256 is not None and evidence.digest != expected_sha256:
        raise ValueError("SGLang experiment digest mismatch")
    formal = all_layers or require_formal or antt is not None or rattle is not None
    results = {}
    layers: list[_Record] = []
    with formal_tools(antt, rattle) if formal else nullcontext(None) as tools:
        for model in _MODELS:
            trace = out / f"{model}.jsonl"
            coverage = out / f"{model}-plan.jsonl"
            proof = out / f"{model}-proof"
            if create:
                prove_trace(trace, proof, model=model, coverage=coverage)
            result = check_proof(
                proof,
                against=trace,
                model=model,
                coverage=coverage,
                require_coverage=True,
                require_formal=formal,
                antt=None if tools is None else tools.antt,
                rattle=None if tools is None else tools.rattle,
            )
            if not result.ok or (formal and not result.full_check):
                raise ValueError(f"invalid SGLang {model} proof: {result}")
            results[model] = result.as_dict()
        if all_layers:
            if tools is None:
                raise ValueError("all-layer verification requires AnTT and Rattle")
            coverage_sha256 = results["prefix"]["coverage_sha256"]
            for layer in range(LAYERS):
                try:
                    layers.append(_check_layer(evidence, layer, tools, coverage_sha256))
                except (OSError, ValueError) as exc:
                    raise ValueError(f"SGLang layer {layer} failed: {exc}") from exc
    if _snapshot(out, False, reuse=reuse) != evidence.digest:
        raise ValueError("SGLang evidence changed during replay")
    count = len(_prompts(reuse))
    report: _Record = dict(
        ok=True,
        sha256=evidence.digest,
        requests=count,
        forwards=count * OUTPUTS,
        layer_calls=count * OUTPUTS * LAYERS,
        reuse=reuse,
        capacity=service_capacity(reuse),
        reused_allocations=evidence.reused,
        formal=formal,
        proofs=results,
    )
    if all_layers:
        report.update(
            verified_layers=len(layers),
            distinct_prefix_traces=len({r["recording_sha256"] for r in layers}),
            layer_proofs=layers,
        )
    return report


def register_service(commands: Any) -> None:
    parser = commands.add_parser(
        "check-sglang-service",
        help="Recheck SGLang HTTP, worker, allocator and proof files offline",
    )
    parser.add_argument("directory", type=Path, help="Original SGLang service probe")
    parser.add_argument(
        "--all-layers",
        action="store_true",
        help="Rebuild and verify each layer's prefix history with AnTT and Rattle",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Require the ten-request, 64-slot reuse experiment",
    )
    parser.add_argument(
        "--expected-sha256", help="Require the digest saved during capture"
    )
    parser.add_argument(
        "--require-formal",
        action="store_true",
        help="Run AnTT and Rattle for both histories",
    )
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--json", action="store_true")


def run_service(args: argparse.Namespace) -> int:
    report = verify_service(
        args.directory,
        reuse=args.reuse,
        all_layers=args.all_layers,
        expected_sha256=args.expected_sha256,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        mode = "AnTT + Rattle" if report["formal"] else "Python replay only"
        print(
            f"PASS  SGLang prefix and ownership  {report['requests']} requests, "
            f"{report['forwards']} forwards, {report['layer_calls']} layer calls, "
            f"{report['reused_allocations']} reused allocations  {mode}"
        )
        print(f"SHA-256  {report['sha256']}")
        if args.all_layers:
            distinct = report["distinct_prefix_traces"]
            print(
                f"{report['verified_layers']} layers verified, "
                f"{distinct} distinct prefix {'trace' if distinct == 1 else 'traces'}"
            )
            for row in report["layer_proofs"]:
                print(
                    f"Layer {row['layer']:02d}  {row['events']} events  "
                    f"{row['decisions']} decisions  {row['claims']} claims  "
                    f"{row['recording_sha256']}"
                )
    return 0
