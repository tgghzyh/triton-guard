"""Check two-node KV shard writes, page lifetimes and cross-rank reductions."""

from __future__ import annotations

import argparse
import json
import struct
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .collectives import check_collectives
from .multinode import (
    _config,
    _decode,
    _encode,
    _numeric_proof,
    _session,
    _sha,
    _snapshot,
)
from .verification import formal_tools, verify_trace

_Row = dict[str, Any]


def _plan(roster: str, size: int) -> _Row:
    """One global head per rank, K[2] followed by V[2] in each physical slot."""
    return dict(
        schema="two_node_kv/v1",
        roster_sha256=roster,
        shards=[[r, r + 1] for r in range(size)],
        num_blocks=4,
        block_size=4,
        width=4,
        slots=[[3, 0, 4, 7], [1, 2, 5, 6], [2, 1, 3, 0]],
        generations=[[1, 1, 0, 0], [1, 1, 0, 0], [2, 1, 0, 0]],
        owners=[[11, 11, 0, 0], [11, 11, 0, 0], [29, 11, 0, 0]],
    )


def _manifest(node: int, plan: _Row, receipts: list[str]) -> _Row:
    return dict(
        node_rank=node,
        plan=plan,
        rank_sha256=receipts,
        session_sha256=_sha(_encode([plan, receipts])),
    )


def _match(actual: Any, expected: Any, where: str) -> None:
    """Keep a useful rank, step, field and lane on the first disagreement."""
    if type(actual) is not type(expected):
        raise ValueError(f"{where}: expected {type(expected).__name__}")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{where}: missing or unexpected fields")
        for name, value in expected.items():
            _match(actual[name], value, f"{where}.{name}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"{where}: expected {len(expected)} entries")
        for i, item in enumerate(expected):
            _match(actual[i], item, f"{where}[{i}]")
    elif actual != expected or (
        isinstance(expected, float) and actual.hex() != expected.hex()
    ):
        raise ValueError(f"{where}: expected {expected!r}, observed {actual!r}")


def _lifetime(plan: _Row, step: int) -> list[_Row]:
    actions = []
    if step == 0:
        actions.extend([("alloc", 0), ("alloc", 1)])
    elif step == 2:
        actions.extend([("release", 0), ("alloc", 0)])
    actions.extend(
        ("write", block) for block in sorted({s // 4 for s in plan["slots"][step]})
    )
    actions.extend([("read", 0), ("read", 1)])
    events = []
    for op, block in actions:
        turn = step - 1 if op == "release" else step
        events.append(
            dict(
                step=step,
                op=op,
                block=block,
                request=f"req-{plan['owners'][turn][block]}",
                generation=plan["generations"][turn][block],
            )
        )
    return events


def _schedule(plan: _Row, step: int) -> _Row:
    return dict(
        step=step,
        num_blocks=plan["num_blocks"],
        block_size=plan["block_size"],
        width=plan["width"],
        slot_mapping=plan["slots"][step],
    )


def _bits(values: list[float]) -> list[int]:
    return [struct.unpack("<I", struct.pack("<f", v))[0] for v in values]


def _check_turns(records: list[_Row], plan: _Row) -> None:
    """Scalar reference independent of the tensor scatter, copy and SUM."""
    seed = previous = _sha(_encode(plan))
    caches = [[0.0] * 64 for _ in records]
    for step, slots in enumerate(plan["slots"]):
        indices = [4 * s + lane for s in slots for lane in range(4)]
        turns = []
        for rank, record in enumerate(records):
            turn = record["steps"][step]
            where = f"rank {rank} step {step}"
            if not isinstance(turn, dict) or turn.keys() != {
                "previous",
                "ownership",
                "scatter",
                "owners",
                "generations",
                "inputs",
                "outputs",
            }:
                raise ValueError(f"{where}: incomplete KV observations")
            _match(turn["previous"], previous, f"{where} previous")
            _match(turn["ownership"], _lifetime(plan, step), f"{where} ownership")
            for field in ("owners", "generations"):
                _match(turn[field], plan[field][step], f"{where} {field}")
            cache = caches[rank]
            before = _bits(cache)
            base = int(seed[8:12], 16) + 1 + rank * 512 + step * 64
            source = [float(base + i) for i in range(len(indices))]
            for target, word in zip(indices, source, strict=True):
                cache[target] = word
            expected = dict(
                **_schedule(plan, step),
                addresses=indices,
                source=_bits(source),
                before=before,
                after=_bits(cache),
            )
            _match(turn["scatter"], expected, f"{where} scatter")
            _match(turn["inputs"], cache, f"{where} inputs")
            turns.append(turn)
        # Every term is an exactly representable, nonnegative integer. Even the
        # largest permitted twelve-shard sum is below 2**24 in any reduction order.
        sums = [float(sum(map(int, lane))) for lane in zip(*caches, strict=True)]
        for rank, observed in enumerate(turns):
            _match(observed["outputs"], sums, f"rank {rank} step {step} outputs")
        previous = _sha(_encode([_sha(_encode(t)) for t in turns]))
    for rank, record in enumerate(records):
        _match(record["final"], previous, f"rank {rank} final")


def _check_receipt(record: _Row, raw: bytes, rank: int, plan: _Row) -> None:
    if record.keys() != {"identity", "shard", "trace_sha256", "steps", "final"}:
        raise ValueError(f"rank {rank} missing or unexpected fields")
    _match(record["shard"], plan["shards"][rank], f"rank {rank} shard")
    if type(record["steps"]) is not list or len(record["steps"]) != 3:
        raise ValueError(f"rank {rank} requires three complete steps")
    group = int(_sha(_encode(plan))[:8], 16)
    events = [
        dict(
            schema="all_reduce_sum/v1",
            rank=rank,
            world_size=len(plan["shards"]),
            group=group,
        )
    ]
    for step in range(3):
        events.extend(
            [
                dict(
                    op="enqueue",
                    seq=step,
                    epoch=step,
                    buffer=0,
                    key=group ^ (step + 1),
                    words=64,
                    dtype="float32",
                ),
                dict(op="complete", seq=step, epoch=step, buffer=0),
            ]
        )
    _match(
        [_decode(line) for line in raw.splitlines()], events, f"rank {rank} collective"
    )
    _match(record["trace_sha256"], _sha(raw), f"rank {rank} trace digest")


def _pseudonyms(rows: list[_Row]) -> list[_Row]:
    # After exact matching, turn req-11/req-29 into the model's r11/r29.
    return [row | {"request": row["request"].replace("req-", "r")} for row in rows]


def _rank_proofs(
    work: Path, record: _Row, plan: _Row, antt: Path, rattle: Path
) -> dict[str, _Row]:
    steps = record["steps"]
    observed = {
        "scatter": [t["scatter"] for t in steps],
        "ownership": _pseudonyms([e for t in steps for e in t["ownership"]]),
    }
    planned = {
        "scatter": [_schedule(plan, i) for i in range(3)],
        "ownership": _pseudonyms([e for i in range(3) for e in _lifetime(plan, i)]),
    }
    work.mkdir()
    results = {}
    for model in ("scatter", "ownership"):
        trace = work / f"{model}.jsonl"
        coverage = work / f"{model}-schedule.jsonl"
        trace.write_bytes(b"".join(map(_encode, observed[model])))
        coverage.write_bytes(b"".join(map(_encode, planned[model])))
        result = verify_trace(
            trace,
            model=model,
            coverage=coverage,
            require_coverage=True,
            antt=antt,
            rattle=rattle,
        )
        if not result.ok or not result.full_check or not result.report.coverage_sha256:
            raise ValueError(f"{work.name} {model} verification failed: {result}")
        results[model] = result.as_dict()
    return results


def check_distributed_kv(
    node0: str | Path,
    node1: str | Path,
    *,
    run_id: str,
    backend: str,
    nproc_per_node: int,
    session_sha256: str,
    require_formal: bool = False,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
) -> _Row:
    """Check one capture pinned to the final digest printed on both hosts."""
    n = nproc_per_node
    _config(run_id, backend, n)
    nodes = Path(node0), Path(node1)
    files = _snapshot(nodes, n)
    size = n * 2
    raw = [files[i // n, f"rank-{i}.json"] for i in range(size)]
    records = [_decode(data) for data in raw]
    if any(not isinstance(record.get("identity"), dict) for record in records):
        raise ValueError("missing rank identity")
    roster = _session([r["identity"] for r in records], run_id, backend, n)
    plan = _plan(roster, size)
    receipts = list(map(_sha, raw))
    for node in (0, 1):
        expected = _manifest(node, plan, receipts)
        _match(_decode(files[node, "node.json"]), expected, f"node {node} manifest")
    _match(session_sha256, expected["session_sha256"], "launcher session")
    strict = require_formal or antt is not None or rattle is not None
    proofs = []
    sums = broadcasts = 0
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        work = Path(tmp)
        collectives = work / "sums"
        collectives.mkdir()
        for i, record in enumerate(records):
            name = f"rank-{i}.jsonl"
            trace = files[i // n, name]
            _check_receipt(record, trace, i, plan)
            (collectives / name).write_bytes(trace)
        _check_turns(records, plan)
        if strict:
            pair = stack.enter_context(formal_tools(antt, rattle))
            antt, rattle = pair.antt, pair.rattle
        result = check_collectives(
            collectives,
            world_size=size,
            require_formal=strict,
            antt=antt,
            rattle=rattle,
        )
        if not result.ok or (strict and not result.full_check):
            raise ValueError(f"SUM verification failed: {result}")
        if strict:
            for rank, row in enumerate(records):
                proofs.append(
                    _rank_proofs(
                        work / f"rank-{rank}", row, plan, pair.antt, pair.rattle
                    )
                )
            vectors = [
                {
                    key: [turn[key] for turn in row["steps"]]
                    for key in ("inputs", "outputs")
                }
                for row in records
            ]
            sums, broadcasts = _numeric_proof(vectors, pair.antt, work / "numeric")
            if (sums, broadcasts) != (192, (size - 1) * 192):
                raise ValueError("incomplete KV SUM proof")
        if files != _snapshot(nodes, n):
            raise ValueError("KV evidence changed during verification")
    return dict(
        ok=True,
        full_check=strict,
        run_id=run_id,
        backend=backend,
        session_sha256=session_sha256,
        plan_sha256=_sha(_encode(plan)),
        world_size=size,
        nodes=2,
        nproc_per_node=n,
        steps=3,
        writes_checked=48 * size,
        output_words_checked=192 * size,
        sum_claims=sums,
        broadcast_claims=broadcasts,
        numeric_antt="passed" if strict else "not_run",
        collectives=result.as_dict(),
        rank_proofs=proofs,
    )


def register_distributed_kv(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    command = commands.add_parser(
        "distributed-kv", help="Check two-node sharded KV histories"
    )
    command.add_argument("node0", type=Path)
    command.add_argument("node1", type=Path)
    command.add_argument("--backend", choices=("gloo", "nccl"), required=True)
    command.add_argument("--nproc-per-node", type=int, choices=(1, 3, 6), required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument(
        "--session-sha256", required=True, help="Digest printed on both nodes"
    )
    command.add_argument("--require-formal", action="store_true")
    command.add_argument("--antt", type=Path)
    command.add_argument("--rattle", type=Path)
    command.add_argument("--json", action="store_true")


def run_distributed_kv(args: argparse.Namespace) -> int:
    result = check_distributed_kv(
        args.node0,
        args.node1,
        backend=args.backend,
        run_id=args.run_id,
        nproc_per_node=args.nproc_per_node,
        session_sha256=args.session_sha256,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        mode = "AnTT + Rattle" if result["full_check"] else "Python only"
        print(
            f"PASS {result['run_id']} · {result['world_size']} ranks · "
            f"{result['writes_checked']} KV words written · "
            f"{result['output_words_checked']} SUM results · {mode}"
        )
    return 0
