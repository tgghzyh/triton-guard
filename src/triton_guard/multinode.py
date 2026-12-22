"""Join two independent torchrun node directories and verify their SUM evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .collectives import check_collectives
from .proof import _check_antt
from .proof_suite import _BATCH, _write_projects
from .trace import unique_fields
from .verification import formal_tools

_Row = dict[str, Any]
_WORDS = 64
_HEX = re.compile("[0-9a-f]{64}")


def _encode(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("ascii")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _decode(data: bytes) -> _Row:
    try:
        row = json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
    except RecursionError as exc:
        raise ValueError("invalid nested multinode record") from exc
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    return row


def _config(run_id: str, backend: str, n: int) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", run_id):
        raise ValueError("use a 1–64 character run ID with letters, digits, . _ or -")
    if backend not in ("gloo", "nccl") or type(n) is not int or n not in (1, 3, 6):
        raise ValueError("expected gloo or nccl and 1, 3 or 6 processes per node")


def _identity(
    rank: int, run_id: str, backend: str, n: int, **fingerprints: str
) -> _Row:
    node, local = divmod(rank, n)
    return dict(
        rank=rank,
        node_rank=node,
        local_rank=local,
        world_size=2 * n,
        nproc_per_node=n,
        run_id=run_id,
        backend=backend,
        device=f"cuda:{local}" if backend == "nccl" else "cpu",
        **fingerprints,
    )


def _session(identities: list[_Row], run_id: str, backend: str, n: int) -> str:
    """Bind a fresh per-process nonce and the complete ordered roster."""
    if len(identities) != 2 * n:
        raise ValueError("incomplete process roster")
    fields = ["host", "boot", "process", "nonce"]
    if backend == "nccl":
        fields.append("gpu")
    for rank, identity in enumerate(identities):
        tags = {}
        for key in fields:
            value = identity.get(key)
            if not isinstance(value, str) or not _HEX.fullmatch(value):
                raise ValueError(f"rank {rank} has an invalid identity")
            tags[key] = value
        fixed = _identity(rank, run_id, backend, n, **tags)
        if _encode(identity) != _encode(fixed):
            raise ValueError(f"rank {rank} disagrees with the expected torchrun layout")
    for key in ("host", "boot"):
        if any(
            len({x[key] for x in group}) != 1
            for group in (identities[:n], identities[n:])
        ):
            raise ValueError(f"local workers disagree on {key}")
        if identities[0][key] == identities[n][key]:
            raise ValueError(f"two distinct nodes required, repeated {key}")
    for key in ("process", "nonce"):
        if len({x[key] for x in identities}) != 2 * n:
            raise ValueError(f"duplicate {key} in torchrun roster")
    if backend == "nccl":
        for group in (identities[:n], identities[n:]):
            if len({x["gpu"] for x in group}) != n:
                raise ValueError("two ranks on the same GPU")
    return _sha(_encode(identities))


def _manifest(node: int, session: str, receipts: list[str]) -> _Row:
    return dict(
        schema="two_node_sum/v1",
        node_rank=node,
        session_sha256=session,
        rank_sha256=receipts,
    )


def _check_vectors(record: _Row, rank: int, size: int, session: str) -> None:
    # Closed-form sums are independent of the actual torch operations.
    tag = int(session[8:12], 16) + 1
    triangle = size * (size + 1) // 2
    mask = (1 << size) - 1
    for field in ("inputs", "outputs"):
        vectors = record.get(field)
        if (
            type(vectors) is not list
            or len(vectors) != 3
            or any(type(v) is not list or len(v) != _WORDS for v in vectors)
        ):
            raise ValueError(f"rank {rank} requires three complete {field} vectors")
        for i in range(_WORDS):
            if field == "inputs":
                want = (
                    i + (1 << rank),
                    (i + 3) * (rank + 1) + tag,
                    (1 << rank) - i * (rank + 1) - tag,
                )
            else:
                want = (
                    size * i + mask,
                    (i + 3) * triangle + size * tag,
                    mask - i * triangle - size * tag,
                )
            for seq, expected in enumerate(want):
                value = vectors[seq][i]
                if type(value) is not float or value != expected:
                    raise ValueError(
                        f"rank {rank} {field} SUM {seq} word {i} disagrees with oracle"
                    )


def _check_rank(record: _Row, raw: bytes, rank: int, size: int, session: str) -> None:
    if record.keys() != {"identity", "trace_sha256", "timing", "inputs", "outputs"}:
        raise ValueError(f"rank {rank} has incomplete or unexpected evidence")
    if record["trace_sha256"] != _sha(raw):
        raise ValueError(f"rank {rank} trace digest mismatch")
    rows = [_decode(line) for line in raw.splitlines()]
    group = int(session[:8], 16)
    header = dict(schema="all_reduce_sum/v1", rank=rank, world_size=size, group=group)
    timing = record["timing"]
    if len(rows) != 7 or _encode(rows[0]) != _encode(header):
        raise ValueError(f"rank {rank} has the wrong trace header or length")
    if type(timing) is not list or len(timing) != 6:
        raise ValueError(f"rank {rank} requires six timing records")
    # A and B must both be submitted before either wait. A is reused once.
    order = (0, 1, rank % 2, 1 - rank % 2, 2, 2)
    previous = 0
    for step, seq in enumerate(order):
        issue = step in (0, 1, 4)
        op = "enqueue" if issue else "complete"
        event = dict(op=op, seq=seq, buffer=seq % 2, epoch=seq // 2)
        if issue:
            event.update(key=group ^ (77 + seq), words=_WORDS, dtype="float32")
        if _encode(rows[step + 1]) != _encode(event):
            raise ValueError(f"rank {rank} event {step} disagrees with the experiment")
        span = timing[step]
        if not isinstance(span, dict) or span.keys() != {
            "op",
            "seq",
            "begin_ns",
            "end_ns",
        }:
            raise ValueError(f"rank {rank} has malformed timing evidence")
        begin, end = span["begin_ns"], span["end_ns"]
        if (
            span["op"] != op
            or type(span["seq"]) is not int
            or span["seq"] != seq
            or type(begin) is not int
            or type(end) is not int
            or not previous <= begin < end < 2**63
        ):
            raise ValueError(f"rank {rank} event {step} has inconsistent local timing")
        previous = end
    _check_vectors(record, rank, size, session)


def _read(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular evidence file at {path}")
    with path.open("rb") as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError(f"evidence file exceeds 64 KiB at {path}")
    return data


def _snapshot(nodes: tuple[Path, Path], n: int) -> dict[tuple[int, str], bytes]:
    files = {}
    for node, root in enumerate(nodes):
        expected = {"node.json"}
        for rank in range(node * n, (node + 1) * n):
            expected.update((f"rank-{rank}.jsonl", f"rank-{rank}.json"))
        if (
            root.is_symlink()
            or not root.is_dir()
            or {f.name for f in root.iterdir()} != expected
        ):
            raise ValueError(
                f"node {node} requires a complete, separate directory with no extra files"
            )
        for name in expected:
            files[node, name] = _read(root / name)
    return files


def _natural(value: float, shift: int) -> int:
    # No rounding or string conversion of a fractional measurement.
    if (
        type(value) is not float
        or not value.is_integer()
        or not 0 <= value + shift < 2**24
    ):
        raise ValueError("SUM evidence must translate to exact nonnegative integers")
    return int(value) + shift


def _numeric_proof(
    records: list[_Row], antt: str | Path, work: Path
) -> tuple[int, int]:
    """Prove the measured SUMs and all recipient equalities, lane by lane."""
    size = len(records)
    claims: list[str] = []
    for seq in range(3):
        # Add the same constant to each input of the signed third SUM.
        # The result then has size copies of the constant on its side.
        shift = 1 << 17 if seq == 2 else 0
        for lane in range(_WORDS):
            inputs = [_natural(r["inputs"][seq][lane], shift) for r in records]
            outputs = [_natural(r["outputs"][seq][lane], size * shift) for r in records]
            terms = " + ".join(map(str, inputs))
            claims.append(f"Equal {outputs[0]} ({terms})")
            claims.extend(f"Equal {value} {outputs[0]}" for value in outputs[1:])
    sums = 3 * _WORDS
    if len(claims) != size * sums:
        raise ValueError("incomplete multinode arithmetic coverage")
    _write_projects(work, claims.copy())
    # Require each generated declaration in order, including repeated
    # numerical values. A success summary for a shorter source is insufficient.
    for start in range(0, len(claims), _BATCH):
        part = work / f"part-{start // _BATCH:03d}"
        source = (part / "src/Lib.antt").read_text(encoding="utf-8")
        expected = [
            f"pub fact{i} : {goal}"
            for i, goal in enumerate(claims[start : start + _BATCH])
        ]
        if [s for s in source.splitlines() if s.startswith("pub fact")] != expected:
            raise ValueError("incomplete multinode arithmetic declarations")
        passed, code = _check_antt(antt, part)
        if not passed:
            raise ValueError(
                f"AnTT rejected numeric SUM evidence in {part.name} (exit {code})"
            )
    return sums, (size - 1) * sums


def check_multinode(
    node0: str | Path,
    node1: str | Path,
    *,
    run_id: str,
    backend: str,
    nproc_per_node: int,
    session_sha256: str | None = None,
    out: str | Path | None = None,
    require_formal: bool = False,
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
) -> _Row:
    """Reconstruct one fixed experiment and optionally require both formal tools."""
    n = nproc_per_node
    _config(run_id, backend, n)
    nodes = Path(node0), Path(node1)
    if out is not None and (
        os.path.lexists(out)
        or any(Path(out).resolve().is_relative_to(p.resolve()) for p in nodes)
    ):
        raise ValueError("choose a new output directory outside both node directories")
    files = _snapshot(nodes, n)
    size = 2 * n
    receipts = [files[r // n, f"rank-{r}.json"] for r in range(size)]
    records = [_decode(data) for data in receipts]
    if any(not isinstance(r.get("identity"), dict) for r in records):
        raise ValueError("missing rank identity")
    identities = [r["identity"] for r in records]
    session = _session(identities, run_id, backend, n)
    if session_sha256 is not None and session_sha256 != session:
        raise ValueError("session digest differs from the requested run")
    hashes = [_sha(data) for data in receipts]
    for node in (0, 1):
        if files[node, "node.json"] != _encode(_manifest(node, session, hashes)):
            raise ValueError(
                f"node {node} manifest disagrees with the complete rank set"
            )
    sums = broadcasts = 0
    strict = require_formal or antt is not None or rattle is not None
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        work = Path(tmp)
        for rank, evidence in enumerate(records):
            name = f"rank-{rank}.jsonl"
            raw = files[rank // n, name]
            _check_rank(evidence, raw, rank, size, session)
            (work / name).write_bytes(raw)
        if strict:
            pair = stack.enter_context(formal_tools(antt, rattle))
            antt, rattle = pair.antt, pair.rattle
        verified = check_collectives(
            work,
            world_size=size,
            require_formal=strict,
            antt=antt,
            rattle=rattle,
        )
        if not verified.ok or (strict and not verified.full_check):
            raise ValueError(f"collective verification failed: {verified}")
        if strict:
            sums, broadcasts = _numeric_proof(records, pair.antt, work / "numeric")
            if sums != 3 * _WORDS or broadcasts != (size - 1) * sums:
                raise ValueError("incomplete numeric AnTT verification")
        if files != _snapshot(nodes, n):
            raise ValueError("node files changed during verification")
    if out is not None:
        target = Path(out)
        target.mkdir(mode=0o700, parents=True)
        for rank in range(size):
            name = f"rank-{rank}.jsonl"
            with (target / name).open("xb") as stream:
                stream.write(files[rank // n, name])
    return dict(
        run_id=run_id,
        session_sha256=session,
        backend=backend,
        nodes=2,
        nproc_per_node=n,
        world_size=size,
        sums=3,
        output_words_checked=3 * size * _WORDS,
        numeric_antt="passed" if strict else "not_run",
        sum_claims=sums,
        broadcast_claims=broadcasts,
        **verified.as_dict(),
    )


def add_multinode_arguments(parser: argparse.ArgumentParser) -> None:
    """Share the installed command's options with the standalone example."""
    parser.add_argument("node0", type=Path)
    parser.add_argument("node1", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--session-sha256", help="Pin the digest printed by both launchers"
    )
    parser.add_argument("--backend", required=True, choices=("gloo", "nccl"))
    parser.add_argument("--nproc-per-node", required=True, type=int, choices=(1, 3, 6))
    parser.add_argument(
        "--out", type=Path, help="Optional new directory for verified rank traces"
    )
    parser.add_argument(
        "--require-formal", action="store_true", help="Require AnTT and Rattle"
    )
    parser.add_argument("--antt", type=Path)
    parser.add_argument("--rattle", type=Path)
    parser.add_argument("--json", action="store_true")


def register_multinode(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    add_multinode_arguments(
        commands.add_parser(
            "multinode", help="Verify asynchronous SUM evidence from two torchrun nodes"
        )
    )


def run_multinode(args: argparse.Namespace) -> int:
    result = check_multinode(
        args.node0,
        args.node1,
        run_id=args.run_id,
        session_sha256=args.session_sha256,
        backend=args.backend,
        nproc_per_node=args.nproc_per_node,
        out=args.out,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        tools = "AnTT + Rattle" if result["full_check"] else "Python only"
        print(
            f"PASS {result['run_id']} · {result['world_size']} ranks on two nodes · "
            f"{result['output_words_checked']} SUM outputs · {tools}\n"
            f"Session {result['session_sha256']}"
        )
    return 0
