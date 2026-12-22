"""Infer the final locations of unique K/V markers after real vLLM CUDA calls.

Use an isolated GPU and a fresh --out directory. Final pool snapshots
reveal the surviving markers. They cannot establish individual store order.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path
from typing import Any

_Row = dict[str, Any]
_Snapshot = tuple[list[int], list[int], list[int]]

_BLOCKS, _SIZE, _DIM = 2, 4, 64
_WIDTH = 2 * (_DIM // 2)  # K then V, two 16-bit channels per word
_POOL = _BLOCKS * _SIZE * _WIDTH
_SLOTS = ((7, 0, -1), (4, 7))


def _inputs(dtype: str = "fp16") -> tuple[list[int], list[list[int]]]:
    """Allocate disjoint marker ranges for the initial pool and every token."""
    count = _POOL + sum(map(len, _SLOTS)) * _WIDTH
    if count > 0x400:
        raise ValueError("marker range exhausted")
    # Both halves are normal in fp16 and bf16. Never round-trip through float.
    base = {"fp16": 0x3800, "bf16": 0x3C00}[dtype]
    words = [lo | ((lo | 0x8000) << 16) for lo in range(base, base + count)]
    start = _POOL
    sources = []
    for slots in _SLOTS:
        end = start + len(slots) * _WIDTH
        sources.append(words[start:end])
        start = end
    return words[:_POOL], sources


def _split(words: list[int]) -> tuple[list[int], list[int]]:
    """Unpack each logical slot into separate contiguous signed int16 arrays."""
    if len(words) % _WIDTH:
        raise ValueError("partial KV row")
    halves: tuple[list[int], list[int]] = ([], [])
    for i, word in enumerate(words):
        dst = halves[(i % _WIDTH) // (_DIM // 2)]
        for value in (word & 0xFFFF, word >> 16):
            dst.append(value if value < 0x8000 else value - 0x10000)
    return halves


def _pack(keys: list[int], values: list[int]) -> list[int]:
    if len(keys) != len(values) or len(keys) % _DIM:
        raise ValueError("incomplete K/V snapshot")
    return [
        (data[i] & 0xFFFF) | ((data[i + 1] & 0xFFFF) << 16)
        for base in range(0, len(keys), _DIM)
        for data in (keys, values)
        for i in range(base, base + _DIM, 2)
    ]


def _locations(source: list[int], before: list[int], after: list[int]) -> list[int]:
    """Infer final addresses without consulting the scheduled destinations."""
    if len(before) != _POOL or len(after) != _POOL:
        raise ValueError("incomplete cache pool")
    if len(set(source)) != len(source):
        raise ValueError("duplicate source marker")
    if set(source).intersection(before):
        raise ValueError("current source marker already present before launch")
    found: dict[int, list[int]] = {}
    for address, word in enumerate(after):
        found.setdefault(word, []).append(address)
    conflicts = {word: places for word, places in found.items() if len(places) > 1}
    if conflicts:
        raise ValueError(f"ambiguous final markers at addresses {conflicts}")
    return [found[word][0] if word in found else -1 for word in source]


def _snapshots(torch: Any, op: Callable[..., Any], dtype: str) -> Iterator[_Snapshot]:
    device = torch.device("cuda:0")
    scalar = {"fp16": torch.float16, "bf16": torch.bfloat16}[dtype]

    def upload(words: list[int], shape: tuple[int, ...]) -> tuple[Any, ...]:
        return tuple(
            torch.tensor(part, dtype=torch.int16, device=device)
            .view(scalar)
            .reshape(shape)
            for part in _split(words)
        )

    def read(pair: tuple[Any, ...]) -> list[int]:
        return _pack(*(t.view(torch.int16).cpu().flatten().tolist() for t in pair))

    initial, sources = _inputs(dtype)
    pool = upload(initial, (_BLOCKS, _SIZE, 1, _DIM))
    scales = tuple(torch.ones(1, device=device, dtype=torch.float32) for _ in range(2))
    for step, (slots, words) in enumerate(zip(_SLOTS, sources, strict=True)):
        inputs = upload(words, (len(slots), 1, _DIM))
        mapping = torch.tensor(slots, device=device, dtype=torch.int64)
        torch.cuda.synchronize(device)
        before = read(pool)
        source = read(inputs)
        if step == 0 and before != initial:
            raise ValueError("initial cache failed bitwise readback")
        if source != words or mapping.tolist() != list(slots):
            raise ValueError("input failed bitwise readback")
        op(*inputs, *pool, mapping, "auto", *scales)
        torch.cuda.synchronize(device)
        after = read(pool)
        if read(inputs) != source or mapping.tolist() != list(slots):
            raise ValueError("operator modified the source or the schedule")
        yield source, before, after


def _jsonl(path: Path, rows: Iterable[_Row]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)


def _record(out: Path, metadata: _Row, snapshots: Iterable[_Snapshot]) -> None:
    plan: list[_Row] = [
        dict(
            step=i,
            num_blocks=_BLOCKS,
            block_size=_SIZE,
            width=_WIDTH,
            slot_mapping=list(slots),
        )
        for i, slots in enumerate(_SLOTS)
    ]
    out.mkdir(mode=0o700, parents=True)
    # Persist the intended schedule before consuming the CUDA generator.
    _jsonl(out / "plan.jsonl", plan)
    rows = []
    try:
        for item, (source, before, after) in zip(plan, snapshots, strict=True):
            row = dict(item, source=source, before=before, after=after)
            rows.append(row)
            if len(source) != len(item["slot_mapping"]) * _WIDTH:
                raise ValueError("incomplete source")
            row["addresses"] = _locations(source, before, after)
    except ValueError as error:
        # Preserve all observed destinations on collision. Never choose a winner.
        _jsonl(
            out / "rejected.json", [dict(metadata, error=str(error), observations=rows)]
        )
        raise
    _jsonl(out / "capture.json", [dict(metadata, launches=len(rows))])
    _jsonl(out / "trace.jsonl", rows)


def capture(out: Path, dtype: str) -> _Row:
    """Run only on a single explicitly selected GPU. Return capture metadata."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"[0-9]+|(?:GPU|MIG)-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*", visible):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one allocated GPU index or UUID")
    if out.exists() or out.is_symlink():
        raise ValueError(f"Choose a new --out directory. Path already exists: {out}")
    try:
        torch = import_module("torch")
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"Install a CUDA build of PyTorch to capture vLLM writes ({exc})"
        ) from exc
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA on the selected GPU")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Expected exactly one GPU visible to PyTorch via CUDA_VISIBLE_DEVICES"
        )
    with torch.cuda.device(0):
        if dtype == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unavailable on the selected device")
        try:
            vllm = import_module("vllm")
            op = import_module("vllm._custom_ops").reshape_and_cache_flash
        except (ImportError, AttributeError, OSError) as exc:
            raise RuntimeError(
                f"Install vLLM with reshape_and_cache_flash matching this PyTorch and CUDA build ({exc})"
            ) from exc
        metadata = dict(
            operator="vllm._custom_ops.reshape_and_cache_flash",
            address_evidence="inferred_from_unique_final_words",
            missing_marker=-1,
            layout="NHD",
            heads=1,
            head_dim=_DIM,
            dtype=dtype,
            kv_cache_dtype="auto",
            torch=torch.__version__,
            vllm=vllm.__version__,
            cuda=torch.version.cuda,
        )
        _record(out, metadata, _snapshots(torch, op, dtype))
    return metadata


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable results"
    )


def register_vllm_scatter(commands: Any) -> None:
    parser = commands.add_parser(
        "capture-vllm-scatter",
        help="Record two synthetic vLLM cache writes on one CUDA GPU",
        description=(
            "Set CUDA_VISIBLE_DEVICES to one allocated GPU index or UUID. "
            "Requires CUDA PyTorch and vLLM. Capture final K/V locations for "
            "offline replay with verify-trace --model scatter."
        ),
    )
    _options(parser)


def run_vllm_scatter(args: argparse.Namespace) -> int:
    try:
        # Framework imports and operator calls may print diagnostics to stdout.
        with redirect_stdout(sys.stderr):
            metadata = capture(args.out, args.dtype)
    except (
        OSError,
        ImportError,
        AttributeError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        message = f"vLLM scatter capture failed: {exc}"
        if args.json:
            print(json.dumps(dict(ok=False, error=message)))
        else:
            print(message, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(dict(metadata, ok=True, launches=len(_SLOTS))))
    elif getattr(args, "legacy", False):
        print(json.dumps(metadata))
    else:
        print(f"Recorded {len(_SLOTS)} {args.dtype.upper()} launches in {args.out}")
        trace = shlex.quote(str(args.out / "trace.jsonl"))
        plan = shlex.quote(str(args.out / "plan.jsonl"))
        print(
            f"triton-guard verify-trace {trace} --model scatter "
            f"--coverage {plan} --require-coverage"
        )
    return 0
