"""Observe async in-place PyTorch SUM operations on one process-group rank."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import current_thread
from typing import Any

_DTYPES = {"float32", "float16", "bfloat16", "int32", "int64", "float64"}


def _uint(name: str, value: int) -> int:
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"{name} must be a u32 integer")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class PendingSum:
    """Wait once before reading, resizing or reusing the tensor."""

    _owner: AllReduceCapture
    _seq: int
    _buffer: int

    def wait(self) -> None:
        """Observe actual completion from the host, including on CUDA."""
        self._owner._wait(self)


@dataclass(frozen=True)
class _Region:
    start: int
    stop: int
    words: int
    dtype: str


class AllReduceCapture:
    """Record a bounded, single-threaded slice of real all_reduce(SUM) calls.

    Use a fresh output file per rank. All ranks must agree on the group
    identifier and issue the same operations in the same order. The caller
    supplies a distinct logical key per operation, independent of the buffer.
    """

    def __init__(
        self, path: str | Path, *, group: int = 0, process_group: Any = None
    ) -> None:
        self._path = Path(path).absolute()
        self._group = _uint("group", group)
        self._pg = process_group
        self._events: list[dict[str, Any]] = []
        self._keys: set[int] = set()
        self._ranges: list[tuple[int, int]] = []
        self._epochs: list[int] = []
        self._pending: dict[int, tuple[PendingSum, Any, Any, _Region]] = {}
        self._closed = False
        self._failed = False
        self._device: Any = None
        self._torch: Any = None

    def __enter__(self) -> AllReduceCapture:
        import torch

        if self._events or self._closed:
            raise RuntimeError("capture contexts are single-use")
        if os.path.lexists(self._path):
            raise FileExistsError(self._path)
        if not self._path.parent.is_dir():
            raise ValueError("create the recording directory before capture")
        dist = torch.distributed
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("initialize the PyTorch process group before capture")
        self._backend = str(dist.get_backend(self._pg)).lower()
        if self._backend not in ("nccl", "gloo"):
            raise ValueError("select a single NCCL or Gloo backend")
        rank = _uint("rank", dist.get_rank(self._pg))
        self._world = _uint("world_size", dist.get_world_size(self._pg))
        if not 2 <= self._world <= 128 or rank >= self._world:
            raise ValueError("expected a participating rank in a group of 2 to 128")
        self._torch = torch
        self._thread = current_thread()
        self._events.append(
            dict(
                schema="all_reduce_sum/v1",
                rank=rank,
                world_size=self._world,
                group=self._group,
            )
        )
        return self

    def _active(self) -> None:
        if not self._events or self._closed or self._failed:
            raise RuntimeError("capture is not active")
        if current_thread() is not self._thread:
            raise RuntimeError("use the thread that opened this capture")

    def _region(self, tensor: Any) -> _Region:
        torch = self._torch
        if (
            not torch.is_tensor(tensor)
            or tensor.layout != torch.strided
            or tensor.is_nested
            or tensor.is_quantized
            or tensor.requires_grad
            or not tensor.is_contiguous()
        ):
            raise ValueError("expected a contiguous dense inference tensor")
        device = "cuda" if self._backend == "nccl" else "cpu"
        if tensor.device.type != device or (
            self._device is not None and self._device != tensor.device
        ):
            raise ValueError(f"use one {device} device for the entire capture")
        dtype = str(tensor.dtype).removeprefix("torch.")
        words = _uint("words", tensor.numel())
        if not words or dtype not in _DTYPES:
            raise ValueError("expected a nonempty tensor with a supported SUM dtype")
        address = tensor.data_ptr()
        if not address:
            raise ValueError("expected an allocated tensor")
        return _Region(address, address + words * tensor.element_size(), words, dtype)

    def _buffer(self, region: _Region) -> int:
        # Use byte intervals to catch aliases even across different tensor
        # objects. Local addresses never appear in the exported trace.
        for buffer, (start, stop) in enumerate(self._ranges):
            if (start, stop) == (region.start, region.stop):
                if buffer in self._pending:
                    raise ValueError("wait before reusing an in-flight buffer")
                return buffer
            if start < region.stop and region.start < stop:
                raise ValueError("partially overlapping buffers need separate captures")
        self._ranges.append((region.start, region.stop))
        self._epochs.append(0)
        return len(self._ranges) - 1

    def enqueue(self, tensor: Any, *, key: int) -> PendingSum:
        """Launch SUM in place and retain the tensor until the matching wait."""
        self._active()
        key = _uint("key", key)
        if key in self._keys:
            raise ValueError("each SUM needs a distinct logical key")
        seq = len(self._keys)
        if 2 * (seq + 1) * self._world > 8192:
            raise ValueError("capture exceeds 8192 group events, start a shorter trace")
        region = self._region(tensor)
        buffer = self._buffer(region)
        dist = self._torch.distributed
        self._device = tensor.device
        self._failed = True
        work = dist.all_reduce(
            tensor, op=dist.ReduceOp.SUM, group=self._pg, async_op=True
        )
        if work is None:
            raise RuntimeError("the process group returned no asynchronous work")
        handle = PendingSum(self, seq, buffer)
        self._pending[buffer] = (handle, tensor, work, region)
        self._keys.add(key)
        self._events.append(
            dict(
                op="enqueue",
                seq=seq,
                key=key,
                words=region.words,
                dtype=region.dtype,
                buffer=buffer,
                epoch=self._epochs[buffer],
            )
        )
        self._failed = False
        return handle

    def _wait(self, handle: PendingSum) -> None:
        self._active()
        buffer = handle._buffer
        pending = self._pending.get(buffer)
        if pending is None or pending[0] is not handle:
            raise RuntimeError("this SUM has no matching pending work")
        _, tensor, work, region = pending
        self._failed = True
        if self._backend == "nccl":
            # Work.wait() can return after enqueuing a dependency on the
            # current stream. Wait on a later event before reporting completion.
            cuda = self._torch.cuda
            with cuda.device(tensor.device):
                if work.wait() is not True:
                    raise RuntimeError("NCCL did not confirm the stream dependency")
                done = cuda.Event()
                done.record(cuda.current_stream(tensor.device))
                done.synchronize()
        elif work.wait() is not True:
            raise RuntimeError("Gloo did not confirm completion")
        if self._region(tensor) != region:
            raise ValueError("tensor storage or metadata changed during SUM")
        self._events.append(
            dict(
                op="complete",
                seq=handle._seq,
                buffer=buffer,
                epoch=self._epochs[buffer],
            )
        )
        self._epochs[buffer] += 1
        del self._pending[buffer]
        self._failed = False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self._closed = True
            return
        self._active()
        self._closed = True
        if not self._keys or self._pending:
            raise RuntimeError("enqueue at least one SUM and wait for every handle")
        with TemporaryDirectory(dir=self._path.parent) as directory:
            stage = Path(directory) / "rank.jsonl"
            with stage.open("x", encoding="utf-8", newline="\n") as output:
                for event in self._events:
                    output.write(json.dumps(event, separators=(",", ":")) + "\n")
            # A late destination must remain untouched.
            os.link(stage, self._path)
