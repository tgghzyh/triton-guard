"""Capture only host-side addressing metadata and replay it on a CPU."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from .layout import _integer
from .paged import PagedKVCheck, check_paged_kv

_FIELDS = {
    "version",
    "step",
    "requests",
    "block_table",
    "lengths",
    "prefix_lengths",
    "block_size",
    "num_blocks",
    "slot_mapping",
}


def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate field {key!r}")
        fields[key] = value
    return fields


def read_events(path: str | Path) -> Iterator[dict[str, Any]]:
    """Read raw JSON Lines without injecting field names or case labels."""
    stream = sys.stdin if str(path) == "-" else Path(path).open(encoding="utf-8")
    number = 0
    try:
        for number, line in enumerate(stream, 1):
            try:
                data = json.loads(line, object_pairs_hook=unique_fields)
                if not isinstance(data, dict):
                    raise ValueError("expected one JSON object")
            except ValueError as exc:
                raise ValueError(f"line {number}: {exc}") from exc
            yield data
    finally:
        if stream is not sys.stdin:
            stream.close()
    if not number:
        raise ValueError("empty trace")


@dataclass(frozen=True, slots=True)
class TraceCheck:
    """The first bad captured batch, with the original pseudonymous request."""

    result: PagedKVCheck
    step: int | None = None
    request: str | None = None
    other_request: str | None = None

    @property
    def ok(self) -> bool:
        return self.result.ok

    @property
    def kind(self) -> str:
        return self.result.kind

    def as_dict(self) -> dict[str, Any]:
        return dict(
            self.result.as_dict(),
            step=self.step,
            request=self.request,
            other_request=self.other_request,
        )

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(str(self))

    def __str__(self) -> str:
        if self.ok:
            return "OK  all captured batches agree"
        return f"step {self.step}  request {self.request}  {self.result}"


def _check_batch(data: Mapping[str, Any]) -> TraceCheck:
    if set(data) != _FIELDS or _integer("version", data["version"]) != 1:
        raise ValueError("expected exactly the version 1 batch fields")
    step = _integer("step", data["step"])
    names = data["requests"]
    if (
        step < 0
        or not isinstance(names, list)
        or not all(isinstance(n, str) and re.fullmatch(r"r[0-9]+", n) for n in names)
    ):
        raise ValueError("expected a nonnegative step and pseudonyms such as r0")
    if len(names) != len(set(names)) or len(names) != len(data["lengths"]):
        raise ValueError("expected one unique request per batch row")
    if data["prefix_lengths"] is None:
        raise ValueError("prefix_lengths must be explicit")
    size = _integer("block_size", data["block_size"])
    for row, length in zip(data["block_table"], data["lengths"], strict=True):
        n = _integer("length", length)
        if size <= 0 or not isinstance(row, list) or len(row) > (n + size - 1) // size:
            raise ValueError("use a positive block size and omit unused block columns")
        for block in row:
            _integer("block", block)
    result = check_paged_kv(
        **{k: v for k, v in data.items() if k not in ("version", "requests", "step")}
    )
    return TraceCheck(
        result,
        step,
        None if result.row is None else names[result.row],
        None if result.other_row is None else names[result.other_row],
    )


def _checked_batches(
    events: Iterable[Mapping[str, Any]],
) -> Iterator[tuple[Mapping[str, Any], TraceCheck]]:
    last = -1
    for number, event in enumerate(events, 1):
        try:
            report = _check_batch(event)
            if event["step"] <= last:
                raise ValueError("batch steps must increase")
            last = event["step"]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line {number}: {exc}") from exc
        yield event, report
    if last == -1:
        raise ValueError("empty trace")


def replay(events: Iterable[Mapping[str, Any]]) -> TraceCheck:
    """Check the whole stream for invalid input, retaining the first mismatch."""
    failure = None
    for _, report in _checked_batches(events):
        if failure is None and not report.ok:
            failure = report
    return failure if failure is not None else TraceCheck(PagedKVCheck("ok"))


def _check_sequence(name: str, value: object) -> None:
    # Check before converting to lists. Byte buffers yield integers, and
    # iterating a mapping or set can silently misalign request metadata.
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray, memoryview)
    ):
        raise TypeError(f"{name} must be an ordered sequence of metadata")


class TraceWriter:
    """One recording session per new file. Capture calls must be serialized."""

    def __init__(self, path: str | Path, *, failures_only: bool = False) -> None:
        self.path = Path(path)
        self.failures_only = failures_only
        self._ids: dict[str, str] = {}
        self._file: TextIO | None = None
        self._step = -1

    def __enter__(self) -> TraceWriter:
        if self._file is not None:
            raise RuntimeError("writer is already open")
        self._file = open(
            self.path,
            "x",
            encoding="utf-8",
            newline="\n",
            opener=lambda p, flags: os.open(p, flags, 0o600),
        )
        self._ids.clear()
        self._step = -1
        return self

    def __exit__(self, *args: Any) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        self._ids.clear()

    def capture(
        self,
        *,
        step: int,
        request_ids: Sequence[str],
        block_table: Sequence[Sequence[int]],
        lengths: Sequence[int],
        prefix_lengths: Sequence[int],
        block_size: int,
        num_blocks: int,
        slot_mapping: Sequence[int],
    ) -> TraceCheck:
        """Drop unused pages and replace request IDs before writing each batch."""
        if self._file is None:
            raise RuntimeError("use TraceWriter as a context manager")
        step = _integer("step", step)
        if step <= self._step:
            raise ValueError("batch steps must be nonnegative and increasing")
        _check_sequence("request_ids", request_ids)
        _check_sequence("lengths", lengths)
        _check_sequence("prefix_lengths", prefix_lengths)
        _check_sequence("block_table", block_table)
        _check_sequence("slot_mapping", slot_mapping)
        if not all(isinstance(r, str) and r for r in request_ids):
            raise ValueError("expected a sequence of nonempty request IDs")
        if len(set(request_ids)) != len(request_ids) or len(request_ids) != len(
            lengths
        ):
            raise ValueError("expected one unique request per batch row")
        size = _integer("block_size", block_size)
        if size < 1:
            raise ValueError("block_size must be positive")
        ends = [_integer("length", n) for n in lengths]
        pages = []
        for i, (n, row) in enumerate(zip(ends, block_table, strict=True)):
            _check_sequence(f"block_table[{i}]", row)
            pages.append([_integer("block", b) for b in row[: (n + size - 1) // size]])
        # Invalid input must not change the aliases assigned to later batches.
        new_ids: dict[str, str] = {}
        names = []
        for request in request_ids:
            name = self._ids.get(request)
            if name is None:
                name = f"r{len(self._ids) + len(new_ids)}"
                new_ids[request] = name
            names.append(name)
        data = dict(
            version=1,
            step=step,
            requests=names,
            block_table=pages,
            lengths=ends,
            prefix_lengths=[_integer("prefix", p) for p in prefix_lengths],
            block_size=size,
            num_blocks=_integer("num_blocks", num_blocks),
            slot_mapping=[_integer("slot", s) for s in slot_mapping],
        )
        report = _check_batch(data)
        if not self.failures_only or not report.ok:
            self._file.write(json.dumps(data, separators=(",", ":")) + "\n")
            self._file.flush()
        self._ids.update(new_ids)
        self._step = step
        return report
