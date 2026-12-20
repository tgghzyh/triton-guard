"""Audit a paired generation directory using only its metadata and traces."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from .continuity import check_continuity
from .trace import read_events, unique_fields

_REPORT = "results.json"
_COVERAGE = ("first_prefix_lengths", "shared_cached_pages", "max_batch_rows")


@dataclass(frozen=True, slots=True)
class RunCheck:
    """An offline consistency check. The run does not contain generated tokens."""

    kind: str
    file: str | None = None
    detail: str = ""
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.kind == "ok"

    def __bool__(self) -> bool:
        return self.ok

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(str(self))

    def as_dict(self) -> dict[str, Any]:
        return dict(ok=self.ok, **asdict(self))

    def __str__(self) -> str:
        if not self.ok:
            return f"{self.kind.upper()}  {self.file}  {self.detail}"
        s = self.summary
        return (
            f"OK  pairs {s['pairs']}  captured requests {s['requests']}  "
            f"records {s['records']}  slots {s['slots']}  bytes {s['bytes']}  "
            f"file hashes checked {s['hashes_checked']}\n"
            f"median baseline {s['baseline_median_ms']:.3f} ms  "
            f"capture {s['capture_median_ms']:.3f} ms  "
            f"median paired overhead {s['median_paired_overhead_pct']:+.2f}%\n"
            "Token equality is reported by the driver. The traces contain metadata only."
        )


def _count(value: Any, label: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    try:
        if type(value) in (int, float) and math.isfinite(value):
            if not positive or value > 0:
                return float(value)
    except OverflowError:
        pass
    raise ValueError(
        f"{label} must be a finite {'positive ' if positive else ''}number"
    )


def _validate(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict) or type(data.get("identical_tokens")) is not bool:
        raise ValueError("expected a run object with boolean identical_tokens")
    requests = _count(data.get("requests_per_call"), "requests_per_call")
    _count(data.get("generated_tokens_per_call"), "generated_tokens_per_call", requests)
    if "prompt_lengths" in data:
        lengths = data["prompt_lengths"]
        if not isinstance(lengths, list) or len(lengths) != requests:
            raise ValueError("prompt_lengths needs one length per request")
        for length in lengths:
            _count(length, "prompt_lengths")
    sampling = data.get("sampling", {})
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be an object")
    if "ignore_eos" in sampling and type(sampling["ignore_eos"]) is not bool:
        raise ValueError("sampling.ignore_eos must be a boolean")
    if "max_tokens" in sampling or sampling.get("ignore_eos"):
        _count(sampling.get("max_tokens"), "sampling.max_tokens")
    engine = data.get("engine", {})
    if not isinstance(engine, dict):
        raise ValueError("engine must be an object")
    if (
        "enable_prefix_caching" in engine
        and type(engine["enable_prefix_caching"]) is not bool
    ):
        raise ValueError("engine.enable_prefix_caching must be a boolean")
    for key in (
        "block_size",
        "max_num_seqs",
        "max_num_batched_tokens",
        "max_model_len",
    ):
        if key in engine:
            _count(engine[key], f"engine.{key}")
    _number(data.get("median_paired_overhead_pct"), "median_paired_overhead_pct")
    pairs = data.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("expected a nonempty pairs array")
    baseline, capture, overhead = [], [], []
    for i, pair in enumerate(pairs):
        label = f"pairs[{i}]"
        if not isinstance(pair, dict):
            raise ValueError(f"{label} must be an object")
        for key in ("records", "bytes", "slots"):
            _count(pair.get(key), f"{label}.{key}")
        if "sha256" in pair and (
            not isinstance(pair["sha256"], str)
            or not re.fullmatch("[a-f0-9]{64}", pair["sha256"])
        ):
            raise ValueError(f"{label}.sha256 must contain 64 lowercase hex digits")
        if "first_prefix_lengths" in pair:
            lengths = pair["first_prefix_lengths"]
            if not isinstance(lengths, list):
                raise ValueError(f"{label}.first_prefix_lengths must be an array")
            for length in lengths:
                _count(length, f"{label}.first_prefix_lengths", 0)
        for key in ("shared_cached_pages", "max_batch_rows"):
            if key in pair:
                _count(pair[key], f"{label}.{key}", 0)
        base = _number(pair.get("baseline_ms"), f"{label}.baseline_ms", positive=True)
        observed = _number(pair.get("capture_ms"), f"{label}.capture_ms", positive=True)
        baseline.append(base)
        capture.append(observed)
        overhead.append(_number(100 * (observed / base - 1), f"{label} overhead"))
    return dict(
        pairs=len(pairs),
        baseline_median_ms=_number(median(baseline), "baseline median"),
        capture_median_ms=_number(median(capture), "capture median"),
        median_paired_overhead_pct=_number(median(overhead), "overhead median"),
        requests=0,
        records=0,
        slots=0,
        bytes=0,
        hashes_checked=0,
    )


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _coverage_error(
    data: dict[str, Any], pair: dict[str, Any], actual: dict[str, Any]
) -> str:
    for key in ("requests", "records", "slots", "bytes", *_COVERAGE, "sha256"):
        if key != "requests" and key not in pair:
            continue
        value = data["requests_per_call"] if key == "requests" else pair[key]
        if value != actual[key]:
            return f"{key} expected {value}, got {actual[key]}"
    # Each generated token requires an input in this autoregressive driver,
    # even on a prefix cache hit. This also bounds legacy reports.
    if data["generated_tokens_per_call"] > actual["slots"]:
        return "generated_tokens_per_call exceeds the captured writes"
    if data["generated_tokens_per_call"] > actual["rows"]:
        return "generated_tokens_per_call exceeds the captured request rows"
    sampling = data.get("sampling", {})
    if (
        sampling.get("ignore_eos")
        and data["generated_tokens_per_call"]
        == sampling["max_tokens"] * actual["requests"]
        and actual["min_request_batches"] < sampling["max_tokens"]
    ):
        return "too few captured appends for at least one request"
    engine = data.get("engine", {})
    if engine.get("enable_prefix_caching") is False and any(
        actual["first_prefix_lengths"]
    ):
        return "observed a cached prefix despite engine.enable_prefix_caching=false"
    size = engine.get("block_size")
    if size is not None and size != actual["block_size"]:
        return f"block_size expected {size}, got {actual['block_size']}"
    for key, observed in (
        ("max_num_seqs", actual["max_batch_rows"]),
        ("max_num_batched_tokens", actual["max_batch_slots"]),
        ("max_model_len", max(actual["final_lengths"])),
    ):
        if key in engine and observed > engine[key]:
            return f"observed {observed} exceeds engine.{key} {engine[key]}"
    if data.get("case") == "prefix" and (
        actual["shared_cached_pages"] * actual["block_size"] < 64
    ):
        return "prefix case requires at least 64 shared cached tokens"
    if "prompt_lengths" in data:
        # The final generated token is never an input to this generation.
        writes = sum(data["prompt_lengths"]) - sum(actual["first_prefix_lengths"])
        writes += data["generated_tokens_per_call"] - actual["requests"]
        if writes != actual["slots"]:
            return f"prompt and decode lengths imply {writes} writes, got {actual['slots']}"
        if sampling.get("ignore_eos") is True:
            ends = sorted(
                n + sampling["max_tokens"] - 1 for n in data["prompt_lengths"]
            )
            if ends != actual["final_lengths"]:
                return f"final_lengths expected {ends}, got {actual['final_lengths']}"
    return ""


def audit_run(path: str | Path) -> RunCheck:
    """Check paired timings and all numbered traces without loading any model.

    Reports from 1.0 lack hashes and detailed coverage. Check those fields
    when present. Reject malformed input even after a mismatching capture.
    """
    root = Path(path)
    report = root / _REPORT
    if report.is_symlink() or not report.is_file():
        return RunCheck("incomplete", _REPORT, "expected a regular file")
    try:
        data = json.loads(report.read_text("utf-8"), object_pairs_hook=unique_fields)
        totals = _validate(data)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{_REPORT}: {exc}") from exc
    expected = {f"capture-{i}.jsonl" for i in range(totals["pairs"])}
    extra = {p.name for p in root.glob("capture-*.jsonl")} - expected
    if extra:
        return RunCheck("incomplete", min(extra), "unexpected capture with no pair")

    failure = None
    for i, pair in enumerate(data["pairs"]):
        trace = root / f"capture-{i}.jsonl"
        if trace.is_symlink() or not trace.is_file():
            return RunCheck("incomplete", trace.name, "expected a regular file")
        try:
            checked = check_continuity(read_events(trace))
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(f"{trace.name}: {exc}") from exc
        if failure is not None:
            continue
        if not checked.ok:
            failure = RunCheck(checked.kind, trace.name, str(checked))
            continue
        actual = dict(checked.summary, bytes=trace.stat().st_size)
        for key in ("requests", "records", "slots", "bytes"):
            totals[key] += actual[key]
        if "sha256" in pair:
            actual["sha256"] = _digest(trace)
            totals["hashes_checked"] += 1
        error = _coverage_error(data, pair, actual)
        if error:
            failure = RunCheck("metadata", trace.name, error)
    if failure is not None:
        return failure
    if not data["identical_tokens"]:
        return RunCheck("tokens", _REPORT, "driver reported unequal tokens")
    sampling = data.get("sampling", {})
    if "max_tokens" in sampling:
        limit = sampling["max_tokens"] * data["requests_per_call"]
        generated = data["generated_tokens_per_call"]
        if generated > limit or (sampling.get("ignore_eos") and generated != limit):
            return RunCheck(
                "metadata",
                _REPORT,
                "generated_tokens_per_call disagrees with sampling.max_tokens",
            )
    metric = "median_paired_overhead_pct"
    if not math.isclose(totals[metric], data[metric], abs_tol=1e-9):
        return RunCheck(
            "timing", _REPORT, f"{metric} expected {totals[metric]}, got {data[metric]}"
        )
    return RunCheck("ok", summary=totals)
