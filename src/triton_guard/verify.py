"""Replay data from a bug report with the installed checkers only."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .continuity import check_continuity
from .inspection import inspect_trace
from .trace import read_events, unique_fields

_Report = dict[str, Any]
_FIELDS = {
    "version",
    "command",
    "demo",
    "original",
    "reduced",
    "events_before",
    "events_after",
    "trials",
    "limit_reached",
}
_RELATIVE = {"row", "other_row", "slot_index"}
_KINDS = {
    "continuity": {"prefix_length", "page_changed", "prefix_overwrite"},
    "replay": {
        "missing_block",
        "invalid_block",
        "bounds",
        "prefix",
        "duplicate",
        "slot",
    },
    "lifetime": {
        "busy",
        "released",
        "not_holder",
        "duplicate_share",
        "shared_write",
        "stale_write",
        "stale_generation",
    },
    "rollback": {
        "stale_generation",
        "wrong_request",
        "duplicate_resolve",
        "duplicate_copy",
        "node",
        "path",
        "unexpected_copy",
        "rolled_back",
        "wrong_row",
        "padding",
        "slot",
        "stale_source",
        "future_source",
    },
}


def _number(value: object, minimum: int = 0) -> bool:
    # JSON true and 1.0 compare equal to 1 under ordinary dict equality.
    return type(value) is int and value >= minimum


def _alias(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"r[0-9]+", value) is not None


def _diagnostic(command: str, finding: Any) -> bool:
    if not isinstance(finding, dict) or finding.get("ok") is not False:
        return False
    kind = finding.get("kind")
    if not isinstance(kind, str) or kind not in _KINDS[command]:
        return False
    if not _number(finding.get("step")) or not _alias(finding.get("request")):
        return False

    # Only fields used by the reported failure may be non-null.
    common = {"ok", "kind", "step", "request", "expected", "actual"}
    expected, actual = finding.get("expected"), finding.get("actual")
    if command == "continuity":
        if kind == "prefix_overwrite":
            return (
                finding.keys()
                == {
                    "ok",
                    "kind",
                    "step",
                    "request",
                    "previous_step",
                    "other_request",
                    "write_step",
                    "slot",
                }
                and _number(finding["previous_step"])
                and _number(finding["write_step"])
                and finding["previous_step"] < finding["write_step"] < finding["step"]
                and _alias(finding["other_request"])
                and finding["other_request"] != finding["request"]
                and _number(finding["slot"])
            )
        if finding.keys() != common | {"previous_step", "logical_block", "field"}:
            return False
        previous = finding["previous_step"]
        block = finding["logical_block"]
        return (
            _number(previous)
            and previous < finding["step"]
            and _number(expected)
            and _number(actual)
            and expected != actual
            and (
                (
                    kind == "page_changed"
                    and _number(block)
                    and finding["field"] == "block_table"
                )
                or (
                    kind == "prefix_length"
                    and block is None
                    and finding["field"] == "prefix_lengths"
                )
            )
        )
    if command == "replay":
        indices = {"row", "token", "logical_block"}
        if finding.keys() != common | indices | {
            "slot_index",
            "other_row",
            "other_request",
            "other_token",
        }:
            return False
        if not all(_number(finding[key]) for key in indices):
            return False
        if kind in ("duplicate", "prefix"):
            if not (
                _number(finding["other_row"])
                and _number(finding["other_token"])
                and _alias(finding["other_request"])
            ):
                return False
        elif any(
            finding[k] is not None
            for k in ("other_row", "other_token", "other_request")
        ):
            return False
        if kind in ("missing_block", "invalid_block"):
            return (
                expected is None
                and finding["slot_index"] is None
                and (actual is None if kind == "missing_block" else type(actual) is int)
            )
        return (
            _number(finding["slot_index"]) and _number(expected) and type(actual) is int
        )

    if command == "lifetime":
        if finding.keys() != common | {"op", "block"} or not _number(finding["block"]):
            return False
        if finding["op"] not in (
            "alloc",
            "release",
            "share",
            "detach",
            "write",
            "read",
        ):
            return False
        if kind in ("stale_write", "shared_write") and finding["op"] != "write":
            return False
        if kind in ("stale_write", "stale_generation"):
            return _number(expected) and _number(actual)
        return expected is None and actual is None

    if finding.keys() != common | {"row", "generation", "slot", "node"}:
        return False
    if not _number(finding["row"]) or not _number(finding["generation"]):
        return False
    slot, node = finding["slot"], finding["node"]
    if slot is not None and not _number(slot):
        return False
    if kind == "duplicate_resolve":
        return (
            slot is None
            and node is None
            and (expected, actual) == ("one resolution", "repeated resolution")
        )
    if kind == "duplicate_copy":
        return (
            slot is not None
            and node is None
            and (expected, actual) == ("one copy", "repeated copy")
        )
    if kind == "wrong_request":
        return node is None and _alias(expected) and actual == finding["request"]
    if kind == "stale_generation":
        return node is None and _number(expected) and _number(actual)
    if kind == "node":
        return (
            slot is None
            and type(node) is int
            and expected is None
            and type(actual) is int
            and actual == node
        )
    if kind == "path":
        return (
            slot is None
            and _number(node)
            and _number(expected, -1)
            and _number(actual, -1)
        )
    if slot is None or not _number(node):
        return False
    if kind in ("stale_source", "future_source"):
        return (
            _number(expected) and expected == finding["generation"] and _number(actual)
        )
    return _number(expected, -1) and _number(actual) and actual == slot


def _validate(report: Any) -> None:
    if not isinstance(report, dict):
        raise ValueError("expected a JSON object from triton-guard minimize")
    command = report.get("command")
    if not isinstance(command, str) or command not in _KINDS:
        raise ValueError("expected command replay, continuity, lifetime or rollback")
    batches = command in ("replay", "continuity")
    fields = _FIELDS | {"rows_before", "rows_after"} if batches else _FIELDS
    if "recording_sha256" in report:
        fields = fields | {"recording_sha256"}
        digest = report["recording_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid recording digest")
    if report.keys() != fields:
        raise ValueError("missing or unexpected report fields")
    version = report["version"]
    if not isinstance(version, str) or not re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+(?:\.dev[0-9]+)?", version
    ):
        raise ValueError("expected a package version such as 1.0.0 or 3.1.0.dev0")
    if not all(type(report[k]) is bool for k in ("demo", "limit_reached")):
        raise ValueError("demo and limit_reached must be booleans")
    if not _number(report["trials"]):
        raise ValueError("trials must be a nonnegative integer")
    for key in ("events", "rows") if batches else ("events",):
        before, after = report[key + "_before"], report[key + "_after"]
        if not (_number(before, 1) and _number(after, 1) and after <= before):
            raise ValueError(f"invalid {key} counts before or after reduction")
    for name in ("original", "reduced"):
        if not _diagnostic(command, report[name]):
            raise ValueError(f"invalid {name} diagnostic for {command}")
    if report["original"]["kind"] != report["reduced"]["kind"]:
        raise ValueError("original and reduced diagnostics disagree on kind")
    for key, value in report["original"].items():
        if command == "replay" and key in _RELATIVE:
            continue
        if report["reduced"][key] != value:
            raise ValueError(f"original and reduced diagnostics disagree on {key}")


@dataclass(frozen=True, slots=True)
class BundleCheck:
    """A match means a known failure was reproduced."""

    command: str
    expected: _Report
    observed: _Report

    @property
    def kind(self) -> str:
        if self.observed["kind"] == "incomplete":
            return "incomplete"
        return "reproduced" if self.expected == self.observed else "changed"

    @property
    def ok(self) -> bool:
        return self.kind == "reproduced"

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> _Report:
        return dict(
            ok=self.ok,
            kind=self.kind,
            command=self.command,
            expected=self.expected,
            observed=self.observed,
        )

    def __str__(self) -> str:
        status = f"{self.kind.upper()}  {self.command}  {self.expected['kind']}  step {self.expected['step']}  request {self.expected['request']}"
        if self.ok:
            return status
        if self.kind == "incomplete":
            return f"{status}\nInsufficient evidence. Inspect the trace for missing events or tags."
        if self.observed["ok"]:
            return f"{status}\nThe trace now passes the installed check."
        changes = [
            f"{key} {old} -> {self.observed.get(key)}"
            for key, old in self.expected.items()
            if self.observed.get(key) != old
        ]
        return status + "\n" + ", ".join(changes)

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(str(self))


def verify_bundle(directory: str | Path) -> BundleCheck:
    """Check a report and trace without loading code from the directory.

    A malformed report or input raises ValueError or OSError. A changed or
    inconclusive result returns a diagnostic with ok=False.
    """
    root = Path(directory)
    metadata = root / "report.json"
    trace = root / "trace.jsonl"
    for path in (metadata, trace):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"expected {path.name} as a regular file in the bundle")
    try:
        report = json.loads(
            metadata.read_text("utf-8"), object_pairs_hook=unique_fields
        )
        _validate(report)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"report.json: {exc}") from exc
    try:
        if report["command"] == "continuity":
            cross = check_continuity(read_events(trace))
            summary = cross.summary
            check = BundleCheck("continuity", report["reduced"], cross.diagnostic())
        else:
            actual = inspect_trace(trace)
            if actual.command != report["command"]:
                raise ValueError(
                    "trace.jsonl and report.json describe different trace types"
                )
            summary = actual.summary
            check = BundleCheck(
                actual.command, report["reduced"], actual.result.as_dict()
            )
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"trace.jsonl: {exc}") from exc
    # A shorter replacement can be a valid clean control or incomplete trace.
    # Before claiming success, also confirm the advertised reduced sizes.
    if check.ok and (
        summary["records"] != report["events_after"]
        or summary.get("rows") != report.get("rows_after")
    ):
        raise ValueError("report.json reduction counts disagree with trace.jsonl")
    return check
