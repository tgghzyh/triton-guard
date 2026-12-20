"""Cross-check full, append-only batch recordings, keyed by request alias."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .trace import TraceCheck, _checked_batches


@dataclass(frozen=True, slots=True)
class ContinuityCheck:
    """First disagreement and coverage of the entire recording."""

    kind: str
    summary: dict[str, Any]
    step: int | None = None
    request: str | None = None
    previous_step: int | None = None
    logical_block: int | None = None
    expected: int | None = None
    actual: int | None = None
    field: str | None = None
    batch: TraceCheck | None = None
    other_request: str | None = None
    write_step: int | None = None
    slot: int | None = None

    @property
    def ok(self) -> bool:
        return self.kind == "ok"

    def as_dict(self) -> dict[str, Any]:
        return dict(self.diagnostic(), summary=self.summary)

    def diagnostic(self) -> dict[str, Any]:
        """Diagnostic without counts, which can change after reduction."""
        if self.batch is not None:
            return self.batch.as_dict()
        if self.kind == "prefix_overwrite":
            return dict(
                ok=False,
                kind=self.kind,
                step=self.step,
                request=self.request,
                previous_step=self.previous_step,
                other_request=self.other_request,
                write_step=self.write_step,
                slot=self.slot,
            )
        return {
            "ok": self.ok,
            "kind": self.kind,
            "step": self.step,
            "request": self.request,
            "previous_step": self.previous_step,
            "logical_block": self.logical_block,
            "expected": self.expected,
            "actual": self.actual,
            "field": self.field,
        }

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(str(self))

    def __str__(self) -> str:
        if self.batch is not None:
            return str(self.batch)
        if self.ok:
            s = self.summary
            return (
                f"OK  {s['requests']} requests  {s['records']} batches  "
                f"{s['slots']} writes  {s['shared_cached_pages']} common cached pages"
            )
        where = f"step {self.step}"
        if self.request is not None:
            where += f"  request {self.request}"
        if self.logical_block is not None:
            where += f"  logical block {self.logical_block}"
        if self.kind == "prefix_overwrite":
            return (
                f"PREFIX_OVERWRITE  {where}  cached slot {self.slot} from step "
                f"{self.previous_step} targeted by {self.other_request} at step {self.write_step}"
            )
        detail = f"{self.field} expected {self.expected}, got {self.actual}"
        return f"{self.kind.upper()}  {where}  {detail}  previous step {self.previous_step}"


class _Prefixes:
    """Defer conflicts until an alias returns. Finished requests can lose pages."""

    def __init__(self) -> None:
        self.holders: dict[int, dict[str, int]] = {}
        self.overwritten: dict[str, tuple[str, int, int]] = {}

    def observe(
        self,
        request: str,
        step: int,
        start: int,
        end: int,
        table: tuple[int, ...],
        size: int,
    ) -> None:
        for logical, page in enumerate(table):
            holders = self.holders.setdefault(page, {})
            offset = max(0, start - logical * size)
            used = min(size, end - logical * size)
            if offset < used:
                # Each append is contiguous. Only its first slot on this
                # page can be the earliest overlap with a cached prefix.
                for alias, limit in list(holders.items()):
                    if alias != request and offset < limit:
                        self.overwritten.setdefault(
                            alias, (request, step, page * size + offset)
                        )
                        del holders[alias]
            holders[request] = max(used, holders.get(request, 0))


def check_continuity(events: Iterable[Mapping[str, Any]]) -> ContinuityCheck:
    """Validate consecutive steps in one fixed pool without relocation or rollback.

    A first observation can start with a cached prefix. Later observations of
    the same alias must continue at the previous length, even after a pause.
    Keep the latest active table for each alias and validate malformed tails.
    """
    history: dict[str, tuple[int, int, tuple[int, ...]]] = {}
    appends: dict[str, int] = {}
    prefixes = _Prefixes()
    first_prefixes: list[int] = []
    common: tuple[int, ...] | None = None
    previous: int | None = None
    pool: dict[str, int] = {}
    failure = None
    records = slots = peak = rows = peak_slots = 0
    for event, batch in _checked_batches(events):
        step = event["step"]
        records += 1
        rows += len(event["requests"])
        slots += len(event["slot_mapping"])
        peak_slots = max(peak_slots, len(event["slot_mapping"]))
        peak = max(peak, len(event["requests"]))
        if failure is None:
            if previous is not None and step != previous + 1:
                failure = ContinuityCheck(
                    "incomplete",
                    {},
                    step,
                    previous_step=previous,
                    expected=previous + 1,
                    actual=step,
                    field="step",
                )
            for key in ("block_size", "num_blocks"):
                value = event[key]
                if pool.setdefault(key, value) != value and failure is None:
                    failure = ContinuityCheck(
                        "incomplete",
                        {},
                        step,
                        previous_step=previous,
                        expected=pool[key],
                        actual=value,
                        field=key,
                    )
            if failure is None and not batch.ok:
                result = batch.result
                failure = ContinuityCheck(
                    batch.kind,
                    {},
                    step,
                    batch.request,
                    logical_block=result.logical_block,
                    expected=result.expected,
                    actual=result.actual,
                    batch=batch,
                )
        previous = step
        for alias, start, end, blocks in zip(
            event["requests"],
            event["prefix_lengths"],
            event["lengths"],
            event["block_table"],
            strict=True,
        ):
            prior = history.get(alias)
            appends[alias] = appends.get(alias, 0) + int(end > start)
            table = tuple(blocks)
            if prior is None:
                first_prefixes.append(start)
                prefix = table[: start // event["block_size"]]
                if common is None:
                    common = prefix
                else:
                    for i, page in enumerate(common):
                        if i >= len(prefix) or prefix[i] != page:
                            common = common[:i]
                            break
            elif failure is None:
                last_step, length, pages = prior
                if start != length:
                    failure = ContinuityCheck(
                        "prefix_length",
                        {},
                        step,
                        alias,
                        previous_step=last_step,
                        expected=length,
                        actual=start,
                        field="prefix_lengths",
                    )
                else:
                    for logical, page in enumerate(pages):
                        if table[logical] != page:
                            failure = ContinuityCheck(
                                "page_changed",
                                {},
                                step,
                                alias,
                                previous_step=last_step,
                                logical_block=logical,
                                expected=page,
                                actual=table[logical],
                                field="block_table",
                            )
                            break
                if failure is None and alias in prefixes.overwritten:
                    writer, write_step, slot = prefixes.overwritten[alias]
                    failure = ContinuityCheck(
                        "prefix_overwrite",
                        {},
                        step,
                        alias,
                        previous_step=last_step,
                        other_request=writer,
                        write_step=write_step,
                        slot=slot,
                    )
            if failure is None:
                prefixes.observe(alias, step, start, end, table, event["block_size"])
            history[alias] = (step, end, table)
    summary = dict(
        records=records,
        slots=slots,
        rows=rows,
        block_size=pool["block_size"],
        num_blocks=pool["num_blocks"],
        requests=len(history),
        min_request_batches=min(appends.values()),
        final_lengths=sorted(length for _, length, _ in history.values()),
        max_batch_rows=peak,
        max_batch_slots=peak_slots,
        first_prefix_lengths=sorted(first_prefixes),
        shared_cached_pages=len(common or ()) if len(history) > 1 else 0,
    )
    if failure is not None:
        return replace(failure, summary=summary)
    return ContinuityCheck("ok", summary)
