"""Check the lifetime of recurrent candidate states across speculative rounds."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .layout import _integer
from .speculative import _sequence, _vector, check_speculative


@dataclass(frozen=True, slots=True)
class RollbackCheck:
    """First conflicting observation or incomplete round in a single pool."""

    kind: str
    step: int | None = None
    request: str | None = None
    row: int | None = None
    generation: int | None = None
    slot: int | None = None
    node: int | None = None
    expected: int | str | None = None
    actual: int | str | None = None

    @property
    def ok(self) -> bool:
        return self.kind == "ok"

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, **asdict(self)}

    def __str__(self) -> str:
        if self.ok:
            return "OK  speculative copies match accepted paths and generations"
        where = f"step {self.step} request {self.request} row {self.row} generation {self.generation}"
        if self.slot is not None:
            where += f" slot {self.slot}"
        if self.node is not None:
            where += f" node {self.node}"
        return (
            f"{self.kind.upper()}  {where}  expected {self.expected}, got {self.actual}"
        )

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(str(self))


def _request(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"r[0-9]+", value):
        raise ValueError("request must be an alias like r0")
    return value


def _natural(name: str, value: int) -> int:
    number = _integer(name, value)
    if number < 0:
        raise ValueError(f"{name} must be nonnegative")
    return number


def sglang_verify_events(
    *,
    step: int,
    requests: Sequence[str],
    generations: Sequence[int],
    state_batch_indices: Sequence[int],
    capacity: int,
    steps: int,
    retrieve_parent_token: Sequence[Sequence[int]] | None = None,
    intermediate_state_indices: Sequence[int] | None = None,
    pad_slot_id: int = -1,
) -> list[dict[str, Any]]:
    """Translate host copies of SGLang Mamba verify arguments to physical rows.

    Pass steps=x.shape[1] and capacity=intermediate_states_buffer.shape[1].
    Generations are independent tags supplied by the caller for each request.
    The caller also records resolution and the actual source of each copy.
    """
    step = _natural("step", step)
    capacity = _integer("capacity", capacity)
    steps = _integer("steps", steps)
    if not 1 <= steps <= capacity:
        raise ValueError("steps must lie in [1, capacity]")
    _sequence("requests", requests)
    tags = _vector("generations", generations)
    state = _vector("state_batch_indices", state_batch_indices)
    rows = (
        state
        if intermediate_state_indices is None
        else _vector("intermediate_state_indices", intermediate_state_indices)
    )
    pad = _integer("pad_slot_id", pad_slot_id)
    if not state or not (len(state) == len(requests) == len(tags) == len(rows)):
        raise ValueError("all metadata must cover the same nonempty batch")
    if retrieve_parent_token is not None:
        _sequence("retrieve_parent_token", retrieve_parent_token)
        if len(retrieve_parent_token) != len(state):
            raise ValueError("retrieve_parent_token must cover the batch")
    events = []
    seen: set[int] = set()
    for i, row in enumerate(rows):
        if state[i] == pad:
            continue
        if state[i] < 0 or row < 0 or row in seen:
            raise ValueError(
                "active indices need nonnegative state IDs and distinct cache rows"
            )
        seen.add(row)
        parents = list(range(-1, steps - 1))
        if retrieve_parent_token is not None:
            raw = _vector("retrieve_parent_token", retrieve_parent_token[i])
            if len(raw) != steps:
                raise ValueError("each parent row must cover all steps")
            # The pinned kernel ignores entry zero. Subsequent negative
            # parents leave the running state unchanged before the next token.
            for j in range(1, steps):
                if raw[j] >= j:
                    raise ValueError("a parent must precede its child")
                if raw[j] >= 0:
                    parents[j] = raw[j]
        events.append(
            dict(
                step=step,
                op="verify",
                request=_request(requests[i]),
                row=row,
                generation=_natural("generation", tags[i]),
                capacity=capacity,
                parents=parents,
            )
        )
    return events


@dataclass(slots=True)
class _Round:
    step: int
    request: str
    generation: int
    parents: list[int]
    waiting_since: int
    accepted: list[int] | None = None
    copied: bool = False

    @property
    def complete(self) -> bool:
        return self.copied or self.accepted == []

    def incomplete(self, row: int, actual: str) -> RollbackCheck:
        return RollbackCheck(
            "incomplete",
            self.step,
            self.request,
            row,
            self.generation,
            expected="resolve" if self.accepted is None else "copy",
            actual=actual,
        )


_BASE = {"step", "op", "request", "row", "generation"}
_FIELDS = {
    "verify": _BASE | {"capacity", "parents"},
    "resolve": _BASE | {"accepted"},
    "copy": _BASE | {"slot", "source_generation"},
}


@dataclass(slots=True)
class _Event:
    op: str
    step: int
    request: str
    row: int
    generation: int
    capacity: int
    nodes: list[int]
    slot: int | None = None
    source: int | None = None

    def issue(
        self,
        kind: str,
        expected: int | str | None,
        actual: int | str | None,
        node: int | None = None,
    ) -> RollbackCheck:
        return RollbackCheck(
            kind,
            self.step,
            self.request,
            self.row,
            self.generation,
            self.slot,
            node,
            expected,
            actual,
        )


def _transition(e: _Event, rows: dict[int, _Round], index: int) -> RollbackCheck | None:
    current = rows.get(e.row)
    if e.op == "verify":
        if current is not None:
            if e.generation <= current.generation:
                # A row can skip generations. The unrestricted replay accepts
                # wider counters, but a u32 recording cannot advance past MAX.
                expected = f"a generation greater than {current.generation}"
                if current.generation == 2**32 - 1:
                    expected += " (u32 exhausted for this row)"
                return e.issue("stale_generation", expected, e.generation)
            if not current.complete:
                return current.incomplete(e.row, e.op)
        rows[e.row] = _Round(e.step, e.request, e.generation, e.nodes, index)
        return None

    if current is None or e.generation > current.generation:
        return e.issue("incomplete", "verify", e.op)
    if e.generation < current.generation:
        return e.issue("stale_generation", current.generation, e.generation)
    if current.request != e.request:
        return e.issue("wrong_request", current.request, e.request)
    if e.op == "resolve":
        if current.accepted is not None:
            return e.issue("duplicate_resolve", "one resolution", "repeated resolution")
        # Validate the path before the asynchronous copy is available.
        result = check_speculative(
            parents=[current.parents],
            accepted=[e.nodes],
            capacity=e.capacity,
            committed_slots=[-1],
        )
        if result.kind in ("node", "path"):
            return e.issue(result.kind, result.expected, result.actual, result.node)
        current.accepted = e.nodes
        current.step = e.step
        current.waiting_since = index
        return None

    assert e.slot is not None
    if current.accepted is None:
        return e.issue("incomplete", "resolve", e.op)
    if current.copied:
        return e.issue("duplicate_copy", "one copy", "repeated copy")
    result = check_speculative(
        parents=[current.parents],
        accepted=[current.accepted],
        capacity=e.capacity,
        cache_rows=[e.row],
        committed_slots=[e.slot],
    )
    if not result.ok:
        source_row, candidate = divmod(e.slot, e.capacity)
        discarded = (
            source_row == e.row
            and candidate < len(current.parents)
            and candidate not in current.accepted
        )
        kind = "rolled_back" if discarded else result.kind
        return e.issue(kind, result.expected, e.slot, candidate)
    node = current.accepted[-1]
    if e.source is None:
        return e.issue("incomplete", "source_generation", None, node)
    if e.source != e.generation:
        cause = "stale_source" if e.source < e.generation else "future_source"
        return e.issue(cause, e.generation, e.source, node)
    current.copied = True
    return None


def check_rollback(events: Iterable[Mapping[str, Any]]) -> RollbackCheck:
    """Replay complete rounds in observed order for one fixed-width buffer.

    A verify opens a physical row at a new generation. Resolving an empty
    path closes it immediately. Otherwise one final copy must be observed.
    A source generation is the tag retained by the *actual* state producer.
    No device data is inspected. Irregular metadata raises an exception.
    """
    rows: dict[int, _Round] = {}
    previous = -1
    capacity = 0
    finding = None
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            raise TypeError("expected a rollback event object")
        op = event.get("op")
        if not isinstance(op, str) or op not in _FIELDS or set(event) != _FIELDS[op]:
            raise ValueError("invalid rollback operation or fields")
        step = _natural("step", event["step"])
        if step < previous:
            raise ValueError("step must be nondecreasing")
        previous = step
        row = _natural("row", event["row"])
        generation = _natural("generation", event["generation"])
        request = _request(event["request"])
        observation = _Event(op, step, request, row, generation, capacity, [])
        if op == "verify":
            width = _integer("capacity", event["capacity"])
            if width <= 0 or (capacity and capacity != width):
                raise ValueError("one fixed positive capacity is required")
            capacity = observation.capacity = width
            tree = _vector("parents", event["parents"])
            if (
                not tree
                or len(tree) > capacity
                or any(not -1 <= parent < i for i, parent in enumerate(tree))
            ):
                raise ValueError("expected a nonempty topological tree within capacity")
            observation.nodes = tree
        elif op == "resolve":
            observation.nodes = _vector("accepted", event["accepted"])
        else:
            observation.slot = _natural("slot", event["slot"])
            source = event["source_generation"]
            if source is not None:
                observation.source = _natural("source_generation", source)
        # Validate even the tail of a failing trace before exporting it.
        if finding is None:
            finding = _transition(observation, rows, index)
    if finding is not None:
        return finding
    if not rows:
        raise ValueError("no rollback events supplied")
    # Rows can be reused and multiple actions can start in one scheduler step.
    oldest = min(
        ((r.waiting_since, row) for row, r in rows.items() if not r.complete),
        default=None,
    )
    if oldest is not None:
        row = oldest[1]
        return rows[row].incomplete(row, "end of trace")
    return RollbackCheck("ok")
