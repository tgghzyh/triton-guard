"""Consume collective evidence against the original, schema-checked rank logs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .proof_suite import TraceProof, _Call
from .repro import _recording_digest

_Event = dict[str, Any]
_Finding = tuple[str, int | None, str]
_TYPES = {
    "float32": 0,
    "float16": 1,
    "bfloat16": 2,
    "int32": 3,
    "int64": 4,
    "float64": 5,
}
_DENIED = 0xFFFFFFFFFFFFFFFF


@dataclass
class _Evidence:
    calls: list[_Call]
    claims: list[str]
    position: int = 0
    seen: set[str] = field(default_factory=set)

    def take(self, name: str, args: tuple[int, ...], answer: int | bool) -> None:
        # Equality alone would accept True for a cursor of 1.
        i = self.position
        if i >= len(self.calls):
            raise ValueError(f"missing collective decision {i} ({name})")
        item = self.calls[i]
        if (
            type(item) is not tuple
            or item != (name, args, answer)
            or any(type(value) is not int for value in item[1])
            or type(item[2]) is not type(answer)
        ):
            raise ValueError(f"wrong collective decision {i} ({name})")
        self.position += 1

    def fact(self, statement: str) -> None:
        # AnTT declarations are deduplicated in first-use order.
        if statement in self.seen:
            return
        i = len(self.seen)
        if i >= len(self.claims) or self.claims[i] != statement:
            raise ValueError(f"missing or incorrect collective claim {i}")
        self.seen.add(statement)

    def compare(self, x: int, y: int) -> None:
        lo, hi = sorted((x, y))
        self.fact(f"Equal {lo} {hi}" if lo == hi else f"{lo} < {hi}")


def _consume(traces: list[list[_Event]], proof: _Evidence) -> _Finding:
    reference = [r for r in traces[0] if r.get("op") == "enqueue"]
    count = len(reference)
    for rank, trace in enumerate(traces):
        issued = sum(r.get("op") == "enqueue" for r in trace)
        joined = 0 < count == issued
        proof.take("joined", (count, issued), joined)
        proof.compare(count, issued)
        proof.compare(0, count)
        if not joined:
            return (
                "collective_count",
                None,
                f"rank {rank} enqueued {issued} SUM operations, rank 0 enqueued {count}. "
                "A nonempty sequence is required",
            )

        # Track completed uses and outstanding sequences separately. Packing
        # occurs only at the Rattle boundary, never to decide a transition.
        completed: dict[int, int] = {}
        active: dict[int, int] = {}
        ordinal = 0
        for step, row in enumerate(trace[1:]):
            seq, buf, epoch = row["seq"], row["buffer"], row["epoch"]
            where = f"rank {rank}, event {step}, seq {seq}, buffer {buf}"
            enqueue = row["op"] == "enqueue"
            if enqueue:
                ref = reference[ordinal]
                fields = (
                    ("sequence", ordinal, seq),
                    ("schedule key", row["key"], ref["key"]),
                    ("element count", row["words"], ref["words"]),
                    ("dtype", _TYPES[row["dtype"]], _TYPES[ref["dtype"]]),
                )
                errors = [name for name, left, right in fields if left != right]
                if row["words"] == 0:
                    errors.append("empty payload")
                args = tuple(n for _, x, y in fields for n in (x, y))
                proof.take("collective", args, 0 if errors else ordinal + 1)
                for _, x, y in fields:
                    proof.compare(x, y)
                proof.compare(0, row["words"])
                if errors:
                    return (
                        "collective_mismatch",
                        step,
                        f"{where}: {', '.join(errors)} differs from the nonempty "
                        f"SUM schedule at ordinal {ordinal}",
                    )
                proof.fact(f"Equal {ordinal + 1} ({ordinal} + 1)")
                ordinal += 1

            generation = completed.setdefault(buf, 0)
            pending = active.get(buf, -1) + 1
            before = (generation << 32) | pending
            token = seq + 1
            live = (epoch << 32) | token
            failure = ""
            if enqueue:
                if buf in active:
                    failure = "buffer_busy"
                elif generation != epoch:
                    failure = "stale_epoch"
                after = live
            else:
                if active.get(buf) != seq or generation != epoch:
                    failure = "unmatched_completion"
                after = (generation + 1) << 32
            proof.take(
                "flight",
                (before, epoch, 1 if enqueue else 2, token),
                _DENIED if failure else after,
            )
            proof.fact(f"Equal {live} ({epoch} * 4294967296 + {token})")
            proof.compare(before, epoch << 32 if enqueue else live)
            if failure:
                return (
                    failure,
                    step,
                    f"{where}: {row['op']} at epoch {epoch}, stored epoch {generation}, "
                    f"outstanding token {pending}",
                )
            if enqueue:
                active[buf] = seq
            else:
                del active[buf]
                completed[buf] += 1
                proof.fact(f"Equal {after} (({epoch} + 1) * 4294967296)")

        for buf, generation in sorted(completed.items()):
            idle = generation << 32
            state = idle | (active.get(buf, -1) + 1)
            proof.take(
                "flight", (state, generation, 3, 1), _DENIED if buf in active else idle
            )
            proof.compare(state, idle)
            if buf in active:
                return (
                    "pending_collective",
                    len(trace) - 1,
                    f"rank {rank} ended with seq {active[buf]} pending on buffer {buf}",
                )
    return (
        "ok",
        None,
        f"{len(traces)} ranks agree on {count} SUM operations and all recorded buffers drained",
    )


def bind_group(
    traces: list[list[_Event]],
    report: TraceProof,
    calls: list[_Call],
    claims: list[str],
) -> None:
    """Require exactly the evidence through the first fault, including final fences."""
    proof = _Evidence(calls, claims)
    kind, step, detail = _consume(traces, proof)
    if proof.position != len(calls) or len(proof.seen) != len(claims):
        raise ValueError("trailing collective evidence")
    rows = [row for trace in traces for row in trace]
    expected = TraceProof(
        "collectives",
        kind,
        step,
        detail,
        _recording_digest(rows),
        len(rows) - len(traces),
        proof.position,
        len(proof.seen),
    )
    if (
        report != expected
        or type(report.step) is not type(step)
        or any(
            type(n) is not int for n in (report.events, report.decisions, report.claims)
        )
    ):
        raise ValueError(
            "collective report disagrees with the original rank recordings"
        )
