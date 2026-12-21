"""Single-worker, eager capture with automatic proof export on normal exit."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, TextIO

from ._capture import Capture
from .layout import _integer
from .sglang import SGLangCapture, capture_sglang
from .trace import TraceWriter
from .vllm import _field, _offline_runner, _pool, _require_registry, capture_vllm_batch

__all__ = ["Capture", "SGLangCapture", "capture_sglang", "capture_vllm_history"]


def _schedule(output: Any) -> dict[str, tuple[int, int]]:
    """Read CPU SchedulerOutput before the runner prepares any device inputs."""
    if _field(output, "scheduled_spec_decode_tokens"):
        raise ValueError("speculative vLLM budgets are not exact append plans")
    counts = _field(output, "num_scheduled_tokens")
    total = _integer(
        "total_num_scheduled_tokens", _field(output, "total_num_scheduled_tokens")
    )
    if not isinstance(counts, Mapping):
        raise ValueError("expected request token counts")
    cached = _field(output, "scheduled_cached_reqs")
    rows = [
        (_field(r, "req_id"), _field(r, "num_computed_tokens"))
        for r in _field(output, "scheduled_new_reqs")
    ]
    rows.extend(
        zip(
            _field(cached, "req_ids"),
            _field(cached, "num_computed_tokens"),
            strict=True,
        )
    )
    plan: dict[str, tuple[int, int]] = {}
    for name, computed in rows:
        if not isinstance(name, str) or not name or name in plan or name not in counts:
            raise ValueError("missing or duplicate scheduled request")
        start = _integer("num_computed_tokens", computed)
        width = _integer("num_scheduled_tokens", counts[name])
        if start < 0 or width <= 0 or start + width >= 2**32:
            raise ValueError("expected positive scheduled appends within u32")
        plan[name] = start, start + width
    if set(plan) != set(counts) or sum(b - a for a, b in plan.values()) != total:
        raise ValueError("inconsistent scheduled token totals or request set")
    return plan


@contextmanager
def _hook(
    recorder: _AppendRecorder, name: str, handler: Callable[..., Any]
) -> Iterator[None]:
    runner = recorder.runner
    original = _field(runner, name)
    if getattr(original, "_triton_guard_active", False) is True:
        raise ValueError("this runner already has a capture context")
    signature = inspect.signature(original)
    local = name in vars(runner)

    @wraps(original)
    def observed(*args: Any, **kwargs: Any) -> Any:
        if recorder.failed:
            raise RuntimeError("previous vLLM callback failed")
        try:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            result = handler(bound.arguments, lambda: original(*args, **kwargs))
            if recorder.failed:
                raise RuntimeError("nested vLLM callback failed")
            return result
        except BaseException:
            # Record errors even when a framework callback catches them.
            # No subsequent attention batch can repair a lost observation.
            recorder.failed = True
            raise

    observed._triton_guard_active = True  # type: ignore[attr-defined]
    setattr(runner, name, observed)
    try:
        yield
        if getattr(runner, name, None) is not observed:
            raise RuntimeError(f"vLLM replaced {name} during capture")
    finally:
        if getattr(runner, name, None) is observed:
            if local:
                setattr(runner, name, original)
            else:
                delattr(runner, name)


class _AppendRecorder:
    def __init__(self, runner: Any, writer: TraceWriter, stream: TextIO) -> None:
        self.runner, self.writer, self.stream = runner, writer, stream
        self.size, self.blocks = _pool(runner)
        self.aliases: dict[str, str] = {}
        self.step = 0
        self.plan: dict[str, tuple[int, int]] | None = None
        self.pending: list[str] | None = None
        self.batch: Any = None
        self.failed = False

    def execute(self, args: Mapping[str, Any], forward: Callable[[], Any]) -> Any:
        if self.plan is not None:
            raise RuntimeError("overlapping vLLM execution")
        if args.get("dummy_run", False):
            raise ValueError("profile and dummy batches are unsupported")
        output = args.get("scheduler_output")
        self.plan = _schedule(output)
        if any(
            entry.req_id in self.aliases
            for entry in _field(output, "scheduled_new_reqs")
        ):
            raise ValueError("resumed or reused vLLM request IDs are unsupported")
        expected = self.step + bool(self.plan)
        result = forward()
        if self.pending is not None or self.step != expected:
            raise RuntimeError("missing matching vLLM attention batch")
        self.plan = None
        return result

    def inputs(self, args: Mapping[str, Any], forward: Callable[[], Any]) -> Any:
        if not self.plan or self.pending is not None:
            raise RuntimeError("missing or repeated vLLM input preparation")
        batch = args.get("batch_req_state")
        ids = list(_field(batch, "req_ids"))
        if len(ids) != len(self.plan) or set(ids) != set(self.plan):
            raise ValueError("CPU batch differs from scheduled requests")
        aliases = [self.aliases.setdefault(r, f"r{len(self.aliases)}") for r in ids]
        record = dict(
            step=self.step,
            requests=aliases,
            prefix_lengths=[self.plan[name][0] for name in ids],
            lengths=[self.plan[name][1] for name in ids],
            block_size=self.size,
            num_blocks=self.blocks,
        )
        self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.stream.flush()
        self.pending = ids
        self.batch = forward()
        return self.batch

    def attention(self, args: Mapping[str, Any], forward: Callable[[], Any]) -> Any:
        if self.pending is None or self.batch is None:
            raise RuntimeError("attention batch without matching scheduler inputs")
        if args.get("input_batch") is not self.batch:
            raise RuntimeError("attention received a different prepared batch")
        batch, self.batch = self.batch, None
        prepared = forward()
        _require_registry(self.runner)
        capture_vllm_batch(
            self.runner, batch, prepared, step=self.step, emit=self._record
        )
        return prepared

    def _record(self, **fields: Any) -> None:
        if self.pending is None or self.step != fields["step"]:
            raise RuntimeError("attention batch without matching scheduler inputs")
        if self.pending != fields["request_ids"]:
            raise ValueError("attention rows disagree with CPU request order")
        report = self.writer.capture(**fields)
        report.require_ok()
        if (fields["block_size"], fields["num_blocks"]) != (self.size, self.blocks):
            raise ValueError("vLLM cache pool geometry changed")
        for i, name in enumerate(self.pending):
            actual = fields["prefix_lengths"][i], fields["lengths"][i]
            if self.plan is None or self.plan[name] != actual:
                raise ValueError(
                    f"vLLM append differs from scheduler at step {self.step}, row {i}"
                )
        self.pending = None
        self.step += 1


@contextmanager
def capture_vllm_history(
    llm: Any,
    out: str | Path,
    *,
    coverage: str | Path | None = None,
    expect: str = "ok",
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
    require_formal: bool = False,
) -> Iterator[Capture]:
    """Observe one in-process vLLM LLM and verify a closed append history.

    The CPU schedule is captured before prepare_inputs. Optionally supply
    a separate plan to check in addition to the online scheduler comparison.
    Capture is intentionally synchronous. Use one caller per eager runner.
    """
    runner = _offline_runner(llm)
    if coverage is not None and not Path(coverage).is_file():
        raise ValueError("expected an existing external schedule")
    path = Path(out)
    schedule = path / "scheduler.jsonl"
    session = Capture(path, schedule if coverage is None else Path(coverage))
    with session._verification("prefix", expect, antt, rattle, require_formal):
        with (
            TraceWriter(session.trace) as writer,
            schedule.open("x", encoding="utf-8", newline="\n") as stream,
        ):
            recorder = _AppendRecorder(runner, writer, stream)
            with (
                _hook(recorder, "execute_model", recorder.execute),
                _hook(recorder, "prepare_inputs", recorder.inputs),
                _hook(recorder, "prepare_attn", recorder.attention),
            ):
                yield session
        if recorder.failed or recorder.pending is not None:
            raise RuntimeError("incomplete vLLM execution during capture")
        if recorder.step == 0:
            raise RuntimeError("no scheduled vLLM attention batches captured")
