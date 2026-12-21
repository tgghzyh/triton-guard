"""Record pinned SGLang Mamba verification calls and the state copies they feed."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Concatenate, ParamSpec, TextIO, TypeVar

from ._capture import Capture
from .layout import _integer
from .rollback import sglang_verify_events
from .trace import _check_sequence


@dataclass(frozen=True, slots=True)
class _Snapshot:
    pool: object
    generation: int
    slot: int
    tensor: Any


@dataclass(frozen=True, slots=True)
class _Draft:
    request: str
    generation: int
    row: int
    destination: int
    live: int


def _list(name: str, values: Any) -> list[Any]:
    if hasattr(values, "tolist"):
        values = values.tolist()
    _check_sequence(name, values)
    return list(values)


def _indices(name: str, tensor: Any, batch: int) -> list[int]:
    # The pinned kernel uses pointer + pid_b for both index vectors.
    if tensor is None or tuple(tensor.shape) != (batch,) or not tensor.is_contiguous():
        raise ValueError(f"expected contiguous {name} with one index per row")
    return [_integer(name, i) for i in _list(name, tensor)]


def _same_view(original: Any, current: Any) -> bool:
    if original is current:
        return True
    return (
        getattr(original, "is_set_to", None) is not None
        and original.dtype == current.dtype
        and bool(original.is_set_to(current))
    )


def _interval(tensor: Any) -> tuple[int, int]:
    # data_ptr includes the storage offset. A contiguous, nonempty tensor
    # occupies one dense byte interval with disjoint first-axis slices.
    if (
        not callable(getattr(tensor, "is_contiguous", None))
        or not tensor.is_contiguous()
    ):
        raise ValueError("SGLang state and cache require contiguous, disjoint rows")
    if not callable(getattr(tensor, "data_ptr", None)) or not callable(
        getattr(tensor, "element_size", None)
    ):
        raise ValueError("cannot determine SGLang state or cache byte range")
    start = _integer("data_ptr", tensor.data_ptr())
    size = _integer("element_size", tensor.element_size())
    if start <= 0 or size <= 0 or any(n <= 0 for n in tensor.shape):
        raise ValueError("invalid SGLang state or cache byte range")
    return start, start + size * math.prod(tensor.shape)


def _layout(state: Any, cache: Any) -> tuple[Any, ...]:
    device = getattr(state, "device", None)
    if device is None or getattr(cache, "device", None) != device:
        raise ValueError("SGLang state and cache need one known device")
    a, b = _interval(state), _interval(cache)
    if a[0] < b[1] and b[0] < a[1]:
        raise ValueError("SGLang state and cache byte ranges overlap")
    return device, tuple(state.shape), tuple(cache.shape), a, b


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _observed(
    method: Callable[Concatenate[SGLangCapture, _P], _T],
) -> Callable[Concatenate[SGLangCapture, _P], _T]:
    # Enter before argument binding. A caller catching TypeError must not
    # accidentally authorize a proof with a missing operation.
    @wraps(method)
    def observed(self: SGLangCapture, /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        with self._operation():
            return method(self, *args, **kwargs)

    return observed


class SGLangCapture(Capture):
    """Forward verify calls and record scheduler acceptance and real copies.

    Row arguments refer to the original batch, including its padded rows.
    Use one context for one Mamba layer, state pool, cache and stream.
    """

    def __init__(
        self, update: Callable[..., Any], out: Path, coverage: Path | None
    ) -> None:
        super().__init__(out, coverage)
        self._signature = inspect.signature(update)
        self._update = update
        self._pool = object()
        self._aliases: dict[str, str] = {}
        self._rows: dict[int, _Draft] = {}
        self._batch = 0
        self._pending: set[int] = set()
        self._state: Any = None
        self._cache: Any = None
        self._layout: tuple[Any, ...] | None = None
        self._step = -1
        self._file: TextIO | None = None
        self._failed = False
        self._busy = False

    def _check_layout(self) -> None:
        if self._state is not None and self._layout != _layout(
            self._state, self._cache
        ):
            raise ValueError("SGLang state or cache storage changed")

    @contextmanager
    def _operation(self) -> Iterator[None]:
        if self._file is None or self._failed:
            raise RuntimeError("SGLang capture is inactive or previously failed")
        if self._busy:
            self._failed = True
            raise RuntimeError("overlapping SGLang callbacks")
        self._busy = True
        try:
            self._check_layout()
            yield
            self._check_layout()
            if self._failed:
                raise RuntimeError("nested SGLang callback failed")
        except BaseException:
            self._failed = True
            raise
        finally:
            self._busy = False

    def _emit(self, **record: Any) -> None:
        if self._file is None:
            raise RuntimeError("inactive SGLang capture")
        step = _integer("step", record["step"])
        if not self._step <= step < 2**32 or step < 0:
            raise ValueError("expected nondecreasing u32 steps")
        self._step = record["step"] = step
        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._file.flush()

    def _draft(self, index: int) -> _Draft:
        i = _integer("batch index", index)
        if i not in self._rows:
            raise ValueError("unknown or padded SGLang batch index")
        return self._rows[i]

    @_observed
    def verify(
        self,
        /,
        *args: Any,
        step: int,
        request_ids: Sequence[str],
        generations: Any,
        **kwargs: Any,
    ) -> Any:
        """Call selective_state_update with unchanged framework arguments.

        Supply request IDs and producer generations from the scheduler, one per
        input row. Host copies of metadata can synchronize accelerator work.
        """
        if self._pending:
            raise RuntimeError("unfinished SGLang batch before next verify")
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        fields = bound.arguments
        if fields.get("disable_state_update") is not True:
            raise ValueError(
                "expected a speculative verify with disable_state_update=True"
            )
        cache = fields.get("intermediate_states_buffer")
        state = fields.get("state")
        x = fields.get("x")
        if cache is None or state is None or x is None:
            raise ValueError("missing SGLang state, x or intermediate_states_buffer")
        if self._state is not None and (
            not _same_view(self._state, state) or not _same_view(self._cache, cache)
        ):
            raise ValueError("SGLang state or cache pool changed")
        self._layout = _layout(state, cache)
        if (
            len(x.shape) != 4
            or len(state.shape) != 4
            or len(cache.shape) != 5
            or tuple(cache.shape[2:]) != tuple(state.shape[1:])
            or tuple(x.shape[2:]) != tuple(state.shape[1:3])
        ):
            raise ValueError("expected 4D Mamba inputs and a contiguous 5D state cache")
        batch, steps = x.shape[:2]
        capacity = cache.shape[1]
        if (
            not 0 < batch <= 65536
            or not 0 < steps <= min(65536, capacity)
            or capacity >= 2**32
        ):
            raise ValueError("invalid or oversized SGLang verify batch")
        requested = fields.get("cache_steps")
        if requested is not None and _integer("cache_steps", requested) != steps:
            raise ValueError("cache_steps must equal x.shape[1]")
        states = _indices(
            "state_batch_indices", fields.get("state_batch_indices"), batch
        )
        rows = fields.get("intermediate_state_indices")
        physical = (
            states
            if rows is None
            else _indices("intermediate_state_indices", rows, batch)
        )
        pad = _integer("pad_slot_id", fields.get("pad_slot_id", -1))
        ids = _list("request_ids", request_ids)
        tags = _list("generations", generations)
        if len(ids) != batch or len(tags) != batch:
            raise ValueError("request IDs and generations must cover the batch")
        active = [i for i, target in enumerate(states) if target != pad]
        if not active or len(set(states[i] for i in active)) != len(active):
            raise ValueError("expected distinct active SGLang state destinations")
        if any(not isinstance(ids[i], str) or not ids[i] for i in active) or len(
            {ids[i] for i in active}
        ) != len(active):
            raise ValueError("expected one unique request ID per active row")
        aliases = [""] * batch
        for i in active:
            if not 0 <= states[i] < state.shape[0] or not 0 <= physical[i] < min(
                cache.shape[0], 2**32
            ):
                raise ValueError("SGLang state or cache row out of bounds")
            if not 0 <= _integer("generation", tags[i]) < 2**32:
                raise ValueError("expected u32 producer generations")
            aliases[i] = self._aliases.setdefault(ids[i], f"r{len(self._aliases)}")
        parents = fields.get("retrieve_parent_token")
        if parents is not None and tuple(parents.shape) != (batch, steps):
            raise ValueError("retrieve_parent_token must cover the live steps")
        events = sglang_verify_events(
            step=step,
            requests=aliases,
            generations=tags,
            state_batch_indices=states,
            intermediate_state_indices=physical,
            capacity=capacity,
            steps=steps,
            pad_slot_id=pad,
            retrieve_parent_token=None if parents is None else parents.tolist(),
        )
        # Only successful launches create verify records.
        result = self._update(*args, **kwargs)
        self._state, self._cache = state, cache
        self._batch = batch
        self._rows.clear()
        for i, event in zip(active, events, strict=True):
            self._emit(**event)
            self._rows[i] = _Draft(
                aliases[i], event["generation"], physical[i], states[i], steps
            )
        self._pending = set(active)
        return result

    @_observed
    def resolve(self, index: int, accepted: Any, *, step: int | None = None) -> None:
        """Record one local candidate path from the acceptance callback."""
        path = [_integer("accepted", n) for n in _list("accepted", accepted)]
        if any(not 0 <= n < 2**32 for n in path):
            raise ValueError("expected local unsigned candidate indices")
        self._resolve(index, path, step)

    def _resolve(self, index: int, path: list[int], step: int | None) -> None:
        draft = self._draft(index)
        self._emit(
            step=self._step if step is None else step,
            op="resolve",
            request=draft.request,
            row=draft.row,
            generation=draft.generation,
            accepted=path,
        )
        if not path:
            self._pending.discard(index)

    @_observed
    def resolve_eagle(
        self, accept_lens: Any, accept_index: Any, *, step: int | None = None
    ) -> None:
        """Consume EAGLE's lengths including the bonus and flat candidate indices."""
        lengths = _list("accept_lens", accept_lens)
        indices = _list("accept_index", accept_index)
        if not self._rows or len(lengths) != self._batch or len(indices) != self._batch:
            raise ValueError("EAGLE metadata must cover the verify batch")
        for i, raw in enumerate(indices):
            count = _integer("accept_lens", lengths[i])
            row = [_integer("accept_index", x) for x in _list("accept_index row", raw)]
            if not 0 <= count <= len(row) or any(n != -1 for n in row[count:]):
                raise ValueError("inconsistent EAGLE length or padding")
            if i not in self._rows and not count:
                continue
            live = self._draft(i).live
            local = [n - i * live for n in row[:count]]
            if any(not 0 <= n < live for n in local):
                raise ValueError("EAGLE candidate outside its verify row")
            self._resolve(i, local, step)

    @_observed
    def scatter(
        self,
        scatter: Callable[..., Any],
        dst: Any,
        src: Any,
        dst_indices_raw: Any,
        step_indices_raw: Any,
        src_indices_raw: Any = None,
        *,
        layer: int,
        step: int | None = None,
    ) -> Any:
        """Forward SGLang's fused_mamba_state_scatter_with_mask for one observed layer."""
        layer = _integer("layer", layer)
        _layout(dst, src)
        if (
            not self._rows
            or not 0 <= layer < min(dst.shape[0], src.shape[0])
            or not _same_view(self._state, dst[layer])
            or not _same_view(self._cache, src[layer])
        ):
            raise ValueError("scatter must use the verified state and cache layer")
        targets = _indices("dst_indices_raw", dst_indices_raw, self._batch)
        nodes = _indices("step_indices_raw", step_indices_raw, self._batch)
        sources = (
            list(range(self._batch))
            if src_indices_raw is None
            else _indices("src_indices_raw", src_indices_raw, self._batch)
        )
        producers = {draft.row: draft for draft in self._rows.values()}
        records = []
        for i, node in enumerate(nodes):
            if node < 0:
                continue
            draft = self._draft(i)
            producer = producers.get(sources[i])
            if targets[i] != draft.destination:
                raise ValueError("scatter destination differs from verify state")
            if producer is None or node >= producer.live:
                raise ValueError("unobserved scatter source")
            records.append(
                (
                    i,
                    draft,
                    producer.row * self._cache.shape[1] + node,
                    producer.generation,
                )
            )
        result = scatter(dst, src, dst_indices_raw, step_indices_raw, src_indices_raw)
        for i, target, slot, tag in records:
            self._copy_event(i, target, slot, tag, step)
        return result

    def _candidate(self, draft: _Draft, node: int, clone: bool) -> _Snapshot:
        node = _integer("node", node)
        if not 0 <= node < draft.live:
            raise ValueError("snapshot must name a candidate produced by this verify")
        tensor = self._cache[draft.row, node]
        return _Snapshot(
            self._pool,
            draft.generation,
            draft.row * self._cache.shape[1] + node,
            tensor.clone() if clone else tensor,
        )

    @_observed
    def snapshot(self, index: int, node: int) -> _Snapshot:
        """Capture the candidate and its actual producer before reusing a row."""
        return self._candidate(self._draft(index), node, True)

    @_observed
    def copy_(
        self, index: int, source: int | _Snapshot, *, step: int | None = None
    ) -> Any:
        """Perform the final copy from a local candidate or a retained snapshot."""
        draft = self._draft(index)
        snapshot = (
            source
            if isinstance(source, _Snapshot)
            else self._candidate(draft, source, False)
        )
        if snapshot.pool is not self._pool:
            raise ValueError("snapshot came from a different capture")
        result = self._state[draft.destination].copy_(snapshot.tensor)
        self._copy_event(index, draft, snapshot.slot, snapshot.generation, step)
        return result

    def _copy_event(
        self, index: int, draft: _Draft, slot: int, source: int, step: int | None
    ) -> None:
        self._emit(
            step=self._step if step is None else step,
            op="copy",
            request=draft.request,
            row=draft.row,
            generation=draft.generation,
            slot=slot,
            source_generation=source,
        )
        self._pending.discard(index)

    def _close_batch(self) -> None:
        if self._failed:
            raise RuntimeError("failed SGLang operation during capture")
        if self._state is None:
            raise RuntimeError("no SGLang verify calls captured")
        self._check_layout()
        if getattr(self._state, "is_cuda", False):
            import torch

            torch.cuda.current_stream(self._state.device).synchronize()


@contextmanager
def capture_sglang(
    update: Callable[..., Any],
    out: str | Path,
    *,
    coverage: str | Path | None = None,
    expect: str = "ok",
    antt: str | Path | None = None,
    rattle: str | Path | None = None,
    require_formal: bool = False,
) -> Iterator[SGLangCapture]:
    """Observe one Mamba pool and check its history against an optional plan."""
    if coverage is not None and not Path(coverage).is_file():
        raise ValueError("expected an existing external schedule")
    session = SGLangCapture(
        update, Path(out), None if coverage is None else Path(coverage)
    )
    with session._verification("speculation", expect, antt, rattle, require_formal):
        with session.trace.open("x", encoding="utf-8", newline="\n") as stream:
            session._file = stream
            try:
                yield session
                session._close_batch()
            finally:
                session._file = None
                session._aliases.clear()
                session._state = session._cache = None
