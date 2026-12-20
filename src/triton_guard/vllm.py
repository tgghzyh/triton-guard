"""Opt-in snapshots of an individual vLLM v1 runner's attention inputs."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from .layout import _integer


def _field(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name)
    except AttributeError:
        raise ValueError(f"unsupported vLLM interface, missing {name}") from None


def _pool(runner: Any) -> tuple[int, int]:
    if _field(runner, "pcp_manager") is not None or _field(runner, "dcp_size") != 1:
        raise ValueError("context parallelism is unsupported")
    config = _field(runner, "kv_cache_config")
    groups = _field(config, "kv_cache_groups")
    if len(groups) != 1:
        raise ValueError("expected one KV cache group")
    group = groups[0]
    if (
        _field(group, "host_resident")
        or not _field(group, "uses_slot_mapping")
        or _field(group, "sliding_window_reach")
        or _field(group, "manager_cls").__name__ != "FullAttentionManager"
    ):
        raise ValueError("expected a device-resident full attention group")
    size = _integer("block_size", _field(group, "block_size"))
    blocks = _integer("num_blocks", _field(config, "num_blocks"))
    if size <= 0 or blocks <= 0:
        raise ValueError("block_size and num_blocks must be positive")
    return size, blocks


def _vector(name: str, tensor: Any, count: int) -> list[int]:
    shape = _field(tensor, "shape")
    if len(shape) != 1 or shape[0] < count:
        raise ValueError(f"expected {name} to cover {count} entries")
    return [_integer(name, x) for x in tensor[:count].tolist()]


def capture_vllm_batch(
    runner: Any,
    input_batch: Any,
    prepared: tuple[Any, Any],
    *,
    step: int,
    emit: Callable[..., Any],
) -> Any:
    """Copy active metadata from prepare_attn's return value to emit.

    Call before vLLM reuses the source tensors. Host reads can synchronize
    the device. The callback receives original request IDs in memory.
    TraceWriter.capture replaces them with local aliases before writing.
    """
    step = _integer("step", step)
    if step < 0:
        raise ValueError("step must be nonnegative")
    size, blocks = _pool(runner)
    rows = _integer("num_reqs", _field(input_batch, "num_reqs"))
    tokens = _integer("num_tokens", _field(input_batch, "num_tokens"))
    ids = _field(input_batch, "req_ids")
    if rows <= 0 or tokens <= 0:
        raise ValueError("expected a nonempty attention batch")
    if (
        not isinstance(ids, (list, tuple))
        or len(ids) != rows
        or not all(isinstance(x, str) and x for x in ids)
        or len(set(ids)) != rows
    ):
        raise ValueError("expected one distinct request ID per active row")
    if _field(input_batch, "fast_prefill") is not None:
        raise ValueError("KV-sharing fast prefill is unsupported")
    if any(
        i < 0 for i in _vector("idx_mapping", _field(input_batch, "idx_mapping"), rows)
    ):
        raise ValueError("dummy requests are unsupported among the active rows")
    if not isinstance(prepared, tuple) or len(prepared) != 2:
        raise ValueError("expected the result of GPUModelRunner.prepare_attn")
    tables, mappings = prepared
    if not isinstance(tables, tuple) or len(tables) != 1:
        raise ValueError("expected one gathered block table")
    table = tables[0]
    shape = _field(table, "shape")
    if len(shape) != 2 or shape[0] < rows:
        raise ValueError("gathered block table does not cover the active rows")
    map_shape = _field(mappings, "shape")
    if len(map_shape) != 2 or map_shape[0] != 1 or map_shape[1] < tokens:
        raise ValueError("expected one slot mapping covering all live tokens")

    # The device query boundaries describe the actual batch after adaptive
    # verification. Host-side scheduled counts can be upper bounds.
    starts = _vector(
        "query_start_loc", _field(input_batch, "query_start_loc"), rows + 1
    )
    lengths = _vector("seq_lens", _field(input_batch, "seq_lens"), rows)
    positions = _vector("positions", _field(input_batch, "positions"), tokens)
    if starts[0] != 0 or starts[-1] != tokens:
        raise ValueError("query boundaries must span the live tokens")
    prefixes = []
    for row, end in enumerate(lengths):
        begin, stop = starts[row : row + 2]
        if not 0 <= begin < stop <= tokens or end < stop - begin:
            raise ValueError(f"invalid query boundaries or length for row {row}")
        prefix = end - (stop - begin)
        if positions[begin:stop] != list(range(prefix, end)):
            raise ValueError(f"expected a contiguous append for row {row}")
        prefixes.append(prefix)

    # prepare_attn already gathers in batch order. Do not apply idx_mapping
    # a second time or export inactive table columns and graph padding.
    widths = [(end + size - 1) // size for end in lengths]
    gathered = table[:rows, : max(widths)].tolist()
    pages = [
        [_integer("block ID", value) for value in values[:width]]
        for values, width in zip(gathered, widths, strict=True)
    ]
    if any(0 in page for page in pages):
        raise ValueError("active null blocks are unsupported in full attention")
    return emit(
        step=step,
        request_ids=list(ids),
        block_table=pages,
        lengths=lengths,
        prefix_lengths=prefixes,
        block_size=size,
        num_blocks=blocks,
        slot_mapping=_vector("slot_mapping", mappings[0], tokens),
    )


@contextmanager
def capture_vllm(
    runner: Any, emit: Callable[..., Any], *, start_step: int = 0
) -> Iterator[None]:
    """Observe real prepare_attn calls on one initialized, single-threaded runner.

    Step numbers count calls to this runner. No class or module state is
    modified. Capture errors propagate to the caller.
    """
    _pool(runner)
    step = _integer("start_step", start_step)
    if step < 0:
        raise ValueError("start_step must be nonnegative")
    original = _field(runner, "prepare_attn")
    if not callable(original) or not callable(emit):
        raise TypeError("prepare_attn and emit must be callable")
    if getattr(original, "_triton_guard_active", False) is True:
        raise ValueError("this runner already has a capture context")
    local = "prepare_attn" in vars(runner)

    def prepare_attn(input_batch: Any) -> Any:
        nonlocal step
        prepared = original(input_batch)
        capture_vllm_batch(runner, input_batch, prepared, step=step, emit=emit)
        step += 1
        return prepared

    prepare_attn._triton_guard_active = True  # type: ignore[attr-defined]
    runner.prepare_attn = prepare_attn
    try:
        yield
    finally:
        if runner.prepare_attn is prepare_attn:
            if local:
                runner.prepare_attn = original
            else:
                del runner.prepare_attn
