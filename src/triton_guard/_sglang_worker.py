"""SGLang worker hooks, installed only inside the dedicated scheduler process."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from importlib import import_module
from pathlib import Path
from typing import Any

from .layout import _integer
from .sglang_service import CAPACITY, LAYERS, OUTPUTS, _encode, _match, service_capacity
from .trace import read_events

_Args = dict[str, Any]
_Call = Callable[[], Any]


def _vector(data: Any) -> list[int]:
    values = data.tolist() if hasattr(data, "tolist") else list(data)
    if not isinstance(values, list) or len(values) > CAPACITY:
        raise ValueError("expected a short SGLang vector")
    return [_integer("index", n) for n in values]


def _mode(batch: Any) -> str:
    mode = batch.forward_mode.name
    if mode not in {"EXTEND", "DECODE"}:
        raise ValueError("expected separate eager SGLang prefill and decode")
    return str(mode)


class _Observer:
    def __init__(self, root: Path, *, reuse: bool = False):
        self.root = root
        self.capacity = service_capacity(reuse)
        self.requests = list(read_events(root / "requests.jsonl"))
        self.started = False
        self.failed = False
        self.step = 0
        self.allocator: Any = None
        self.pool: Any = None
        self.table: Any = None
        self.current: _Args | None = None
        self.writing = False
        self.log = root / "worker.jsonl"
        self.log.touch(exist_ok=False)

    def _emit(self, record: _Args) -> None:
        if self.failed:
            raise RuntimeError("a nested SGLang observation failed")
        with self.log.open("ab") as stream:
            stream.write(_encode(record))

    @contextmanager
    def hook(
        self, owner: type, name: str, handler: Callable[[Any, _Args, _Call], Any]
    ) -> Iterator[None]:
        original = getattr(owner, name)
        signature = inspect.signature(original)
        local = name in vars(owner)

        @wraps(original)
        def observe(obj: Any, *args: Any, **kwargs: Any) -> Any:
            if not self.started:
                self.started = (self.root / "armed").is_file()
                if not self.started:
                    return original(obj, *args, **kwargs)
            if self.failed:
                raise RuntimeError("previous SGLang worker callback failed")
            try:
                bound = signature.bind(obj, *args, **kwargs)
                bound.apply_defaults()
                result = handler(
                    obj, bound.arguments, lambda: original(obj, *args, **kwargs)
                )
                if self.failed:
                    raise RuntimeError("a nested SGLang observation failed")
                return result
            except BaseException:
                self.failed = True
                (self.root / "failed").touch()
                raise

        setattr(owner, name, observe)
        try:
            yield
        finally:
            if getattr(owner, name, None) is observe:
                if local:
                    setattr(owner, name, original)
                else:
                    delattr(owner, name)
            else:
                (self.root / "failed").touch()

    def _available(self, allocator: Any) -> int:
        if self.allocator is None:
            self.allocator = allocator
        if (
            allocator is not self.allocator
            or allocator.size != self.capacity
            or allocator.page_size != 1
            or self.current is not None
        ):
            raise ValueError("unsupported SGLang allocation or pool change")
        return _integer("available_size", allocator.available_size())

    def alloc(self, allocator: Any, args: _Args, call: _Call) -> Any:
        before = self._available(allocator)
        result = call()
        after = self._available(allocator)
        if result is None or before - after != _integer("need_size", args["need_size"]):
            raise ValueError("failed SGLang allocation")
        slots = _vector(result)
        if len(slots) != before - after:
            raise ValueError("inconsistent SGLang allocation count")
        self._emit(dict(op="alloc", slots=slots, before=before, after=after))
        return result

    def free(self, allocator: Any, args: _Args, call: _Call) -> Any:
        before = self._available(allocator)
        slots = _vector(args["free_index"])
        result = call()
        after = self._available(allocator)
        # free_group_end resubmits the concatenated tensor. Only that call
        # transfers ownership back to the allocator's available set.
        if (
            slots
            and after == before
            and getattr(allocator, "free_group", None) is not None
        ):
            return result
        if after - before != len(slots):
            raise ValueError("inconsistent SGLang release count")
        if slots:
            self._emit(dict(op="release", slots=slots, before=before, after=after))
        return result

    def schedule(self, scheduler: Any, args: _Args, call: _Call) -> Any:
        batch = args["batch"]
        if self.current is not None or scheduler.enable_overlap or len(batch.reqs) != 1:
            raise ValueError("expected exactly one eager request")
        req = batch.reqs[0]
        number, n = divmod(self.step, OUTPUTS)
        expected = self.requests[number]
        _match(req.rid, expected["rid"], "worker request ID")
        _match(list(req.origin_input_ids), expected["input_ids"], "worker prompt")
        _match(len(req.output_ids), n, "scheduler decode index")
        index = _integer("request row", getattr(req, "kv", req).req_pool_idx)
        self.current = dict(
            op="forward",
            rid=req.rid,
            step=self.step,
            mode=_mode(batch),
            row=index,
            host=_vector(batch.seq_lens_cpu),
            stores=[],
        )
        try:
            result = call()
            if (
                getattr(result, "can_run_cuda_graph", False)
                or "table" not in self.current
            ):
                raise RuntimeError("missing eager SGLang forward")
            self.current["sample"] = _vector(result.next_token_ids)
            self._emit(self.current)
            self.step += 1
            return result
        finally:
            self.current = None

    def forward(self, runner: Any, args: _Args, call: _Call) -> Any:
        event = self.current
        if (
            event is None
            or "table" in event
            or runner.token_to_kv_pool_allocator is not self.allocator
        ):
            raise RuntimeError("unmatched SGLang model forward")
        batch = args["forward_batch"]
        _match(_mode(batch), event["mode"], "forward mode")
        index = _vector(batch.req_pool_indices)
        length = _vector(batch.seq_lens)
        _match(index, [event["row"]], "request row")
        _match(length, event["host"], "worker sequence length")
        if len(length) != 1 or not 0 < length[0] <= self.capacity:
            raise ValueError("unsupported SGLang sequence length")
        if self.pool is None:
            self.pool = runner.token_to_kv_pool
            self.table = runner.req_to_token_pool
        if (
            runner.token_to_kv_pool is not self.pool
            or self.pool.page_size != 1
            or self.pool.size != self.capacity
            or self.pool.layer_num != LAYERS
            or runner.req_to_token_pool is not self.table
            or index[0] < 0
        ):
            raise ValueError("expected one fixed full-attention SGLang pool")
        event.update(
            index=index,
            length=length,
            inputs=_vector(batch.input_ids),
            position=_vector(batch.positions),
            table=_vector(self.table.req_to_token[index[0], : length[0]]),
            out=_vector(batch.out_cache_loc),
        )
        self.writing = True
        try:
            result = call()
        finally:
            self.writing = False
        if getattr(result, "can_run_graph", False) or len(event["stores"]) != LAYERS:
            raise RuntimeError("incomplete SGLang layer writes")
        return result

    def store(self, pool: Any, args: _Args, call: _Call) -> Any:
        event = self.current
        if (
            not self.writing
            or pool is not self.pool
            or event is None
            or args.get("dcp_kv_mask") is not None
        ):
            raise RuntimeError("unexpected or masked SGLang KV write")
        loc = args.get("loc_info", args.get("loc"))
        if getattr(loc, "window_locs", None):
            raise ValueError("windowed KV writes are unsupported")
        slots = _vector(getattr(loc, "loc", loc))
        layer = args.get("layer_id_override")
        if layer is None:
            layer = args["layer"].layer_id
        _match(layer, len(event["stores"]), "layer order")
        _match(slots, event["out"], "layer locations")
        for name in ("cache_k", "cache_v"):
            if args[name].shape[0] != len(slots):
                raise ValueError("SGLang K/V token count mismatch")
        result = call()
        event["stores"].append([layer, slots])
        return result


@contextmanager
def _instrument(
    root: Path,
    scheduler: type,
    runner: type,
    allocator: type,
    pool: type,
    *,
    reuse: bool = False,
) -> Iterator[None]:
    observer = _Observer(root, reuse=reuse)
    with ExitStack() as hooks:
        for owner, name, handler in (
            (scheduler, "run_batch", observer.schedule),
            (runner, "forward", observer.forward),
            (allocator, "alloc", observer.alloc),
            (allocator, "free", observer.free),
            (pool, "set_kv_buffer", observer.store),
        ):
            hooks.enter_context(observer.hook(owner, name, handler))
        yield


def run_scheduler(*args: Any, capture: str, reuse: bool = False, **kwargs: Any) -> Any:
    """Picklable target for launch_server's run_scheduler_process_func."""
    scheduler = import_module("sglang.srt.managers.scheduler")
    with _instrument(
        Path(capture),
        scheduler.Scheduler,
        import_module("sglang.srt.model_executor.model_runner").ModelRunner,
        import_module("sglang.srt.mem_cache.allocator").TokenToKVPoolAllocator,
        import_module("sglang.srt.mem_cache.memory_pool").MHATokenToKVPool,
        reuse=reuse,
    ):
        return scheduler.run_scheduler_process(*args, **kwargs)
