"""Dependency-free exercising of the CPU scheduler and Mamba callback contracts."""

import inspect
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from triton_guard.capture import capture_sglang, capture_vllm_history
from triton_guard.trace import read_events
from triton_guard.vllm import capture_vllm, capture_vllm_llm

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "examples" / "plans" / "sglang.jsonl"


class Array:
    """Minimal tensor view for host-only recording tests."""

    def __init__(self, data):
        self.data = data
        self.shape = (len(data),)
        if data and isinstance(data[0], list):
            self.shape += (len(data[0]),)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            rows, cols = index
            return Array([row[cols] for row in self.data[rows]])
        result = self.data[index]
        return Array(result) if isinstance(result, list) else result

    def tolist(self):
        return self.data

    def is_contiguous(self):
        return True


class FullAttentionManager:
    pass


class Runner:
    def __init__(self):
        self.pcp_manager, self.dcp_size = None, 1
        self.kv_cache_config = NS(
            num_blocks=8,
            kv_cache_groups=[
                NS(
                    block_size=4,
                    manager_cls=FullAttentionManager,
                    host_resident=False,
                    uses_slot_mapping=True,
                    sliding_window_reach=0,
                )
            ],
        )
        self.req_states = NS(req_id_to_index={"secret-A": 0, "secret-B": 1})
        self.model_config = NS(enforce_eager=True)
        self.parallel_config = NS(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        )
        self.missing = self.swap = self.stale = self.corrupt = False

    def execute_model(self, scheduler_output, dummy_run=False):
        if not scheduler_output.num_scheduled_tokens:
            return None
        ids = list(scheduler_output.num_scheduled_tokens)
        if scheduler_output.scheduled_new_reqs:
            ids.reverse()
        batch = self.prepare_inputs(scheduler_output, NS(req_ids=ids))
        if self.missing:
            return None
        return self.prepare_attn(batch)

    def prepare_inputs(self, scheduler_output, batch_req_state):
        ids = batch_req_state.req_ids.copy()
        if self.swap:
            ids.reverse()
        previous = 0 if scheduler_output.scheduled_new_reqs else 1
        if self.corrupt:
            previous += 1
        return NS(
            req_ids=ids,
            num_reqs=2,
            num_tokens=2,
            fast_prefill=None,
            idx_mapping=Array([self.req_states.req_id_to_index[r] for r in ids]),
            positions=Array([previous] * 2),
            query_start_loc=Array([0, 1, 2]),
            seq_lens=Array([previous + 1] * 2),
        )

    def prepare_attn(self, input_batch):
        blocks = [1 + x for x in input_batch.idx_mapping.tolist()]
        targets = [4 * x + input_batch.positions[0] for x in blocks]
        if self.stale:
            targets[0] += 1
        return (Array([[b] for b in blocks]),), Array([targets])


def schedule(first):
    ids = ["secret-A", "secret-B"]
    return NS(
        scheduled_spec_decode_tokens={},
        num_scheduled_tokens=dict.fromkeys(ids, 1),
        total_num_scheduled_tokens=2,
        scheduled_new_reqs=[NS(req_id=i, num_computed_tokens=0) for i in ids]
        if first
        else [],
        scheduled_cached_reqs=NS(
            req_ids=[] if first else ids, num_computed_tokens=[] if first else [1, 1]
        ),
    )


class VLLMCaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "case"
        self.runner = Runner()
        worker = NS(model_runner=self.runner)
        self.llm = NS(llm_engine=NS(model_executor=NS(driver_worker=NS(worker=worker))))

    def assert_detached(self):
        self.assertTrue(
            {"prepare_inputs", "prepare_attn", "execute_model"}.isdisjoint(
                vars(self.runner)
            )
        )

    def generate(self):
        self.runner.execute_model(schedule(True))
        self.runner.execute_model(scheduler_output=schedule(False))

    def test_plans_before_gather_and_proof_after_restore(self):
        with capture_vllm_history(self.llm, self.out) as capture:
            self.runner.execute_model(schedule(True))
            self.assertEqual(len(list(read_events(capture.coverage))), 1)
            self.runner.execute_model(scheduler_output=schedule(False))
            with self.assertRaises(RuntimeError):
                _ = capture.report
        self.assert_detached()
        self.assertTrue(capture.report.ok)
        self.assertFalse(capture.report.full_check)
        self.assertTrue(capture.report.report.coverage_sha256)
        self.assertEqual(capture.report.report.events, 2)
        self.assertEqual(
            [e["requests"] for e in read_events(capture.coverage)],
            [["r0", "r1"], ["r1", "r0"]],
        )
        self.assertEqual(
            [e["slot_mapping"] for e in read_events(capture.trace)], [[8, 4], [5, 9]]
        )
        for path in (capture.trace, capture.coverage, capture.proof / "manifest.json"):
            self.assertNotIn("secret-", path.read_text())
        with (
            self.assertRaises(FileExistsError),
            capture_vllm_history(self.llm, self.out),
        ):
            self.fail("overwrote a previous recording")

    def test_bad_worker_plans_do_not_certify(self):
        for flag, message in [
            ("missing", "missing matching"),
            ("swap", "CPU request order"),
            ("stale", "SLOT"),
            ("corrupt", "differs from scheduler"),
        ]:
            with self.subTest(flag=flag), patch.object(self.runner, flag, True):
                out = self.out.with_name(flag)
                with (
                    self.assertRaisesRegex((RuntimeError, ValueError), message),
                    capture_vllm_history(self.llm, out),
                ):
                    self.generate()
                self.assert_detached()
                self.assertFalse((out / "proof").exists())

    def test_no_recovery_from_caught_error(self):
        with (
            self.assertRaisesRegex(RuntimeError, "incomplete"),
            capture_vllm_history(self.llm, self.out),
        ):
            self.generate()
            bad = schedule(False)
            bad.scheduled_spec_decode_tokens = {"secret-A": [0]}
            with self.assertRaisesRegex(ValueError, "speculative"):
                self.runner.execute_model(bad)
        self.assert_detached()
        self.assertFalse((self.out / "proof").exists())

    def test_offline_trace_refuses_a_swallowed_batch_error(self):
        with (
            self.assertRaisesRegex(RuntimeError, "incomplete"),
            capture_vllm_llm(self.llm, self.out),
        ):
            self.runner.execute_model(schedule(True))
            with self.assertRaisesRegex(ValueError, "num_reqs"):
                self.runner.prepare_attn(
                    NS(idx_mapping=Array([0]), positions=Array([1]))
                )
            with self.assertRaisesRegex(RuntimeError, "previously failed"):
                self.runner.execute_model(schedule(False))
        self.assert_detached()
        self.assertEqual(len(list(read_events(self.out))), 1)

    def test_batch_emitter_cannot_swallow_a_reentrant_call(self):
        def emit(**fields):
            with self.assertRaisesRegex(RuntimeError, "overlapping"):
                self.runner.prepare_attn(NS())

        with (
            self.assertRaisesRegex(RuntimeError, "nested"),
            capture_vllm(self.runner, emit),
        ):
            self.runner.execute_model(schedule(True))
        self.assert_detached()

    def test_swallowed_callbacks_are_sticky_even_after_a_complete_batch(self):
        run = self.runner.execute_model

        def execute_model(scheduler_output):
            result = run(scheduler_output)
            with self.assertRaises(_error):
                _call()
            return result

        for i, (_call, _error) in enumerate(
            (
                (lambda: self.runner.prepare_attn(NS()), RuntimeError),
                (lambda: self.runner.prepare_inputs(), TypeError),
                (lambda: self.runner.execute_model(schedule(False)), RuntimeError),
            )
        ):
            path = self.out.with_name(str(i))
            with (
                self.subTest(i=i),
                patch.object(self.runner, "execute_model", execute_model),
                self.assertRaisesRegex(RuntimeError, "nested vLLM callback"),
                capture_vllm_history(self.llm, path),
            ):
                self.runner.execute_model(schedule(True))
            self.assert_detached()
            self.assertFalse((path / "proof").exists())

    def test_failure_inside_batch_extraction_cannot_be_retried(self):
        def execute_model(scheduler_output):
            ids = list(scheduler_output.num_scheduled_tokens)
            batch = self.runner.prepare_inputs(scheduler_output, NS(req_ids=ids))
            batch.idx_mapping = Array([0, 0])
            with self.assertRaisesRegex(ValueError, "duplicate active state index"):
                self.runner.prepare_attn(batch)
            batch.idx_mapping = Array([0, 1])
            with self.assertRaisesRegex(RuntimeError, "previous vLLM callback"):
                self.runner.prepare_attn(batch)

        with (
            patch.object(self.runner, "execute_model", execute_model),
            self.assertRaisesRegex(RuntimeError, "incomplete"),
            capture_vllm_history(self.llm, self.out),
        ):
            with self.assertRaisesRegex(RuntimeError, "missing matching"):
                self.runner.execute_model(schedule(True))
        self.assert_detached()
        self.assertFalse((self.out / "proof").exists())

    def test_attention_must_consume_the_prepared_object(self):
        def execute_model(scheduler_output):
            ids = list(scheduler_output.num_scheduled_tokens)
            batch = self.runner.prepare_inputs(scheduler_output, NS(req_ids=ids))
            return self.runner.prepare_attn(NS(**vars(batch)))

        with (
            patch.object(self.runner, "execute_model", execute_model),
            self.assertRaisesRegex(RuntimeError, "different prepared batch"),
            capture_vllm_history(self.llm, self.out),
        ):
            self.runner.execute_model(schedule(True))
        self.assert_detached()
        self.assertFalse((self.out / "proof").exists())

    def test_new_request_reusing_an_alias_does_not_extend_a_previous_request(self):
        with (
            self.assertRaisesRegex(ValueError, "reused"),
            capture_vllm_history(self.llm, self.out),
        ):
            self.runner.execute_model(schedule(True))
            self.runner.execute_model(schedule(True))
        self.assert_detached()
        self.assertFalse((self.out / "proof").exists())

    def test_schedule_rejects_inconsistent_counts_and_duplicates(self):
        for i, attr in enumerate(
            (
                dict(total_num_scheduled_tokens=1),
                dict(
                    scheduled_cached_reqs=NS(
                        req_ids=["secret-A"], num_computed_tokens=[0]
                    )
                ),
                dict(num_scheduled_tokens={"secret-A": 1}),
            )
        ):
            bad = schedule(True)
            vars(bad).update(attr)
            with (
                self.subTest(attr=attr),
                self.assertRaises(ValueError),
                capture_vllm_history(self.llm, self.out.with_name(str(i))),
            ):
                self.runner.execute_model(bad)
            self.assert_detached()

    def test_empty_nested_and_generation_errors(self):
        with (
            self.assertRaisesRegex(RuntimeError, "no scheduled"),
            capture_vllm_history(self.llm, self.out),
        ):
            pass
        with (
            self.assertRaisesRegex(RuntimeError, "generation aborted"),
            capture_vllm_history(self.llm, self.out.with_name("outer")),
        ):
            with (
                self.assertRaisesRegex(ValueError, "already"),
                capture_vllm_history(self.llm, self.out.with_name("inner")),
            ):
                self.fail("nested hooks")
            raise RuntimeError("generation aborted")
        self.assert_detached()

    def test_tool_selection(self):
        with (
            self.assertRaisesRegex(ValueError, "both"),
            capture_vllm_history(self.llm, self.out, antt="a"),
        ):
            self.fail()
        pair = NS(antt=Path("antt"), rattle=Path("rattle"))
        explicit_antt = Path(__file__).resolve()
        explicit_rattle = PLAN
        for explicit in (True, False):
            options = (
                dict(antt=explicit_antt, rattle=explicit_rattle) if explicit else {}
            )
            with (
                patch(
                    "triton_guard.verification.verified_tools",
                    return_value=nullcontext(pair),
                ) as discover,
                patch("triton_guard._capture.check_proof") as check,
                patch(
                    "triton_guard._capture.prove_trace",
                    return_value=check.return_value.report,
                ),
                capture_vllm_history(
                    self.llm,
                    self.out.with_name(str(explicit)),
                    require_formal=True,
                    **options,
                ),
            ):
                self.generate()
            self.assertEqual(discover.call_count, int(not explicit))
            self.assertTrue(check.call_args.kwargs["require_formal"])
            self.assertEqual(
                check.call_args.kwargs["antt"], explicit_antt if explicit else pair.antt
            )
            self.assertEqual(
                check.call_args.kwargs["rattle"],
                explicit_rattle if explicit else pair.rattle,
            )


class Value:
    def __init__(self, value):
        self.value = value

    def clone(self):
        return Value(self.value)

    def copy_(self, source):
        self.value = source.value
        return self


class Pool:
    def __init__(self, shape):
        self.shape = shape
        self.cells = {}
        self.device = "cpu"
        self.start = 4096 if len(shape) == 4 else 65536
        self.contiguous = True

    def __getitem__(self, index):
        return self.cells.setdefault(index, Value(0))

    def is_contiguous(self):
        return self.contiguous

    def data_ptr(self):
        return self.start

    def element_size(self):
        return 4


class Layers(Pool):
    def __init__(self, pool):
        super().__init__((1, *pool.shape))
        self.start = pool.start
        self.cells[0] = pool


def update(
    state,
    x,
    *,
    state_batch_indices,
    intermediate_states_buffer,
    intermediate_state_indices=None,
    retrieve_parent_token=None,
    pad_slot_id=-1,
    cache_steps=4,
    disable_state_update=True,
):
    for index, target in enumerate(state_batch_indices.tolist()):
        if target == pad_slot_id:
            continue
        row = (
            target
            if intermediate_state_indices is None
            else intermediate_state_indices[index]
        )
        for node in range(x.shape[1]):
            intermediate_states_buffer[row, node].value = x.marker + node
    return x


class SGLangCaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "case"
        self.state = Pool((3, 1, 4, 4))
        self.cache = Pool((3, 8, 1, 4, 4))

    def verify(self, capture, tag=8, **overrides):
        x = NS(shape=(1, 4, 1, 4), marker=tag * 10)
        options = dict(
            state_batch_indices=Array([0]),
            intermediate_state_indices=Array([1]),
            intermediate_states_buffer=self.cache,
            retrieve_parent_token=Array([[-1, 0, 0, 2]]),
            step=tag - 3,
            request_ids=["private"],
            generations=[tag],
        )
        options.update(overrides)
        return capture.verify(self.state, x, **options)

    def test_two_generations_and_real_snapshot_selection(self):
        for source, kind in [(7, "stale_source"), (8, "ok")]:
            with capture_sglang(
                update, self.out.with_name(str(source)), coverage=PLAN, expect=kind
            ) as capture:
                self.assertEqual(self.verify(capture, 7).marker, 70)
                snapshot = capture.snapshot(0, 2)
                capture.resolve(0, [])
                self.verify(capture)
                capture.resolve_eagle(Array([2]), Array([[0, 2, -1, -1]]))
                capture.copy_(0, snapshot if source == 7 else 2)
            self.assertTrue(capture.report.ok)
            self.assertEqual(capture.report.report.kind, kind)
            self.assertEqual(self.state[0].value, source * 10 + 2)
            name = "rollback" if source == 7 else "speculation-model"
            self.assertEqual(
                list(read_events(capture.trace)),
                list(read_events(ROOT / f"examples/{name}.jsonl")),
            )
            self.assertNotIn("private", capture.trace.read_text())
            with self.assertRaises(RuntimeError):
                capture.snapshot(0, 2)

    def test_eagle_uses_live_stride_and_scatter_uses_physical_capacity(self):
        def scatter(dst, src, targets, nodes, rows):
            for i, node in enumerate(nodes.tolist()):
                if node >= 0:
                    dst[0][targets[i]].copy_(src[0][rows[i], node])
            return "launched"

        with capture_sglang(update, self.out) as capture:
            capture.verify(
                self.state,
                NS(shape=(3, 4, 1, 4), marker=40),
                step=0,
                state_batch_indices=Array([1, -1, 0]),
                intermediate_state_indices=Array([2, -1, 1]),
                intermediate_states_buffer=self.cache,
                request_ids=["left", "pad", "right"],
                generations=[11, 0, 12],
            )
            capture.resolve_eagle(
                Array([2, 0, 3]), Array([[0, 1, -1], [-1, -1, -1], [8, 9, 10]])
            )
            result = capture.scatter(
                scatter,
                Layers(self.state),
                Layers(self.cache),
                Array([1, -1, 0]),
                Array([1, -1, 2]),
                Array([2, -1, 1]),
                layer=0,
            )
        self.assertEqual(result, "launched")
        rows = list(read_events(capture.trace))
        self.assertEqual([r["request"] for r in rows], ["r0", "r1"] * 3)
        self.assertEqual([r["accepted"] for r in rows[2:4]], [[0, 1], [0, 1, 2]])
        self.assertEqual([r["slot"] for r in rows[4:]], [17, 10])
        self.assertEqual([r["source_generation"] for r in rows[4:]], [11, 12])
        self.assertEqual([self.state[1].value, self.state[0].value], [41, 42])

    def test_invalid_or_missing_metadata(self):
        for i, updates in enumerate(
            (
                dict(disable_state_update=False),
                dict(cache_steps=3),
                dict(state_batch_indices=Array([-1])),
                dict(state_batch_indices=Array([3])),
                dict(intermediate_state_indices=Array([3])),
                dict(retrieve_parent_token=Array([[-1, 0, 2, 2]])),
                dict(generations=[True]),
            )
        ):
            with (
                self.subTest(case=i),
                self.assertRaises((TypeError, ValueError)),
                capture_sglang(update, self.out.with_name(str(i))) as capture,
            ):
                self.verify(capture, **updates)
        with (
            self.assertRaisesRegex(ValueError, "incomplete"),
            capture_sglang(update, self.out) as capture,
        ):
            self.verify(capture)
            capture.resolve(0, [0, 2])
        self.assertFalse((self.out / "proof").exists())

    def test_eagle_padding_and_scatter_cannot_hide_misaligned_rows(self):
        for i, (count, path) in enumerate(((1, [0, 2]), (1, [4, -1]), (3, [0, 2]))):
            with (
                self.subTest(count=count, path=path),
                self.assertRaisesRegex(ValueError, "EAGLE"),
                capture_sglang(update, self.out.with_name(f"eagle{i}")) as capture,
            ):
                self.verify(capture)
                capture.resolve_eagle([count], [path])

        def unexpected(*args):
            self.fail("invalid scatter was forwarded")

        for i, (dst, node, src) in enumerate(((2, 2, 1), (0, 4, 1), (0, 2, 2))):
            with (
                self.subTest(dst=dst, node=node, src=src),
                self.assertRaisesRegex(ValueError, "scatter"),
                capture_sglang(update, self.out.with_name(f"scatter{i}")) as capture,
            ):
                self.verify(capture)
                capture.resolve(0, [0, 2])
                capture.scatter(
                    unexpected,
                    Layers(self.state),
                    Layers(self.cache),
                    Array([dst]),
                    Array([node]),
                    Array([src]),
                    layer=0,
                )

    def test_caught_sglang_error_does_not_export_a_partial_proof(self):
        with (
            self.assertRaisesRegex(RuntimeError, "failed"),
            capture_sglang(update, self.out) as capture,
        ):
            self.verify(capture)
            capture.resolve(0, [])
            with self.assertRaisesRegex(ValueError, "candidate"):
                capture.snapshot(0, 4)
        self.assertFalse(capture.proof.exists())

    def test_no_forward_for_aliasing_or_unknown_storage(self):
        for i, (pool, field, value, error) in enumerate(
            (
                (self.state, "contiguous", False, "contiguous"),
                (self.state, "data_ptr", None, "byte range"),
                (self.cache, "start", self.state.start + 4, "overlap"),
                (self.cache, "start", self.state.start - 4, "overlap"),
                (self.cache, "device", None, "device"),
            )
        ):
            path = self.out.with_name(str(i))
            with (
                self.subTest(field=field, value=value),
                patch.object(pool, field, value),
                self.assertRaisesRegex(ValueError, error),
                capture_sglang(update, path) as capture,
            ):
                self.verify(capture)
            self.assertFalse(self.cache.cells)
            self.assertFalse(capture.proof.exists())

        self.cache.start = self.state.start + 3 * 1 * 4 * 4 * 4
        with capture_sglang(update, self.out) as capture:
            self.verify(capture)
            capture.resolve(0, [])
        self.assertTrue(capture.report.ok)

    def test_storage_change_rejected_before_copy_and_at_exit(self):
        for i, close in enumerate((False, True)):
            with (
                self.subTest(close=close),
                self.assertRaisesRegex(ValueError, "storage changed"),
                capture_sglang(update, self.out.with_name(str(i))) as capture,
            ):
                self.verify(capture)
                capture.resolve(0, [] if close else [0])
                self.state.start += 4
                if not close:
                    capture.copy_(0, 0)
            self.assertFalse(self.state.cells)
            self.assertFalse(capture.proof.exists())

    def test_scatter_rejects_overlap_outside_observed_layer(self):
        def unexpected(*args):
            self.fail("invalid stacked storage was forwarded")

        # Layer zero is disjoint. Layer one of dst aliases the start of src.
        self.cache.start = self.state.start + 3 * 1 * 4 * 4 * 4
        dst, src = Layers(self.state), Layers(self.cache)
        dst.shape, src.shape = (2, *self.state.shape), (2, *self.cache.shape)
        with (
            self.assertRaisesRegex(ValueError, "overlap"),
            capture_sglang(update, self.out) as capture,
        ):
            self.verify(capture)
            capture.resolve(0, [0, 2])
            capture.scatter(
                unexpected, dst, src, Array([0]), Array([2]), Array([1]), layer=0
            )
        self.assertFalse(capture.proof.exists())

    def test_reentrant_callback_errors_fail_even_if_swallowed_by_update(self):
        def nested(*args, **kwargs):
            with self.assertRaisesRegex(RuntimeError, "overlapping"):
                capture.snapshot(0, 0)
            return update(*args, **kwargs)

        nested.__signature__ = inspect.signature(update)
        with (
            self.assertRaisesRegex(RuntimeError, "nested SGLang"),
            capture_sglang(nested, self.out) as capture,
        ):
            self.verify(capture)
        self.assertFalse(capture.proof.exists())

    def test_swallowed_argument_error_invalidates_sglang_observations(self):
        with (
            self.assertRaisesRegex(RuntimeError, "failed"),
            capture_sglang(update, self.out) as capture,
        ):
            self.verify(capture)
            capture.resolve(0, [])
            with self.assertRaises(TypeError):
                capture.verify()
        self.assertFalse(capture.proof.exists())

    def test_dropped_batch_and_failed_kernel(self):
        def abort(*args, **kwargs):
            raise RuntimeError("kernel aborted")

        abort.__signature__ = inspect.signature(update)
        with (
            self.assertRaisesRegex(RuntimeError, "kernel aborted"),
            capture_sglang(abort, self.out) as capture,
        ):
            self.verify(capture)
        self.assertEqual((self.out / "trace.jsonl").read_bytes(), b"")
        with (
            self.assertRaisesRegex(RuntimeError, "unfinished"),
            capture_sglang(update, self.out.with_name("pending")) as capture,
        ):
            self.verify(capture)
            self.verify(capture, 9)

    def test_cross_pool_snapshots_and_wrong_branch(self):
        with capture_sglang(update, self.out) as first:
            self.verify(first)
            saved = first.snapshot(0, 2)
            first.resolve(0, [])
        with (
            self.assertRaisesRegex(ValueError, "different capture"),
            capture_sglang(update, self.out.with_name("other")) as second,
        ):
            self.verify(second)
            second.resolve(0, [0, 2])
            second.copy_(0, saved)
        with capture_sglang(
            update, self.out.with_name("bad"), expect="rolled_back"
        ) as third:
            self.verify(third)
            third.resolve(0, [0, 2])
            third.copy_(0, 1)
        self.assertEqual(third.report.report.kind, "rolled_back")
        self.assertEqual(self.state[0].value, 81)
