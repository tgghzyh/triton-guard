"""Exercise offline engine stepping and timing with deterministic CPU fixtures."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
fixture = load(HERE / "test_vllm.py")
examples = HERE.parent / "examples"
with patch.dict(sys.modules, {"vllm_generate": load(examples / "vllm_generate.py")}):
    example = load(examples / "vllm_profile.py")


def output(key, tokens, finished=False):
    return SimpleNamespace(
        request_id=key,
        outputs=[SimpleNamespace(token_ids=tokens)],
        finished=finished,
    )


class TestStepTimes(unittest.TestCase):
    def stream(self, events, times=None):
        engine = MagicMock()
        engine.has_unfinished_requests.side_effect = (
            [False] + [True] * len(events) + [False]
        )
        engine.step.side_effect = events
        kwargs = {} if times is None else {"clock": iter(times).__next__}
        return example.stream(engine, ["a", "b"], object(), **kwargs)

    def test_distinct_arrivals_and_shared_delivery_clock(self):
        events = [
            [],
            [output("r1", [])],
            [output("r1", [7])],
            [output("r1", [7, 8], True), output("r0", [3])],
            [output("r0", [3, 4], True)],
        ]
        with patch.object(example, "NEW_TOKENS", 2):
            tokens, stamps = self.stream(events, [10, 12, 17, 20, 25, 36, 49])
        self.assertEqual(tokens, {"r0": [3, 4], "r1": [7, 8]})
        self.assertEqual(stamps, {"r0": [10, 36, 49], "r1": [12, 25, 36]})

    def test_unsupported_outputs_rejected(self):
        for events in [
            [[output("r0", [1, 2])]],
            [[output("r0", [1])], [output("r0", [3, 4])]],
            [[output("r0", [1])], [output("r0", [2])]],
            [[output("r0", [1]), output("r0", [1, 2])]],
            [[output("r0", [1], True)]],
            [[output("other", [1])]],
            [[SimpleNamespace(request_id="r0", outputs=[])]],
        ]:
            with self.subTest(events=events), self.assertRaises(RuntimeError):
                self.stream(events)

    def test_idle_engine_and_interface_required(self):
        with self.assertRaisesRegex(RuntimeError, "missing"):
            example.stream(object(), ["a"], object())
        engine = MagicMock()
        engine.has_unfinished_requests.return_value = True
        with self.assertRaisesRegex(RuntimeError, "idle"):
            example.stream(engine, ["a"], object())
        engine.add_request.assert_not_called()


class TestProfile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.table = MagicMock(shape=(4, 1))
        self.slots = MagicMock(shape=(1, 4))
        self.runner = fixture.Runner(((self.table,), self.slots))
        self.runner.group.block_size = 16
        self.llm = fixture.offline_llm(self.runner)
        engine = self.llm.llm_engine
        self.pending = []
        self.index = 0
        self.tail_rows = 4
        self.extra_batch = False
        engine.add_request = lambda key, prompt, params: self.pending.append(key)
        engine.has_unfinished_requests = lambda: bool(self.pending)
        engine.step = self.step
        self.cuda = MagicMock()
        self.cuda.max_memory_allocated.return_value = 2048

    def prepare(self, i, rows):
        ids = [f"{key}-internal" for key in self.pending[:rows]]
        self.table.__getitem__.return_value.tolist.return_value = [
            [j + 1] for j in range(rows)
        ]
        self.slots.__getitem__.return_value = memoryview(
            bytes(16 * j + i for j in range(1, rows + 1))
        )
        self.runner.req_states.req_id_to_index = {key: j for j, key in enumerate(ids)}
        self.runner.prepare_attn(
            SimpleNamespace(
                num_reqs=rows,
                num_tokens=rows,
                req_ids=ids,
                fast_prefill=None,
                idx_mapping=memoryview(bytes(range(rows))),
                query_start_loc=memoryview(bytes(range(rows + 1))),
                seq_lens=memoryview(bytes([i + 1] * rows)),
                positions=memoryview(bytes([i] * rows)),
            )
        )

    def step(self):
        i = self.index
        done = i + 1 == example.NEW_TOKENS
        rows = self.tail_rows if done else len(self.pending)
        if rows:
            self.prepare(i, rows)
            if done and self.extra_batch:
                self.prepare(i + 1, rows)
        outputs = [output(key, [98765] * (i + 1), done) for key in self.pending]
        self.index = 0 if done else i + 1
        if done:
            self.pending.clear()
        return outputs

    def measure(self, mode):
        prompts = [{"prompt_token_ids": [i + 10]} for i in range(4)]
        return example.measure(
            self.llm,
            object(),
            prompts,
            mode,
            self.out / f"tail-{self.tail_rows}.jsonl",
            self.cuda,
        )

    def test_missing_decode_tail_rejected_even_with_extra_batches(self):
        # All outputs arrive. Omit the last batch entirely or drop one row
        # while the other requests get an extra batch (50 total rows).
        for rows in (0, 3):
            self.tail_rows = rows
            self.extra_batch = True
            for mode in ("metadata", "full"):
                with (
                    self.subTest(rows=rows, mode=mode),
                    self.assertRaisesRegex(
                        RuntimeError, "4/4 requests, minimum batch count 11"
                    ),
                ):
                    self.measure(mode)
                self.assertNotIn("prepare_attn", vars(self.runner))

    def test_extra_scheduled_batch_allowed(self):
        self.extra_batch = True
        for mode in ("metadata", "full"):
            with self.subTest(mode=mode):
                tokens, sample = self.measure(mode)
                self.assertEqual([len(ids) for ids in tokens.values()], [12] * 4)
                self.assertEqual(len(sample["requests"]), 4)

    def test_rotating_modes_warmup_and_anonymous_samples(self):
        report = example.profile(self.llm, object(), "short", self.out, 3, self.cuda)
        self.assertTrue(report["identical_tokens"])
        self.assertEqual(report["generated_tokens_per_call"], 48)
        self.assertEqual(self.cuda.reset_peak_memory_stats.call_count, 12)
        self.assertEqual(self.cuda.synchronize.call_count, 24)
        modes = list(example.MODES)
        samples = report["samples"]
        self.assertEqual(
            [s["mode"] for s in samples],
            modes + [modes[1], modes[2], modes[0], modes[2], modes[0], modes[1]],
        )
        self.assertEqual(len(list(self.out.glob("*.jsonl"))), 4)
        self.assertNotIn("prepare_attn", vars(self.runner))
        self.assertNotIn("token_ids", json.dumps(report))
        for sample in samples:
            self.assertEqual(len(sample["requests"]), 4)
            for request in sample["requests"]:
                self.assertEqual(len(request["itl_ms"]), 11)
        for mode in modes:
            elapsed = sum(s["elapsed_ms"] for s in samples if s["mode"] == mode)
            self.assertAlmostEqual(
                report["summary"][mode]["output_tokens_per_s"], 144000 / elapsed
            )
            self.assertEqual(report["summary"][mode]["peak_allocated_bytes"], 2048)

    def test_failed_generation_restores_capture(self):
        self.llm.llm_engine.step = MagicMock(side_effect=RuntimeError("step failed"))
        with self.assertRaisesRegex(RuntimeError, "step failed"):
            example.measure(
                self.llm, object(), ["a"], "metadata", self.out / "x", self.cuda
            )
        self.assertNotIn("prepare_attn", vars(self.runner))

    def test_token_drift_fails_in_warmup(self):
        with (
            patch.object(
                example, "measure", side_effect=[({"r0": [1]}, {}), ({"r0": [2]}, {})]
            ),
            self.assertRaisesRegex(RuntimeError, "tokens differ"),
        ):
            example.profile(self.llm, object(), "short", self.out, 1, self.cuda)
