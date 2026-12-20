"""Exercise the paired generation example without importing an inference engine."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
fixture = load_module(HERE / "test_vllm.py")
example = load_module(HERE.parent / "examples" / "vllm_generate.py")


class TestPairedGeneration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        # Each prompt gets one observed call. One live row uses page 1,
        # offset 0, so all prepared slot plans should pass the real checker.
        table = MagicMock(shape=(1, 1))
        table.__getitem__.return_value.tolist.return_value = [[1]]
        slots = MagicMock(shape=(1, 1))
        slots.__getitem__.return_value = memoryview(bytes([4]))
        self.runner = fixture.Runner(((table,), slots))
        self.llm = fixture.offline_llm(self.runner)
        self.params = object()
        self.events = []
        self.calls = 0
        self.coverage = len(example.PROMPTS)

    def generate(self, prompts, params, *, use_tqdm):
        self.assertEqual(prompts, example.PROMPTS)
        self.assertIs(params, self.params)
        self.assertFalse(use_tqdm)
        self.calls += 1
        self.events.append("capture" if "prepare_attn" in vars(self.runner) else "base")
        for i in range(self.coverage):
            request = f"private-{i}"
            self.runner.req_states.req_id_to_index = {request: 0}
            self.runner.prepare_attn(
                SimpleNamespace(
                    num_reqs=1,
                    num_tokens=1,
                    req_ids=[request],
                    fast_prefill=None,
                    idx_mapping=memoryview(bytes([0])),
                    query_start_loc=memoryview(bytes([0, 1])),
                    seq_lens=memoryview(bytes([1])),
                    positions=memoryview(bytes([0])),
                )
            )
        return [
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[i, i + 1])])
            for i in range(len(prompts))
        ]

    def compare(self, pairs=1):
        def sync():
            self.events.append("sync")

        return example.compare(self.llm, self.params, self.folder, pairs, sync)

    def test_alternating_order_timing_and_pairwise_overhead(self):
        self.llm.generate = self.generate
        stamps = iter([0, 10, 20, 32, 40, 70, 80, 100, 110, 190, 200, 272])

        def clock():
            self.events.append("clock")
            return next(stamps) * 1_000_000

        with patch.object(example, "time", SimpleNamespace(perf_counter_ns=clock)):
            report = self.compare(pairs=3)
        expected = ["base"]  # No timer or synchronization around warm-up.
        for mode in ("base", "capture", "capture", "base", "base", "capture"):
            expected.extend(["sync", "clock", mode, "sync", "clock"])
        self.assertEqual(self.events, expected)
        self.assertTrue(report["identical_tokens"])
        self.assertEqual(report["requests_per_call"], self.coverage)
        self.assertEqual(report["generated_tokens_per_call"], 2 * self.coverage)
        self.assertEqual(len(report["pairs"]), 3)
        for i, (base, capture) in enumerate([(10, 12), (20, 30), (80, 72)]):
            pair = report["pairs"][i]
            self.assertEqual((pair["baseline_ms"], pair["capture_ms"]), (base, capture))
            self.assertEqual(
                (pair["records"], pair["slots"]), (self.coverage, self.coverage)
            )
            data = (self.folder / f"capture-{i}.jsonl").read_bytes()
            self.assertEqual(pair["bytes"], len(data))
            self.assertNotIn(b"private-", data)
        # Median of +20%, +50%, -10% differs from the ratio of medians.
        self.assertAlmostEqual(report["median_paired_overhead_pct"], 20)

    def test_generated_tokens_must_match_the_warmup_in_both_modes(self):
        for call, captured in [(2, False), (3, True)]:
            self.calls = 0

            def change(*args, at=call, **kwargs):
                outputs = self.generate(*args, **kwargs)
                if self.calls == at:
                    outputs[-1].outputs[0].token_ids[0] += 1
                return outputs

            self.llm.generate = change
            with (
                self.subTest(call=call),
                self.assertRaisesRegex(
                    RuntimeError, f"tokens differ in pair 0, capture={captured}"
                ),
            ):
                self.compare()
            self.assertNotIn("prepare_attn", vars(self.runner))

    def test_missing_or_ambiguous_responses(self):
        token = SimpleNamespace(token_ids=[1])
        for candidates in (None, [], [SimpleNamespace(token_ids=[])], [token, token]):
            outputs = (
                []
                if candidates is None
                else [SimpleNamespace(outputs=candidates) for _ in example.PROMPTS]
            )
            self.llm.generate = MagicMock(return_value=outputs)
            with (
                self.subTest(candidates=candidates),
                self.assertRaisesRegex(RuntimeError, "one nonempty response"),
            ):
                self.compare()

    def test_missing_trace(self):
        self.coverage = 0
        self.llm.generate = self.generate
        with self.assertRaisesRegex(RuntimeError, "no batches"):
            self.compare()

    def test_missing_request_despite_identical_output(self):
        self.coverage -= 1
        self.llm.generate = self.generate
        with self.assertRaisesRegex(RuntimeError, "cover every request"):
            self.compare()
