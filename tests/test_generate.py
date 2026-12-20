"""Exercise the paired generation example without importing an inference engine."""

import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from triton_guard import TraceWriter, audit_run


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
            self.assertEqual(pair["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(pair["first_prefix_lengths"], [0] * self.coverage)
            self.assertEqual(pair["shared_cached_pages"], 0)
            self.assertEqual(pair["max_batch_rows"], 1)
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

    def test_equal_but_short_generations_are_rejected(self):
        self.llm.generate = self.generate
        with self.assertRaisesRegex(RuntimeError, "expected 12 generated tokens"):
            example.compare(
                self.llm, self.params, self.folder, 1, lambda: None, expected_tokens=12
            )

    def test_all_requests_present_but_no_decoding_captured(self):
        self.llm.generate = self.generate
        with self.assertRaisesRegex(RuntimeError, "missed one or more decoding steps"):
            example.compare(
                self.llm, self.params, self.folder, 1, lambda: None, expected_tokens=2
            )

    def test_only_prompt_lengths_are_reported(self):
        def with_inputs(*args, **kwargs):
            outputs = self.generate(*args, **kwargs)
            for i, item in enumerate(outputs):
                item.prompt_token_ids = [30001] * (len(outputs) - i)
            return outputs

        self.llm.generate = with_inputs
        report = self.compare()
        self.assertEqual(report["prompt_lengths"], [1, 2, 3, 4])
        self.assertNotIn("prompt_token_ids", report)

    def test_rewound_request_fails_even_when_every_batch_is_valid(self):
        def repeat(*args, **kwargs):
            self.generate(*args, **kwargs)
            return self.generate(*args, **kwargs)

        self.llm.generate = repeat
        with self.assertRaisesRegex(ValueError, "PREFIX_LENGTH"):
            self.compare()


class TestCases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name)
        self.out = self.model / "run"

    def test_workload_geometry(self):
        self.assertEqual(example.case_prompts("short"), example.PROMPTS)
        boundary = example.case_prompts("boundary")
        for i, (n, prompt) in enumerate(zip((63, 64, 65, 80), boundary, strict=True)):
            self.assertEqual(
                prompt["prompt_token_ids"], [1000 + 100 * i + t for t in range(n)]
            )
        mixed = [len(p["prompt_token_ids"]) for p in example.case_prompts("mixed")]
        self.assertGreater(len(mixed), 4)
        self.assertLess(min(mixed), 64)
        self.assertGreater(max(mixed), 64)
        self.assertLessEqual(max(mixed) + 12, 128)
        prefix = [p["prompt_token_ids"] for p in example.case_prompts("prefix")]
        self.assertEqual({tuple(p[:64]) for p in prefix}, {tuple(range(1000, 1064))})
        self.assertEqual(len({p[64] for p in prefix}), 4)

    def run_cli(self, *args, devices=1):
        cuda = SimpleNamespace(
            device_count=lambda: devices,
            get_device_name=lambda: "GPU",
            max_memory_allocated=lambda: 1234,
            synchronize=lambda: None,
        )
        torch = SimpleNamespace(cuda=cuda, __version__="fixture")
        vllm = SimpleNamespace(
            LLM=MagicMock(), SamplingParams=dict, __version__="fixture"
        )
        self.engine = vllm.LLM
        self.engine.return_value.generate.return_value = [
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[123456] * 12)])
            for _ in range(4)
        ]
        argv = [
            "driver",
            str(self.model),
            "--out",
            str(self.out),
            "--pairs",
            "1",
            *args,
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.dict(sys.modules, {"torch": torch, "vllm": vllm}),
            patch.dict(os.environ),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            example.main()

    @contextmanager
    def capture_prefix(self, llm, path):
        yield
        with TraceWriter(path) as writer:
            starts = [64] * 4
            for step in range(12):
                ends = [n + step for n in example.LENGTHS["prefix"]]
                writer.capture(
                    step=step,
                    request_ids=[f"private-{i}" for i in range(4)],
                    block_table=[[page, 5 + i] for i, page in enumerate(self.pages)],
                    lengths=ends,
                    prefix_lengths=starts,
                    block_size=64,
                    num_blocks=9,
                    slot_mapping=[
                        64 * (5 + i) + t % 64
                        for i in range(4)
                        for t in range(starts[i], ends[i])
                    ],
                )
                starts = ends

    def test_prefix_warmup_and_private_report(self):
        self.pages = [1] * 4
        with patch.object(example, "capture_vllm_llm", self.capture_prefix):
            self.run_cli(
                "--case", "prefix", "--dtype", "bfloat16", "--block-size", "64"
            )
        body = (self.out / "results.json").read_text(encoding="utf-8")
        report = json.loads(body)
        self.assertEqual(report["case"], "prefix")
        self.assertEqual(report["prompt_lengths"], [72, 73, 74, 75])
        self.assertEqual(report["generated_tokens_per_call"], 48)
        self.assertEqual(report["engine"]["dtype"], "bfloat16")
        self.assertEqual(report["engine"]["block_size"], 64)
        self.assertTrue(report["engine"]["enable_prefix_caching"])
        self.assertEqual(report["engine"]["max_num_seqs"], 4)
        self.assertEqual(report["sampling"]["max_tokens"], 12)
        self.assertEqual(self.engine.return_value.generate.call_count, 4)
        self.assertEqual(report["pairs"][0]["first_prefix_lengths"], [64] * 4)
        self.assertEqual(report["pairs"][0]["shared_cached_pages"], 1)
        audit = audit_run(self.out)
        self.assertTrue(audit.ok, str(audit))
        self.assertEqual(audit.summary["hashes_checked"], 1)
        self.assertEqual(audit.summary["slots"], 82)
        for private in (
            self.model.name,
            "private-",
            "prompt_token_ids",
            "123456, 123456",
        ):
            self.assertNotIn(private, body)

    def test_individual_cache_hits_do_not_imply_a_shared_page(self):
        self.pages = [1, 1, 1, 2]
        with (
            patch.object(example, "capture_vllm_llm", self.capture_prefix),
            self.assertRaisesRegex(RuntimeError, "shared cached prefix"),
        ):
            self.run_cli("--case", "prefix")
        self.assertFalse((self.out / "results.json").exists())

    def test_invalid_cli_inputs_never_start_an_engine(self):
        for args, devices in [
            (["--pairs", "0"], 1),
            (["--case", "invalid"], 1),
            (["--dtype", "float32"], 1),
            (["--block-size", "0"], 1),
            ([], 0),
            ([], 2),
            (["--out", str(self.model)], 1),
        ]:
            with (
                self.subTest(args=args, devices=devices),
                self.assertRaises(SystemExit) as exc,
            ):
                self.run_cli(*args, devices=devices)
            self.assertEqual(exc.exception.code, 2)
            self.engine.assert_not_called()
            self.assertFalse(self.out.exists())
