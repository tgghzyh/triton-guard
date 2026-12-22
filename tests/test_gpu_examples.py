"""Check that the installed entry points distinguish reproduction and formal replay."""

import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from triton_guard import gpu_examples as samples
from triton_guard.cli import main


class GPUExamples(unittest.TestCase):
    def test_all_captures_without_tools(self):
        for name in (
            "triton-6-ok",
            "triton-6-wrong-address",
            "vllm-fp16",
            "vllm-bf16",
            "sglang",
            "sglang-reuse",
        ):
            with self.subTest(name=name), redirect_stdout(StringIO()) as out:
                self.assertEqual(main(["replay-gpu", name, "--json"]), 0)
                r = json.loads(out.getvalue())
                self.assertTrue(r["ok"])
                self.assertFalse(r["full_check"])
                if name.startswith("sglang"):
                    self.assertEqual(
                        r["reused_allocations"], 21 if name.endswith("reuse") else 0
                    )
                elif name.endswith("wrong-address"):
                    self.assertEqual((r["kind"], r["step"]), ("wrong_address", 1))
                else:
                    self.assertEqual(r["kind"], "ok")

    def test_strict_mode_never_falls_back_to_python(self):
        with self.assertRaisesRegex(ValueError, "only to SGLang"):
            samples.replay_gpu("vllm-fp16", all_layers=True)
        for name in ("sglang", "triton-6-ok"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "both"):
                samples.replay_gpu(name, antt=Path("missing"))

    def test_stale_or_changed_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(samples._recordings() / "scatter-gpu", root / "scatter-gpu")
            trace = root / "scatter-gpu" / "vllm-fp16" / "trace.jsonl"
            trace.write_bytes(trace.read_bytes() + b"\n")
            with (
                patch.object(samples, "_recordings", return_value=root),
                self.assertRaisesRegex(ValueError, "digest mismatch"),
            ):
                samples.replay_gpu("vllm-fp16")

    def test_capture_help_is_available_without_frameworks(self):
        for action in ("capture-sglang-service", "capture-vllm-scatter"):
            with (
                self.subTest(action=action),
                redirect_stdout(StringIO()) as out,
                self.assertRaises(SystemExit) as exc,
            ):
                main([action, "--help"])
            self.assertEqual(exc.exception.code, 0)
            self.assertIn("CUDA_VISIBLE_DEVICES", out.getvalue())

    def test_reject_empty_gpu_selection_before_creating_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "trial"
            with (
                patch("sys.platform", "linux"),
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as exc,
            ):
                main(["capture-sglang-service", tmp, "--out", str(out)])
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("CUDA_VISIBLE_DEVICES", err.getvalue())
            self.assertFalse(out.exists())

    @unittest.skipUnless(
        os.getenv("ANTT_BIN") and os.getenv("RATTLE_BIN"), "both proof tools required"
    )
    def test_real_layer_replay(self):
        result = samples.replay_gpu(
            "sglang",
            all_layers=True,
            antt=Path(os.environ["ANTT_BIN"]),
            rattle=Path(os.environ["RATTLE_BIN"]),
        )
        self.assertTrue(result["full_check"])
        self.assertEqual(result["verified_layers"], 28)
        self.assertEqual(result["distinct_prefix_traces"], 1)
