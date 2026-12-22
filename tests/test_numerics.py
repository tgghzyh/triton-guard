"""No inference dependencies needed for the deterministic numerical controls."""

import argparse
import json
import math
import os
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from fractions import Fraction
from io import StringIO
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from triton_guard import _numerics_capture as capture
from triton_guard import numerics
from triton_guard.sglang_service import OUTPUTS, PROMPTS, _encode
from triton_guard.tools import Toolchain


def synthetic(backend):
    delta = {"hf": 0.0, "vllm": 0.001, "sglang": 0.002}[backend]
    rows = []
    for prompt in PROMPTS:
        steps = [
            dict(step=i, token=i, logprob=reference - delta)
            for i, reference in enumerate((0.0, -0.125, -0.9375, -1.75))
        ]
        rows.append(dict(prompt=list(prompt), steps=steps))
    return dict(
        schema=1,
        backend=backend,
        model_sha256="a" * 64,
        implementation_sha256="b" * 64,
        version="fixture",
        transformers="fixture",
        torch="fixture",
        cuda="fixture",
        device="fixture",
        dtype="float32" if backend == "hf" else "float16",
        requests=rows,
    )


def run(*argv):
    parser = argparse.ArgumentParser()
    numerics.register_numerics(parser.add_subparsers(required=True))
    return numerics.run_numerics(parser.parse_args(["numerics", *argv]))


class NumericsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = {n: self.root / (n + ".json") for n in capture.BACKENDS}
        self.argv = ["check", "--json"]
        for name, path in self.paths.items():
            path.write_bytes(_encode(synthetic(name)))
            self.argv.extend(("--" + name, str(path)))

    def mutate(self, name, fn):
        data = synthetic(name)
        fn(data)
        self.paths[name].write_bytes(_encode(data))

    def test_engine_selection_is_explicit_and_changes_the_seal(self):
        combined = numerics.check_numerics(**self.paths)
        for name in ("vllm", "sglang"):
            pair = {key: self.paths[key] for key in ("hf", name)}
            with self.subTest(engine=name):
                with self.assertRaisesRegex(ValueError, "--only"):
                    numerics.check_numerics(**pair)
                with self.assertRaisesRegex(ValueError, "--only"):
                    numerics.check_numerics(**self.paths, only=name)
                with self.assertRaisesRegex(ValueError, "digest"):
                    numerics.check_numerics(
                        **pair, only=name, expected_sha256=combined["sha256"]
                    )
                with redirect_stdout(StringIO()) as saved:
                    self.assertEqual(
                        run(
                            "check",
                            "--hf",
                            str(pair["hf"]),
                            "--only",
                            name,
                            "--" + name,
                            str(pair[name]),
                            "--json",
                        ),
                        0,
                    )
                report = json.loads(saved.getvalue())
                self.assertEqual(report["engines"], [name])
                self.assertEqual(report["compared_logprobs"], 8)
                self.assertEqual(set(report["sources"]), set(pair))
                self.assertFalse(report["full_check"])

    def test_pinned_gpu_trio_and_zero_tolerance(self):
        for tolerance, code in [([], 0), (["--atol", "0", "--rtol", "0"], 1)]:
            with redirect_stdout(StringIO()) as saved:
                self.assertEqual(run("example", "--json", *tolerance), code)
            result = json.loads(saved.getvalue())
            self.assertEqual(result["engines"], ["vllm", "sglang"])
            self.assertEqual(result["compared_logprobs"], 16)
            self.assertAlmostEqual(
                max(row["absolute_error"] for row in result["comparisons"]),
                0.0072138309478759766,
            )
            if code == 1:
                error = result["first_error"]
                self.assertEqual(
                    (error["request"], error["step"], error["kind"]),
                    (0, 0, "out_of_bounds"),
                )
            else:
                self.assertEqual(
                    result["sha256"],
                    "bdf9d6b5a0e8d887aa77c2d39e9cca870798a81f46739606f7fdfc0c58b690de",
                )
        folder = self.root / "numeric-gpu"
        folder.mkdir()
        for name in ("hf", "vllm", "sglang"):
            (folder / f"{name}.json").write_bytes(self.paths[name].read_bytes())
        with (
            patch.object(numerics, "_recordings", return_value=self.root),
            self.assertRaisesRegex(ValueError, "digest mismatch"),
        ):
            run("example")

    def test_offline_comparison_and_digest(self):
        with redirect_stdout(StringIO()) as out:
            from triton_guard.cli import main

            self.assertEqual(main(["numerics", *self.argv]), 0)
        report = json.loads(out.getvalue())
        self.assertTrue(report["ok"])
        self.assertFalse(report["full_check"])
        self.assertIsNone(report["first_error"])
        self.assertEqual(report["compared_tokens"], 16)
        self.assertEqual(report["compared_logprobs"], 16)
        self.assertEqual(report["comparisons"][0]["limit"], 0.05)
        digest = report["sha256"]
        self.assertEqual(
            numerics.check_numerics(**self.paths, expected_sha256=digest), report
        )
        with self.assertRaisesRegex(ValueError, "digest"):
            numerics.check_numerics(**self.paths, expected_sha256=digest, rtol="0")
        self.mutate("vllm", lambda r: r.update(version="different"))
        with self.assertRaisesRegex(ValueError, "digest"):
            numerics.check_numerics(**self.paths, expected_sha256=digest)

    def test_bound_is_exact_including_subnormals_and_zero(self):
        tiny = math.nextafter(0.0, -math.inf)
        for ref, actual in (
            (0.0, -0.125),
            (-0.0, math.nextafter(-0.125, -math.inf)),
            (-1.0, -1.25),
            (-1.0, -0.75),
            (tiny, -0.125),
            (0.0, tiny),
            (-0.5, -0.5),
            (-3.0, -4.0),
        ):
            for a, b in ((Fraction(1, 8), Fraction(1, 8)), (Fraction(0), Fraction(0))):
                with self.subTest(ref=ref, actual=actual, a=a, b=b):
                    calls, goals = [], []
                    result = numerics._bound(ref, actual, a, b, calls, goals)
                    error = abs(Fraction.from_float(ref) - Fraction.from_float(actual))
                    bound = a + b * abs(Fraction.from_float(ref))
                    self.assertEqual(result["ok"], error <= bound)
                    self.assertEqual(
                        Fraction(result["error_numerator"], result["denominator"]),
                        error,
                    )
                    self.assertEqual(
                        Fraction(result["limit_numerator"], result["denominator"]),
                        bound,
                    )
                    self.assertTrue(calls and goals)
                    for name, (x, y), answer in calls:
                        self.assertEqual(name, "ordered")
                        self.assertEqual(answer, x < y)
                        self.assertLess(max(x, y), 2**64)

    def test_first_failure_and_incomparable_prefixes(self):
        self.mutate("vllm", lambda r: r["requests"][0]["steps"][2].update(logprob=-2.0))
        self.mutate("sglang", lambda r: r["requests"][0]["steps"][2].update(token=77))
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(run(*self.argv), 1)
        report = json.loads(out.getvalue())
        failure = report["first_error"]
        self.assertEqual(
            (failure["backend"], failure["request"], failure["step"]), ("vllm", 0, 2)
        )
        self.assertEqual(failure["kind"], "out_of_bounds")
        self.assertEqual(report["compared_tokens"], 15)
        self.assertEqual(report["compared_logprobs"], 14)
        self.assertEqual(report["comparisons"][5]["kind"], "token_mismatch")
        self.assertNotIn("absolute_error", report["comparisons"][5])
        self.paths["vllm"].write_bytes(_encode(synthetic("vllm")))
        failure = numerics.check_numerics(**self.paths)["first_error"]
        self.assertEqual(failure["kind"], "token_mismatch")
        self.assertEqual(failure["observed_token"], 77)

    def test_malformed_or_substituted_evidence(self):
        for change in (
            lambda d: d.update(backend="vllm"),
            lambda d: d.update(model_sha256="f" * 64),
            lambda d: d.update(dtype="float32"),
            lambda d: d.update(atol=1),
            lambda d: d["requests"].reverse(),
            lambda d: d["requests"][0]["steps"].pop(),
            lambda d: d["requests"][1]["steps"][0].update(token=True),
            lambda d: d["requests"][1]["steps"][1].update(step=True),
            lambda d: d["requests"][1]["steps"][1].update(logprob=0.1),
            lambda d: d["requests"][0]["steps"][0].update(logprob=False),
        ):
            self.mutate("sglang", change)
            with self.assertRaises(ValueError):
                numerics.check_numerics(**self.paths)
        for invalid in (math.nan, math.inf, -math.inf):
            data = synthetic("sglang")
            data["requests"][-1]["steps"][-1]["logprob"] = invalid
            self.paths["sglang"].write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sglang request 1.*step 3"):
                numerics.check_numerics(**self.paths)
        for tol in ("-0.1", "NaN", "Infinity", "1e3", "2", "0.1234567"):
            with self.assertRaisesRegex(ValueError, "tolerances"):
                numerics.check_numerics(**self.paths, atol=tol)

    def test_framework_adapters_select_sampled_token(self):
        prompt = PROMPTS[0]
        ids = list(range(OUTPUTS))
        selected = [(-i - 0.5, i, None) for i in ids]
        request = NS(
            prompt_token_ids=prompt,
            outputs=[
                NS(
                    token_ids=ids,
                    logprobs=[
                        {99: NS(logprob=-42.0), i: NS(logprob=p)}
                        for p, i, _ in selected
                    ],
                )
            ],
        )
        reply = dict(
            output_ids=ids,
            meta_info=dict(
                prompt_tokens=len(prompt),
                completion_tokens=len(ids),
                output_token_logprobs=selected,
            ),
        )
        row = capture._vllm_row(prompt, request)
        self.assertEqual(row, capture._sglang_row(prompt, reply))
        self.assertEqual(row["steps"][0]["logprob"], -0.5)
        selected[-1] = (-3.5, 99, None)
        with self.assertRaisesRegex(ValueError, "token mismatch"):
            capture._sglang_row(prompt, reply)
        del request.outputs[0].logprobs[2][2]
        with self.assertRaisesRegex(ValueError, "omitted"):
            capture._vllm_row(prompt, request)

    def test_device_guard_and_exclusive_output(self):
        for value in ("", "-1", "0,1", "all"):
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=value),
                self.assertRaisesRegex(ValueError, "one isolated"),
            ):
                capture.capture("vllm", self.root)
        with self.assertRaisesRegex(ValueError, "only"):
            capture.capture("sglang", self.root, cpu=True)
        target = self.root / "fresh.json"
        argv = [
            "capture",
            "hf",
            "--cpu",
            "--model",
            str(self.root),
            "--out",
            str(target),
        ]
        with (
            patch.object(
                numerics, "capture", return_value=synthetic("hf")
            ) as run_model,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(run(*argv), 0)
            with self.assertRaises(ValueError):
                run(*argv)
            run_model.assert_called_once_with("hf", self.root, cpu=True)

    def test_no_silent_fallback_or_constant_tool(self):
        pair = Toolchain(Path("antt"), Path("rattle"))
        with self.assertRaisesRegex(ValueError, "both"):
            numerics.check_numerics(**self.paths, antt=Path(__file__).resolve())
        for accepted, name in ((False, "AnTT"), (True, "Rattle")):
            with (
                patch.object(numerics, "formal_tools", return_value=nullcontext(pair)),
                patch.object(numerics, "_check_antt", return_value=(accepted, 0)),
                patch.object(numerics, "_invoke", return_value=(0, "true")),
                self.assertRaisesRegex(ValueError, name),
            ):
                numerics.check_numerics(**self.paths, require_formal=True)

    @unittest.skipUnless(
        os.environ.get("ANTT_BIN") and os.environ.get("RATTLE_BIN"),
        "requires AnTT and Rattle",
    )
    def test_formal_comparison_and_certified_failure(self):
        tools = dict(
            antt=Path(os.environ["ANTT_BIN"]), rattle=Path(os.environ["RATTLE_BIN"])
        )
        passed = numerics.check_numerics(**self.paths, require_formal=True, **tools)
        self.assertTrue(passed["ok"] and passed["full_check"])
        self.mutate(
            "sglang", lambda r: r["requests"][0]["steps"][2].update(logprob=-2.0)
        )
        rejected = numerics.check_numerics(**self.paths, require_formal=True, **tools)
        self.assertFalse(rejected["ok"])
        self.assertTrue(rejected["full_check"])
        self.assertEqual(rejected["first_error"]["kind"], "out_of_bounds")

    @unittest.skipUnless(
        os.environ.get("TRITON_GUARD_TEST_HF") == "1", "requires torch and transformers"
    )
    def test_tiny_local_fp32_qwen3(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            max_position_embeddings=64,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = Qwen3ForCausalLM(config).eval()
        model.save_pretrained(self.root, safe_serialization=True)
        rows, _ = capture._hf(self.root, torch, "cpu")
        self.assertEqual(len(rows), 2)
        with torch.inference_mode():
            for row in rows:
                self.assertEqual(len(row["steps"]), 4)
                context = row["prompt"] + [s["token"] for s in row["steps"][:-1]]
                logits = model(torch.tensor([context]), use_cache=False).logits[0]
                for i, step in enumerate(row["steps"]):
                    scores = logits[len(row["prompt"]) - 1 + i].log_softmax(dim=-1)
                    self.assertEqual(step["token"], scores.argmax().item())
                    self.assertAlmostEqual(
                        step["logprob"], scores.max().item(), places=5
                    )
