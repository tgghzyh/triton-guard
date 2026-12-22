"""CPU-only checks for the final-effect observer, independent of vLLM and torch."""

import io
import json
import os
import runpy
import sys
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from triton_guard import check_proof, prove_trace
from triton_guard import vllm_scatter as capture
from triton_guard.cli import main
from triton_guard.scatter_model import analyze

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "capture_vllm_scatter.py"


def _host_snapshots(dtype="fp16"):
    """Literal oracle for this fixture's five tokens, never used for capture."""
    pool, (first, second) = capture._inputs(dtype)
    after = pool.copy()
    after[448:512] = first[:64]
    after[0:64] = first[64:128]
    final = after.copy()
    final[256:320] = second[:64]
    final[448:512] = second[64:128]
    return [(first, pool, after), (second, after.copy(), final)]


class VllmScatterCommandTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "new capture"
        env = patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3")
        env.start()
        self.addCleanup(env.stop)
        self.cuda = Mock()
        self.cuda.device_count.return_value = 1
        self.cuda.device.return_value = nullcontext()
        self.torch = SimpleNamespace(
            cuda=self.cuda,
            version=SimpleNamespace(cuda="13.0"),
            __version__="torch-test",
        )

    def invoke(self, *flags):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["capture-vllm-scatter", "--out", str(self.out), *flags])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_help_and_invalid_device_never_load_frameworks(self):
        with patch.object(capture, "import_module") as load:
            help_text = io.StringIO()
            with redirect_stdout(help_text), self.assertRaises(SystemExit) as result:
                main(["capture-vllm-scatter", "--help"])
            self.assertEqual(result.exception.code, 0)
            self.assertIn("CUDA_VISIBLE_DEVICES", help_text.getvalue())
            for devices in (None, "", "0,1", "1,", "-1", "all", "0junk"):
                with self.subTest(devices=devices):
                    if devices is None:
                        os.environ.pop("CUDA_VISIBLE_DEVICES")
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = devices
                    code, stdout, stderr = self.invoke()
                    self.assertEqual((code, stdout), (2, ""))
                    self.assertIn("CUDA_VISIBLE_DEVICES", stderr)
            load.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_refuse_existing_directory_before_import(self):
        self.out.mkdir()
        with patch.object(capture, "import_module") as load:
            code, stdout, _ = self.invoke("--json")
            load.assert_not_called()
        self.assertEqual(code, 2)
        self.assertIn("already exists", json.loads(stdout)["error"])
        self.assertEqual(list(self.out.iterdir()), [])

    def test_missing_frameworks_and_runtime_mismatch(self):
        with patch.object(capture, "import_module", side_effect=ImportError("absent")):
            code, stdout, _ = self.invoke("--json")
            self.assertEqual(code, 2)
            self.assertFalse(json.loads(stdout)["ok"])
            self.assertIn("PyTorch", json.loads(stdout)["error"])
        with patch.object(capture, "import_module", return_value=self.torch) as load:
            self.cuda.device_count.return_value = 2
            self.assertIn("exactly one", self.invoke()[2])
            load.assert_called_once_with("torch")
            self.cuda.device.assert_not_called()
            self.cuda.device_count.return_value = 1
            self.cuda.is_bf16_supported.return_value = False
            self.assertIn("BF16 unavailable", self.invoke("--dtype", "bf16")[2])
            self.assertIn("reshape_and_cache_flash", self.invoke()[2])
            self.cuda.is_available.return_value = False
            self.assertIn("cannot access CUDA", self.invoke()[2])
        self.assertFalse(self.out.exists())

    def test_json_contains_one_record_and_preserves_the_gpu_format(self):
        op = object()
        modules = {
            "torch": self.torch,
            "vllm": SimpleNamespace(__version__="vllm-test"),
            "vllm._custom_ops": SimpleNamespace(reshape_and_cache_flash=op),
        }

        def load(name):
            print("framework diagnostic")
            return modules[name]

        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-12345678-aaaa-bbbb-cccc-123456789abc"
        with (
            patch.object(capture, "import_module", side_effect=load),
            patch.object(
                capture, "_snapshots", return_value=_host_snapshots("bf16")
            ) as calls,
        ):
            code, stdout, stderr = self.invoke("--json", "--dtype", "bf16")
        self.assertEqual(code, 0, stderr)
        self.assertIn("framework diagnostic", stderr)
        self.cuda.device.assert_called_once_with(0)
        calls.assert_called_once_with(self.torch, op, "bf16")
        meta = json.loads((self.out / "capture.json").read_text())
        self.assertEqual(json.loads(stdout), dict(meta, ok=True))
        self.assertEqual((meta["launches"], meta["dtype"]), (2, "bf16"))
        reference = _EXAMPLE.parents[1] / "docs/results/scatter-gpu/vllm-bf16"
        for file in ("plan.jsonl", "trace.jsonl"):
            self.assertEqual(
                (self.out / file).read_text(), (reference / file).read_text()
            )

    def test_text_output_and_legacy_script(self):
        metadata = {"dtype": "fp16"}
        with patch.object(capture, "capture", return_value=metadata) as run:
            code, stdout, stderr = self.invoke()
            self.assertEqual((code, stderr), (0, ""))
            self.assertIn("verify-trace", stdout)
            text = io.StringIO()
            with (
                patch.object(sys, "path", list(sys.path)),
                patch.object(sys, "argv", [str(_EXAMPLE), "--out", str(self.out)]),
                redirect_stdout(text),
                self.assertRaises(SystemExit) as result,
            ):
                runpy.run_path(str(_EXAMPLE), run_name="__main__")
            self.assertEqual(result.exception.code, 0)
            self.assertEqual(json.loads(text.getvalue()), metadata)
            run.assert_called_with(self.out, "fp16")


class VllmScatterCaptureTest(unittest.TestCase):
    def test_markers_are_unique_normal_finite_bits(self):
        words = []
        for dtype in ("fp16", "bf16"):
            pool, sources = capture._inputs(dtype)
            words.extend(pool + sources[0] + sources[1])
        self.assertEqual(len(words), 2 * 832)
        self.assertEqual(len(set(words)), len(words))
        keys, values = capture._split(words)
        self.assertEqual(len(set(keys + values)), 2 * len(words))
        for half in keys + values:
            self.assertIn((half >> 10) & 31, range(1, 31))  # fp16 exponent
            self.assertIn((half >> 7) & 255, range(1, 255))  # bf16 exponent
        self.assertEqual(capture._pack(keys, values), words)

    def test_pair_order_and_separate_key_value_arrays(self):
        words = [0] * 128
        words[0], words[31], words[32] = 0x8000FFFF, 0x7FFF0001, 0x12345678
        words[64], words[96] = 0xFFFF0002, 0x0003FFFE
        keys, values = capture._split(words)
        self.assertEqual(keys[:2], [-1, -32768])
        self.assertEqual(keys[62:66], [1, 32767, 2, -1])
        self.assertEqual(values[:2], [0x5678, 0x1234])
        self.assertEqual(values[64:66], [-2, 3])
        self.assertEqual(capture._pack(keys, values), words)
        with self.assertRaisesRegex(ValueError, "partial"):
            capture._split(words[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            capture._pack(keys, values[:-1])

    def test_complete_history_with_coverage(self):
        for dtype in ("fp16", "bf16"):
            with self.subTest(dtype=dtype), TemporaryDirectory() as tmp:
                self._check_history(dtype, tmp)

    def test_capture_wiring_on_host_buffers(self):
        """Exercise the call boundary without loading torch or a CUDA runtime."""
        calls = []

        class Buffer(list):
            def __init__(self, data, *, dtype, device):
                super().__init__(data)
                self.dtype = dtype
                self.device = device

            def view(self, dtype):
                return Buffer(self, dtype=dtype, device=self.device)

            def reshape(self, shape):
                self.shape = shape
                return self

            def cpu(self):
                return self

            def flatten(self):
                return self

            def tolist(self):
                return list(self)

        host = SimpleNamespace(
            device=str,
            tensor=Buffer,
            int16="i16",
            int64="i64",
            float32="f32",
            float16="fp16",
            bfloat16="bf16",
            ones=lambda n, **kwargs: Buffer([1] * n, **kwargs),
            cuda=SimpleNamespace(synchronize=calls.append),
        )

        def store(k, v, kc, vc, mapping, mode, ks, vs):
            calls.append("op")
            self.assertEqual((mode, mapping.dtype, ks, vs), ("auto", "i64", [1], [1]))
            for src, cache in ((k, kc), (v, vc)):
                self.assertEqual((src.dtype, cache.dtype), ("bf16", "bf16"))
                self.assertEqual(src.shape, (len(mapping), 1, 64))
                self.assertEqual(cache.shape, (2, 4, 1, 64))
                for i, slot in enumerate(mapping):
                    if slot >= 0:
                        cache[64 * slot : 64 * (slot + 1)] = src[64 * i : 64 * (i + 1)]

        snapshots = list(capture._snapshots(host, store, "bf16"))
        self.assertEqual(snapshots, _host_snapshots("bf16"))
        self.assertEqual(calls, ["cuda:0", "op", "cuda:0"] * 2)

        def mutate_source(k, *args):
            k[0] ^= 1

        with self.assertRaisesRegex(ValueError, "operator modified"):
            next(capture._snapshots(host, mutate_source, "fp16"))

    def _check_history(self, dtype, tmp):
        out = Path(tmp) / "case"
        plan = out / "plan.jsonl"

        def run():
            self.assertTrue(plan.is_file())
            self.assertFalse((out / "trace.jsonl").exists())
            yield from _host_snapshots(dtype)

        capture._record(out, {}, run())
        trace = out / "trace.jsonl"
        first, second = [json.loads(line) for line in trace.read_text().splitlines()]
        self.assertEqual(first["slot_mapping"], [7, 0, -1])
        self.assertEqual(second["slot_mapping"], [4, 7])
        self.assertEqual(first["addresses"], [*range(448, 512), *range(64)] + [-1] * 64)
        self.assertEqual(second["addresses"], [*range(256, 320), *range(448, 512)])
        self.assertEqual(first["after"], second["before"])
        self.assertEqual(json.loads((out / "capture.json").read_text())["launches"], 2)
        proof = Path(tmp) / "proof"
        report = prove_trace(trace, proof, model="scatter", coverage=plan)
        check = check_proof(
            proof, against=trace, model="scatter", coverage=plan, require_coverage=True
        )
        self.assertTrue(check.ok, str(check))
        self.assertEqual(check.report, report)
        self.assertEqual(report.kind, "ok")
        self.assertFalse(check.full_check)
        with self.assertRaises(FileExistsError):
            capture._record(out, {}, run())

    def test_faults_come_from_pool_not_schedule(self):
        def observe(change):
            source, before, after = _host_snapshots()[0]
            change(source, after)
            addresses = capture._locations(source, before, after)
            result = analyze(
                [
                    dict(
                        step=0,
                        num_blocks=2,
                        block_size=4,
                        width=64,
                        slot_mapping=[7, 0, -1],
                        source=source,
                        before=before,
                        after=after,
                        addresses=addresses,
                    )
                ]
            )
            return result["kind"], addresses

        def swap_kv(source, after):
            after[448], after[480] = after[480], after[448]

        def damage_active(source, after):
            after[448] ^= 1

        def write_padding(source, after):
            after[80] = source[128]

        def damage_unused(source, after):
            after[81] ^= 1

        kind, addresses = observe(swap_kv)
        self.assertEqual(
            (kind, addresses[0], addresses[32]), ("wrong_address", 480, 448)
        )
        kind, addresses = observe(damage_active)
        self.assertEqual((kind, addresses[0]), ("missing_write", -1))
        kind, addresses = observe(write_padding)
        self.assertEqual((kind, addresses[128]), ("unexpected_write", 80))
        self.assertEqual(observe(damage_unused)[0], "untouched_changed")

    def test_fail_closed_on_ambiguous_markers(self):
        source, before, after = _host_snapshots()[0]
        with self.assertRaisesRegex(ValueError, "duplicate source"):
            capture._locations(source + source[:1], before, after)
        with self.assertRaisesRegex(ValueError, "already present"):
            capture._locations(source, after, after)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            capture._locations(source, before[:-1], after)
        rows = _host_snapshots()
        second, _, final = rows[1]
        final[65] = final[66] = second[0]
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "case"
            with self.assertRaisesRegex(ValueError, r"ambiguous.*\[65, 66, 256\]"):
                capture._record(out, {}, rows)
            self.assertFalse((out / "trace.jsonl").exists())
            self.assertFalse((out / "capture.json").exists())
            failure = json.loads((out / "rejected.json").read_text())
            self.assertEqual(failure["observations"][-1]["after"], final)

    def test_truncated_sequence_does_not_leave_a_valid_prefix(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "case"
            with self.assertRaises(ValueError):
                capture._record(out, {}, _host_snapshots()[:1])
            self.assertFalse((out / "trace.jsonl").exists())
