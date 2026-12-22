"""Metadata-only preflight does not load CUDA or run any backend."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

from triton_guard import compat
from triton_guard.cli import main


class Package:
    def __init__(self, version, direct=None):
        self.version = version
        self.direct = direct

    def read_text(self, name):
        if name != "direct_url.json":
            raise AssertionError(name)
        return self.direct


class Compatibility(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        capture = json.loads(
            (root / "docs/results/scatter-gpu/vllm-bf16/capture.json").read_bytes()
        )
        self.packages = {
            "torch": Package(capture["torch"]),
            "vllm": Package(capture["vllm"]),
            "triton": Package("3.8.0"),
            "sglang": Package("0.0.0"),
            "transformers": Package("4.0.0"),
        }

        def distribution(name):
            if name not in self.packages:
                raise metadata.PackageNotFoundError(name)
            return self.packages[name]

        for patcher in (
            patch.object(metadata, "distribution", side_effect=distribution),
            patch.object(compat.platform, "system", return_value="Linux"),
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def call(self, *argv):
        with redirect_stdout(io.StringIO()) as output:
            rc = main(["compatibility", "--json", *argv])
        return rc, json.loads(output.getvalue())

    def test_recorded_versions_are_never_a_runtime_verdict(self):
        original = __import__

        def guard(name, *args, **kwargs):
            if name.split(".")[0] in self.packages:
                raise AssertionError(f"unexpected backend import {name}")
            return original(name, *args, **kwargs)

        with (
            patch(
                "subprocess.Popen", side_effect=AssertionError("unexpected subprocess")
            ),
            patch(
                "urllib.request.urlopen",
                side_effect=AssertionError("unexpected network"),
            ),
            patch("builtins.__import__", guard),
        ):
            report = compat.compatibility(require="vllm")
        self.assertFalse(report["runtime_verified"])
        self.assertFalse(report["gpu_probed"])
        self.assertTrue(report["requirement_met"])
        self.assertEqual(
            report["profiles"]["triton"]["status"], "recorded_versions_match"
        )
        self.assertEqual(report["profiles"]["sglang"]["status"], "source_unverified")
        self.assertEqual(
            report["profiles"]["numerics"]["status"], "separate_environments"
        )
        self.assertEqual(self.call("--require", "numerics")[0], 1)
        self.assertEqual(self.call("--require", "distributed-kv")[0], 0)
        self.assertEqual(self.call("--require", "vllm")[0], 0)
        self.assertEqual(self.call("--require", "sglang")[0], 1)

    def test_three_recorded_environments_are_checked_separately(self):
        folder = Path(__file__).resolve().parents[1] / "docs/results/numeric-gpu"
        for name in ("hf", "vllm", "sglang"):
            source = json.loads((folder / f"{name}.json").read_bytes())
            self.packages["transformers"] = Package(source["transformers"])
            if name != "hf":
                self.packages[name] = Package(source["version"])
            profile = "numerics-" + name
            code, result = self.call("--require", profile)
            self.assertEqual(result["profiles"][profile]["different"], [])
            self.assertEqual(code, int(name == "sglang"))
        self.assertEqual(self.call("--require", "numerics-hf")[0], 1)

    def test_missing_metadata_does_not_break_the_report(self):
        self.packages.clear()
        code, report = self.call()
        self.assertEqual(code, 0)
        self.assertIsNone(report["requirement_met"])
        self.assertEqual(report["profiles"]["triton"]["missing"], ["torch", "triton"])
        self.assertEqual(report["profiles"]["vllm"]["status"], "missing_metadata")
        self.assertEqual(self.call("--require", "triton")[0], 1)

    def test_compare_every_component_including_the_source_build(self):
        self.packages["vllm"].version = "0.35.0rc1.dev861"
        rc, result = self.call("--require", "vllm")
        self.assertEqual(rc, 1)
        self.assertEqual(result["profiles"]["vllm"]["different"], ["vllm"])
        self.packages["torch"].version = "2.14.0+cpu"
        self.assertEqual(self.call("--require", "multinode")[0], 1)
        self.assertEqual(self.call("--require", "triton")[0], 1)
        self.assertEqual(
            self.call()[1]["profiles"]["triton"]["status"], "unrecorded_combination"
        )

    def test_editable_and_source_checks_do_not_disclose_local_paths(self):
        package = self.packages["vllm"]
        package.direct = json.dumps(
            {"url": "file:///private-visible-path", "dir_info": {"editable": True}}
        )
        rc, report = self.call("--require", "vllm")
        self.assertEqual(rc, 1)
        self.assertEqual(report["profiles"]["vllm"]["status"], "source_unverified")
        self.assertNotIn("private-visible-path", json.dumps(report))
        package.direct = json.dumps({"vcs_info": {"commit_id": "a" * 40}})
        self.assertEqual(self.call("--require", "vllm")[0], 1)
        package.direct = "not-json"
        self.assertEqual(
            self.call()[1]["packages"]["vllm"]["status"], "unreadable_metadata"
        )

    def test_mask_is_a_selection_hint_only(self):
        for mask, state in [
            (None, "unset"),
            ("", "hidden"),
            ("-1", "hidden"),
            ("0,00", "ambiguous"),
            ("0,1", "selected"),
            ("1, 2", "ambiguous"),
        ]:
            with self.subTest(mask=mask):
                if mask is None:
                    del os.environ["CUDA_VISIBLE_DEVICES"]
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = mask
                rc, report = self.call("--require", "vllm")
                self.assertEqual(rc, 1)
                self.assertEqual(report["cuda_visible_devices"]["state"], state)
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-1122-3344"
        rc, report = self.call("--require", "vllm")
        self.assertEqual(rc, 0)
        self.assertNotIn("GPU-1122", json.dumps(report))
        os.environ["CUDA_VISIBLE_DEVICES"] = "2,4,6"
        self.assertEqual(self.call("--require", "multinode")[0], 0)
        with patch.object(compat.platform, "system", return_value="Windows"):
            self.assertEqual(self.call("--require", "multinode")[0], 1)
