"""Replay the CUDA fixtures without importing a serving framework or a GPU driver."""

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from triton_guard import check_proof, prove_trace
from triton_guard.sglang_service import verify_service

RESULTS = Path(__file__).resolve().parents[1] / "docs/results"
SERVICE_SHA256 = "a2b2f52032adc098ab5873415a27a5d93e38508ea5870074e803c660096db740"
FORMAL = bool(os.getenv("ANTT_BIN") and os.getenv("RATTLE_BIN"))
TOOLS = (
    dict(antt=os.environ["ANTT_BIN"], rattle=os.environ["RATTLE_BIN"]) if FORMAL else {}
)


class GPURecordings(unittest.TestCase):
    def test_scatter_readbacks(self):
        folder = RESULTS / "scatter-gpu"
        manifest = json.loads((folder / "manifest.json").read_bytes())
        self.assertEqual(manifest["model"], "scatter")
        expected = {
            "triton-6-ok": ("ok", None, 3),
            "triton-6-wrong-address": ("wrong_address", 1, 3),
            "vllm-fp16": ("ok", None, 2),
            "vllm-bf16": ("ok", None, 2),
        }
        self.assertCountEqual([row["id"] for row in manifest["cases"]], expected.keys())
        for row in manifest["cases"]:
            case = row["id"]
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                for name in ("trace", "plan"):
                    self.assertEqual(row[name], f"{case}/{name}.jsonl")
                    digest = hashlib.sha256(
                        (folder / row[name]).read_bytes()
                    ).hexdigest()
                    self.assertEqual(digest, row[f"{name}_sha256"])
                trace, plan = folder / row["trace"], folder / row["plan"]
                proof = Path(tmp) / "proof"
                result = prove_trace(trace, proof, model="scatter", coverage=plan)
                self.assertEqual(
                    (row["expect"], row["step"], row["launches"]), expected[case]
                )
                self.assertEqual(
                    (result.kind, result.step, result.events), expected[case]
                )
                replay = check_proof(
                    proof,
                    model="scatter",
                    against=trace,
                    coverage=plan,
                    require_coverage=True,
                    expect=row["expect"],
                    require_formal=FORMAL,
                    **TOOLS,
                )
                self.assertTrue(replay.ok, replay)
                self.assertEqual(replay.full_check, FORMAL)
                self.assertEqual(replay.report, result)

    def test_sglang_service_on_a10(self):
        self._service(reuse=False, digest=SERVICE_SHA256)

    def test_sglang_reallocation_on_a10(self):
        self._service(
            reuse=True,
            digest="eef161e1177a7f3cb448173496a952b9aeade320f141c77ec1304f9ae6562f7f",
        )

    def _service(self, *, reuse, digest):
        folder = RESULTS / "sglang-gpu"
        if reuse:
            folder /= "reuse"
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            for name in ("requests", "baseline", "observed", "worker", "prefix-plan"):
                shutil.copyfile(folder / f"{name}.jsonl", target / f"{name}.jsonl")
            verify_service(target, create=True, expected_sha256=digest, reuse=reuse)
            result = verify_service(
                target,
                expected_sha256=digest,
                reuse=reuse,
                require_formal=FORMAL,
                **TOOLS,
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["layer_calls"], 1120 if reuse else 224)
            self.assertEqual(result["reused_allocations"], 21 if reuse else 0)
            for model, events in (("prefix", 8), ("ownership", 51)):
                proof = result["proofs"][model]
                self.assertEqual(proof["events"], events * (5 if reuse else 1))
                self.assertEqual(proof["kind"], "ok")
                self.assertEqual(proof["full_check"], FORMAL)
                self.assertEqual(proof["binding"], "matched")
            if reuse:
                self._stale_write(target)

    def _stale_write(self, target):
        # Revert only the first write after slot 1 returned to the allocator.
        rows = (target / "ownership.jsonl").read_bytes().splitlines()
        events = [json.loads(row) for row in rows]
        event = next(e for e in events if e["op"] == "write" and e["generation"] == 2)
        self.assertEqual((event["block"], event["step"]), (1, 28))
        event["generation"] = 1
        trace = target / "stale.jsonl"
        trace.write_text(
            "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            prove_trace(
                trace,
                target / "bound",
                model="ownership",
                coverage=target / "ownership-plan.jsonl",
            )
        # Diagnose the changed lifetime separately from the unchanged plan.
        proof = target / "diagnosis"
        result = prove_trace(trace, proof, model="ownership")
        self.assertEqual((result.kind, result.step), ("stale_write", 28))
        replay = check_proof(
            proof,
            against=trace,
            model="ownership",
            expect="stale_write",
            require_formal=FORMAL,
            **TOOLS,
        )
        self.assertTrue(replay.ok, replay)
        self.assertEqual(replay.full_check, FORMAL)
