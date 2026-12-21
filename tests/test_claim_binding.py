"""A true but irrelevant arithmetic goal must not certify the inputs."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from triton_guard import prove_trace, read_events
from triton_guard._claim_binding import bind_claims
from triton_guard.proof_suite import MODELS

ROOT = Path(__file__).resolve().parents[1]


class ClaimBindingTest(unittest.TestCase):
    def test_trivial_substitution_and_reordering_fail_before_export(self):
        with tempfile.TemporaryDirectory() as work:
            proof = Path(work) / "proof"
            for model, sample in (
                ("prefix", "prefix-model-bad"),
                ("speculation", "speculation-model"),
                ("ownership", "ownership-model-fault"),
                ("tickets", "tickets"),
            ):
                path = ROOT / "examples" / f"{sample}.jsonl"
                result = MODELS[model](list(read_events(path)))
                facts = result["goals"]
                for altered in (
                    ["Equal 0 0"],
                    ["Equal 0 0"] * len(facts),
                    list(reversed(facts)),
                    list(dict.fromkeys(facts)),
                ):
                    with (
                        self.subTest(model=model, count=len(altered)),
                        patch.dict(
                            MODELS,
                            {model: lambda _, value=dict(result, goals=altered): value},
                        ),
                        self.assertRaisesRegex(ValueError, "arithmetic obligation"),
                    ):
                        prove_trace(path, proof, model=model)
                    self.assertFalse(proof.exists())

    def test_required_occurrence_cannot_be_reused(self):
        call = ("owner_post", (2, 2, 1, 1, 1, 0, 1), True)
        fact = "Equal (2 + 0) (1 + 1)"
        with self.assertRaisesRegex(ValueError, "arithmetic obligation"):
            bind_claims([call, call], [fact])
        self.assertEqual(bind_claims([call, call], [fact, fact]), [fact, fact])

    def test_plan_obligations_are_in_the_checked_project(self):
        path = ROOT / "docs/results/cuda-history/vllm-negative.jsonl"
        with tempfile.TemporaryDirectory() as work:
            proof = Path(work) / "out"
            prove_trace(
                path,
                proof,
                model="prefix",
                coverage=ROOT / "examples/plans/prefix-negative.jsonl",
            )
            manifest = json.loads((proof / "manifest.json").read_text())
            text = (proof / "part-000/src/Lib.antt").read_text(encoding="utf-8")
            for name, args, value in manifest["calls"]:
                if name == "planned_row":
                    prior, _, _, start, end, _, _ = args
                    self.assertIn(
                        f": Equal ({value} + {start}) ({prior} + {end})\n", text
                    )
                elif name == "consume":
                    self.assertIn(f": Equal ({args[0]} + 1) {value}\n", text)
            self.assertGreater(
                len(manifest["claim_order"]), manifest["report"]["claims"]
            )
