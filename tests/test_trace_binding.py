"""Cross-check the extraction boundary with independent scheduler expectations."""

import json
import os
import re
import shlex
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from triton_guard import check_proof, prove_trace, read_events
from triton_guard.cli import main
from triton_guard.proof_suite import MODELS, _batches, _decision

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "docs/results/cuda-history"
PLANS = ROOT / "examples/plans"
EXAMPLES = ROOT / "examples"


class BindingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.proof = self.root / "proof"

    def write(self, name, events):
        path = self.root / name
        path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        return path

    def test_same_plan_checks_both_actual_and_short_copy(self):
        plan = PLANS / "cow.jsonl"
        digests = set()
        for name, kind in (("clean", "ok"), ("short", "copy_mismatch")):
            trace = CAPTURES / f"cow-{name}.jsonl"
            proof = self.root / name
            report = prove_trace(trace, proof, model="ownership", coverage=plan)
            digests.add(report.coverage_sha256)
            self.assertEqual(report.kind, kind)
            self.assertEqual(len(report.coverage_sha256), 64)
            self.assertTrue(
                check_proof(
                    proof,
                    against=trace,
                    coverage=plan,
                    require_coverage=True,
                    expect=kind,
                ).ok
            )
            self.assertEqual(
                check_proof(proof, against=trace, expect=kind).binding, "changed"
            )
            manifest = json.loads((proof / "manifest.json").read_text())
            self.assertEqual(manifest["schema"], 3)
            self.assertEqual(
                manifest["calls"][-1], ["consume", [4, 5, 4, 2, 2, 2, 2], 5]
            )
        self.assertEqual(len(digests), 1)

    def test_underreported_width_requires_an_independent_plan(self):
        rows = list(read_events(CAPTURES / "cow-short.jsonl"))
        rows[-1]["words"] = 1
        for field in ("before", "retained", "copied"):
            rows[-1][field].pop()
        trace = self.write("cut", rows)
        unplanned = prove_trace(trace, self.root / "partial", model="ownership")
        self.assertEqual(unplanned.kind, "ok")
        self.assertIsNone(unplanned.coverage_sha256)
        with self.assertRaisesRegex(ValueError, "coverage mismatch at event 4"):
            prove_trace(
                trace, self.proof, model="ownership", coverage=PLANS / "cow.jsonl"
            )
        self.assertFalse(self.proof.exists())

    def test_missing_resume_or_whole_round(self):
        for model, name, fields, cutoff in (
            (
                "prefix",
                "prefix-model-bad",
                (
                    "step",
                    "requests",
                    "lengths",
                    "prefix_lengths",
                    "block_size",
                    "num_blocks",
                ),
                -1,
            ),
            ("speculation", "speculation-model", None, 2),
        ):
            rows = list(read_events(EXAMPLES / (name + ".jsonl")))
            schedule = [{k: e[k] for k in fields} if fields else e for e in rows]
            plan = self.write("plan", schedule)
            trace = self.write("cut", rows[:cutoff])
            self.assertEqual(
                prove_trace(trace, self.root / model, model=model).kind, "ok"
            )
            with self.assertRaisesRegex(ValueError, "coverage expected"):
                prove_trace(trace, self.proof, model=model, coverage=plan)

    def test_row_slices_bind_identity_and_order_not_just_total_width(self):
        rows = list(read_events(CAPTURES / "vllm-clean.jsonl"))
        plan = list(read_events(PLANS / "prefix-clean.jsonl"))
        # Two alias IDs established by the preceding events return together,
        # in reverse order. One consumes two slots, the other three.
        left, right = rows[2:4]
        merged = dict(left)
        for key in (
            "requests",
            "prefix_lengths",
            "lengths",
            "block_table",
            "slot_mapping",
        ):
            merged[key] = right[key] + left[key]
        schedule = {key: merged[key] for key in plan[2]}
        trace = self.write("batch", [*rows[:2], merged])
        coverage = self.write("plan", [*plan[:2], schedule])
        prove_trace(trace, self.proof, model="prefix", coverage=coverage)
        manifest = json.loads((self.proof / "manifest.json").read_text())
        self.assertEqual(
            manifest["calls"][-3:],
            [
                ["planned_row", [0, 0, 0, 10, 13, 10, 13], 3],
                ["planned_row", [3, 2, 2, 0, 2, 0, 2], 5],
                ["consume", [2, 3, 2, 2, 2, 5, 5], 3],
            ],
        )
        for mismatch in (
            dict(schedule, requests=list(reversed(schedule["requests"]))),
            dict(schedule, lengths=[12, 3]),
            dict(schedule, lengths=[14, 2], prefix_lengths=[11, 0]),
        ):
            self.write("plan", [*plan[:2], mismatch])
            with self.assertRaisesRegex(ValueError, "coverage mismatch at event 2"):
                prove_trace(trace, self.root / "bad", model="prefix", coverage=coverage)

    def test_gap_after_first_fault_and_same_file_are_not_coverage(self):
        rows = list(read_events(EXAMPLES / "lifetime.jsonl"))
        trace = self.write("history", rows)
        link = self.root / "hardlink"
        os.link(trace, link)
        for plan in (trace, link):
            with self.assertRaisesRegex(ValueError, "separate scheduler"):
                prove_trace(trace, self.proof, model="ownership", coverage=plan)
        rows.append({"op": "gap", "step": 100})
        with self.assertRaisesRegex(ValueError, "gap"):
            prove_trace(
                self.write("later", rows),
                self.proof,
                model="ownership",
                coverage=self.write("other", rows),
            )

    def test_plan_identity_order_and_json_types(self):
        rows = list(read_events(PLANS / "cow.jsonl"))
        for bad in (
            rows[1:2] + rows[:1] + rows[2:],
            [dict(rows[0], step=False), *rows[1:]],
            [dict(rows[0], generation=1.0), *rows[1:]],
            [*rows, rows[-1]],
        ):
            with self.assertRaisesRegex(ValueError, "coverage"):
                prove_trace(
                    CAPTURES / "cow-clean.jsonl",
                    self.proof,
                    model="ownership",
                    coverage=self.write("plan", bad),
                )
        duplicate = self.root / "duplicate"
        duplicate.write_text('{"step":1,"step":1}\n')
        with self.assertRaises(ValueError):
            prove_trace(
                CAPTURES / "cow-clean.jsonl",
                self.proof,
                model="ownership",
                coverage=duplicate,
            )

    def test_independent_consumer_rejects_changes_before_running_tools(self):
        for model, path, wrong_kind in (
            ("prefix", CAPTURES / "vllm-negative.jsonl", "page_changed"),
            ("ownership", CAPTURES / "cow-short.jsonl", "source_changed"),
            ("speculation", CAPTURES / "sglang-source-7.jsonl", "future_source"),
            ("tickets", EXAMPLES / "tickets-duplicate.jsonl", "wrong_ticket_block"),
        ):
            result = MODELS[model](list(read_events(path)))
            self.assertNotEqual(result["kind"], wrong_kind)
            calls = result["calls"]
            for changed in (
                dict(result, kind="ok", step=None),
                dict(result, kind=wrong_kind),
                dict(result, step=result["step"] + 1),
                dict(result, calls=calls[1:]),
                dict(result, calls=calls + [calls[0]]),
                dict(result, calls=[calls[1], calls[0], *calls[2:]]),
            ):
                with (
                    self.subTest(model=model),
                    patch.dict(MODELS, {model: lambda _, value=changed: value}),
                    self.assertRaises(ValueError),
                ):
                    prove_trace(path, self.proof, model=model)
                self.assertFalse(self.proof.exists())

    def test_manifest_retains_all_writes_and_repeated_decisions(self):
        trace = CAPTURES / "vllm-clean.jsonl"
        prove_trace(trace, self.proof, model="prefix")
        manifest = self.proof / "manifest.json"
        data = json.loads(manifest.read_text())
        slots = [n for row in read_events(trace) for n in row["slot_mapping"]]
        tail = data["calls"][-len(slots) :]
        self.assertEqual([n for cmd, _, n in tail if cmd == "slot"], slots)
        self.assertGreater(len(data["claim_order"]), data["report"]["claims"])
        self.assertEqual(len(set(data["claim_order"])), data["report"]["claims"])
        self.assertGreater(len(data["calls"]), len(set(map(str, data["calls"]))))
        data["claim_order"].pop()
        manifest.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
        with patch("triton_guard.proof_suite._invoke") as tool:
            checked = check_proof(self.proof, against=trace, rattle="/tool")
            self.assertEqual(checked.binding, "changed")
            tool.assert_not_called()

    def test_new_control_types(self):
        for name, args, answer in json.loads(
            (ROOT / "rattle/replay/model-cases.json").read_text()
        ):
            call = _decision(name, args, answer)
            _, outputs = next(_batches([call]))
            self.assertNotEqual(outputs[0], outputs[1])
            self.assertEqual(outputs[2], str(answer).lower())
        for name, args, answer in (
            ("advance", [0, 0, 0], True),
            ("owner_refs", [0] * 6, 1 << 64),
            ("extend", [1, 0, 0, 0], 1 << 32),
            ("newer", [1, 2], 1),
            ("commit", [1] * 10 + [1 << 64], 2),
            ("live_slot", [1 << 32, 2, 1, 0], True),
        ):
            with self.assertRaises(ValueError):
                _decision(name, args, answer)

    def test_one_rejection_control_per_library_function(self):
        library = (ROOT / "rattle/src/lib.rt").read_text(encoding="utf-8")
        controls = (ROOT / "rattle/check.sh").read_text(encoding="utf-8")
        functions = re.findall(r"^pub fn (\w+)\(", library, re.M)
        names = []
        for line in controls.splitlines():
            if not line.startswith("reject "):
                continue
            _, name, old, new = shlex.split(line)
            body = library.split(f"pub fn {name}(", 1)[1].split("\n}", 1)[0]
            self.assertEqual(body.splitlines().count(old), 1, name)
            self.assertNotEqual(old, new)
            names.append(name)
        self.assertCountEqual(names, functions)

    def test_cli_requires_a_plan_when_requested(self):
        trace = str(CAPTURES / "sglang-source-8.jsonl")
        plan = ["--coverage", str(PLANS / "sglang.jsonl")]
        model = ["--model", "speculation"]
        command = [
            "check-proof",
            str(self.proof),
            "--against",
            trace,
            *model,
            "--require-coverage",
            "--json",
        ]
        with redirect_stdout(StringIO()):
            self.assertEqual(
                main(["prove", trace, *model, "--out", str(self.proof), *plan]), 0
            )
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as failed:
            main(command)
        self.assertEqual(failed.exception.code, 2)
        with redirect_stdout(StringIO()) as stdout:
            self.assertEqual(main([*command, *plan]), 0)
        report = json.loads(stdout.getvalue())
        self.assertTrue(report["coverage_sha256"])
        self.assertFalse(report["full_check"])
