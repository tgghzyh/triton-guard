"""Run directory tests need neither a GPU nor an inference engine."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from triton_guard import audit_run


class TestRun(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "results.json"
        self.trace = self.root / "capture-0.jsonl"
        self.batch = dict(
            version=1,
            step=0,
            requests=["r0", "r1"],
            block_table=[[1], [2]],
            lengths=[1, 1],
            prefix_lengths=[0, 0],
            block_size=4,
            num_blocks=5,
            slot_mapping=[4, 8],
        )
        raw = (json.dumps(self.batch) + "\n").encode()
        pairs = []
        for i, (base, capture) in enumerate(((10, 12), (20, 30), (80, 72))):
            (self.root / f"capture-{i}.jsonl").write_bytes(raw)
            pairs.append(
                dict(
                    baseline_ms=base,
                    capture_ms=capture,
                    bytes=len(raw),
                    slots=2,
                    records=1,
                )
            )
        self.data = dict(
            requests_per_call=2,
            generated_tokens_per_call=2,
            identical_tokens=True,
            pairs=pairs,
            median_paired_overhead_pct=20.0,
            extra_field="accepted",
        )
        self.pair = pairs[0]

    def audit(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return audit_run(self.root)

    def test_old_run_median_of_ratios_and_totals(self):
        result = self.audit()
        self.assertTrue(result)
        result.require_ok()
        self.assertTrue(result.as_dict()["ok"])
        self.assertIn("metadata only", str(result))
        s = result.summary
        self.assertEqual(s["hashes_checked"], 0)
        self.assertEqual((s["requests"], s["records"], s["slots"]), (6, 3, 6))
        self.assertEqual(s["bytes"], self.pair["bytes"] * 3)
        self.assertEqual((s["baseline_median_ms"], s["capture_median_ms"]), (20, 30))
        self.assertAlmostEqual(s["median_paired_overhead_pct"], 20)
        self.data["median_paired_overhead_pct"] = 50
        self.assertEqual(self.audit().kind, "timing")

    def test_coverage_and_hash(self):
        self.pair.update(
            first_prefix_lengths=[0, 0],
            shared_cached_pages=0,
            max_batch_rows=2,
            sha256=hashlib.sha256(self.trace.read_bytes()).hexdigest(),
        )
        self.assertEqual(self.audit().summary["hashes_checked"], 1)
        for name, value in dict(
            records=2,
            slots=4,
            bytes=8,
            first_prefix_lengths=[1, 0],
            shared_cached_pages=1,
            max_batch_rows=1,
        ).items():
            with self.subTest(field=name):
                old, self.pair[name] = self.pair[name], value
                result = self.audit()
                self.assertEqual(result.kind, "metadata")
                self.assertIn(name, result.detail)
                self.pair[name] = old
        self.trace.write_bytes(self.trace.read_bytes().replace(b"r1", b"r2"))
        with self.assertRaisesRegex(ValueError, "capture-0.jsonl.*sha256"):
            self.audit().require_ok()

    def test_coverage_or_token_failure(self):
        self.data.update(requests_per_call=1)
        self.assertIn("requests", self.audit().detail)
        self.data.update(requests_per_call=2, identical_tokens=False)
        self.assertEqual(self.audit().kind, "tokens")

    def test_cached_prefix_and_final_lengths(self):
        # Two cached requests share page 3 and append two tokens each.
        self.batch.update(
            block_table=[[3, 1], [3, 2]],
            prefix_lengths=[4, 4],
            lengths=[6, 6],
            slot_mapping=[4, 5, 8, 9],
        )
        self.data.update(
            prompt_lengths=[5, 5],
            generated_tokens_per_call=4,
            engine=dict(block_size=4),
            sampling=dict(ignore_eos=True, max_tokens=2),
        )
        prefill = dict(self.batch, lengths=[5, 5], slot_mapping=[4, 8])
        decode = dict(self.batch, step=1, prefix_lengths=[5, 5], slot_mapping=[5, 9])
        raw = (json.dumps(prefill) + "\n" + json.dumps(decode)).encode()
        for i, pair in enumerate(self.data["pairs"]):
            (self.root / f"capture-{i}.jsonl").write_bytes(raw)
            pair.update(
                records=2,
                slots=4,
                bytes=len(raw),
                first_prefix_lengths=[4, 4],
                shared_cached_pages=1,
            )
        self.assertTrue(self.audit())
        self.data["engine"]["enable_prefix_caching"] = False
        self.assertIn("enable_prefix_caching", self.audit().detail)
        self.data["engine"]["enable_prefix_caching"] = True
        self.assertTrue(self.audit())
        self.data["prompt_lengths"] = [4, 6]
        self.assertIn("final_lengths", self.audit().detail)
        self.data["prompt_lengths"] = [5, 6]
        self.assertIn("writes", self.audit().detail)
        self.data["engine"]["block_size"] = 8
        self.assertIn("block_size", self.audit().detail)

    def test_zero_length_row_cannot_replace_a_missing_decode(self):
        # Two rows per step and four total writes, but only r0 appends twice.
        first = dict(self.batch, lengths=[1, 2], slot_mapping=[4, 8, 9])
        last = dict(
            self.batch, step=1, prefix_lengths=[1, 2], lengths=[2, 2], slot_mapping=[5]
        )
        raw = (json.dumps(first) + "\n" + json.dumps(last)).encode()
        self.trace.write_bytes(raw)
        self.pair.update(bytes=len(raw), records=2, slots=4)
        self.data.update(
            prompt_lengths=[1, 1],
            generated_tokens_per_call=4,
            sampling=dict(ignore_eos=True, max_tokens=2),
        )
        self.assertIn("too few captured appends", self.audit().detail)

    def test_fixed_sampling_requires_expected_token_count(self):
        self.data.update(sampling=dict(ignore_eos=True, max_tokens=2))
        self.assertIn("generated_tokens_per_call", self.audit().detail)
        self.data["sampling"]["ignore_eos"] = False
        self.assertTrue(self.audit())

    def test_legacy_run_bounds_generation_by_captured_writes(self):
        self.data["generated_tokens_per_call"] = 1_000_000
        result = self.audit()
        self.assertEqual((result.kind, result.file), ("metadata", self.trace.name))
        self.assertIn("generated_tokens_per_call", result.detail)

    def test_engine_limits_against_observed_batches(self):
        self.data["engine"] = dict(
            max_num_seqs=2, max_num_batched_tokens=2, max_model_len=1
        )
        self.assertTrue(self.audit())
        for key in ("max_num_seqs", "max_num_batched_tokens"):
            with self.subTest(key=key):
                self.data["engine"][key] = 1
                self.assertIn(f"engine.{key}", self.audit().detail)
                self.data["engine"][key] = 2
        self.batch.update(prefix_lengths=[1, 0], lengths=[2, 1], slot_mapping=[5, 8])
        raw = json.dumps(self.batch).encode()
        self.trace.write_bytes(raw)
        self.pair["bytes"] = len(raw)
        self.assertIn("engine.max_model_len", self.audit().detail)

    def test_invalid_optional_limits(self):
        for section, key, value in [
            ("engine", "max_model_len", True),
            ("engine", "enable_prefix_caching", 0),
            ("engine", "max_num_seqs", -1),
            ("engine", "max_num_batched_tokens", 0),
            ("sampling", "ignore_eos", "yes"),
            ("sampling", "max_tokens", -50),
        ]:
            self.data[section] = {key: value}
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                self.audit()
            self.data.pop(section)

    def test_prefix_run_requires_actual_prefix_hits(self):
        self.data["case"] = "prefix"
        self.assertIn("shared cached tokens", self.audit().detail)

    def test_gap_is_incomplete(self):
        later = dict(self.batch, step=2)
        self.trace.write_text(
            json.dumps(self.batch) + "\n" + json.dumps(later), encoding="utf-8"
        )
        self.assertEqual(self.audit().kind, "incomplete")

    def test_trace_error_and_invalid_tail(self):
        self.batch["slot_mapping"][1] = 9
        self.trace.write_text(json.dumps(self.batch), encoding="utf-8")
        result = self.audit()
        self.assertFalse(result)
        self.assertEqual(result.file, self.trace.name)
        self.assertIn("slot", str(result).lower())
        (self.root / "capture-2.jsonl").write_text("bad", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "capture-2.jsonl.*line 1"):
            self.audit()

    def test_missing_and_extra_files(self):
        self.assertEqual(audit_run(self.root).kind, "incomplete")
        extra = self.root / "capture-3.jsonl"
        extra.touch()
        self.assertEqual(self.audit().file, extra.name)
        extra.unlink()
        self.trace.unlink()
        result = self.audit()
        self.assertEqual((result.kind, result.file), ("incomplete", self.trace.name))
        self.trace.mkdir()
        self.assertEqual(self.audit().kind, "incomplete")

    def test_bad_report(self):
        self.path.write_text('{"a":0,"a":1}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "results.json.*duplicate field"):
            audit_run(self.root)
        for key, value in [
            ("baseline_ms", 0),
            ("capture_ms", -2),
            ("baseline_ms", True),
            ("capture_ms", float("inf")),
            ("baseline_ms", float("nan")),
            ("capture_ms", 10**400),
            ("bytes", True),
            ("sha256", "invalid"),
            ("first_prefix_lengths", [0, False]),
            ("records", 1.0),
        ]:
            with self.subTest(field=key, value=value):
                self.data["pairs"][0] = dict(self.pair, **{key: value})
                with self.assertRaisesRegex(ValueError, "results.json.*" + key):
                    self.audit()
        self.data["pairs"] = []
        with self.assertRaisesRegex(ValueError, "pairs"):
            self.audit()
