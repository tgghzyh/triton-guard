import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from triton_guard import minimize, read_events
from triton_guard.cli import main
from triton_guard.verify import verify_bundle

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TestVerify(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.folder = self.root / "incoming case"
        self.report = self.folder / "report.json"
        self.trace = self.folder / "trace.jsonl"

    def invoke(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                status = main(["verify", str(self.folder), *args])
            except SystemExit as exc:
                status = exc.code
        return status, out.getvalue(), err.getvalue()

    def assert_invalid(self, reason):
        status, out, err = self.invoke("--json")
        self.assertEqual((status, out), (2, ""))
        self.assertIn(reason, err)
        self.assertNotIn("Traceback", err)

    def test_data_only_in_a_fresh_directory(self):
        for command, source in [
            ("lifetime", None),
            ("rollback", EXAMPLES / "rollback.jsonl"),
            ("replay", EXAMPLES / "vllm-trace.jsonl"),
        ]:
            with self.subTest(command=command):
                original = self.root / command
                info = minimize(source, original)
                self.folder.mkdir(exist_ok=True)
                for path in (self.report, self.trace):
                    path.write_bytes((original / path.name).read_bytes())
                result = verify_bundle(self.folder)
                self.assertTrue(result)
                result.require_ok()
                self.assertEqual(result.command, command)
                self.assertEqual(result.expected, info["reduced"])
                self.assertEqual(result.observed, result.expected)
                status, out, err = self.invoke("--json")
                self.assertEqual((status, err), (0, ""))
                self.assertEqual(json.loads(out), result.as_dict())
                self.assertEqual(set(self.folder.iterdir()), {self.report, self.trace})

    def test_ignores_all_executable_content(self):
        minimize(None, self.folder)
        for path in [
            self.folder / "triton_guard.py",
            self.folder / "test_repro.py",
            self.folder / "guard_snapshot" / "__init__.py",
            self.folder / "guard_snapshot" / "lifetime.py",
        ]:
            path.write_text(
                'raise RuntimeError("untrusted code executed")', encoding="utf-8"
            )

        def snapshot():
            return {p: p.read_bytes() for p in self.folder.rglob("*") if p.is_file()}

        before = snapshot()
        status, out, err = self.invoke()
        self.assertEqual((status, err), (0, ""))
        self.assertIn("REPRODUCED  lifetime  stale_write", out)
        self.assertEqual(snapshot(), before)

    def test_changed_slot_different_kind_and_clean_control(self):
        minimize(EXAMPLES / "vllm-trace.jsonl", self.folder)
        (event,) = read_events(self.trace)
        for slot, kind in [(17, "slot"), (-1, "bounds"), (12, "ok")]:
            with self.subTest(slot=slot):
                self.trace.write_text(
                    json.dumps(dict(event, slot_mapping=[slot])), "utf-8"
                )
                status, out, err = self.invoke("--json")
                self.assertEqual((status, err), (1, ""))
                report = json.loads(out)
                self.assertEqual(report["kind"], "changed")
                self.assertFalse(report["ok"])
                self.assertEqual(report["expected"]["actual"], 16)
                self.assertEqual(report["observed"]["kind"], kind)
                with self.assertRaisesRegex(ValueError, "CHANGED"):
                    verify_bundle(self.folder).require_ok()

    def test_release_and_development_report_versions(self):
        minimize(None, self.folder)
        data = json.loads(self.report.read_bytes())
        for value in ("3.0.0", "3.1.0.dev0", "3.1.0.dev12"):
            with self.subTest(version=value):
                data["version"] = value
                self.report.write_text(json.dumps(data), encoding="utf-8")
                verify_bundle(self.folder).require_ok()
        for value in ("3.1.0.dev", "3.1.0-dev0", "3.1.0.dev1/", "3.1.0.dev0\n"):
            with self.subTest(version=value):
                data["version"] = value
                self.report.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "package version"):
                    verify_bundle(self.folder)

    def test_truncated_and_missing_evidence(self):
        minimize(None, self.folder)
        lines = self.trace.read_text("utf-8").splitlines()
        self.trace.write_text("\n".join(lines[:-1]), "utf-8")
        self.assertEqual(self.invoke()[0], 1)
        self.trace.write_text(lines[-1], "utf-8")
        status, out, err = self.invoke("--json")
        self.assertEqual((status, err), (2, ""))
        self.assertEqual(json.loads(out)["kind"], "incomplete")

    def test_typed_report_fields_and_no_extensions(self):
        info = minimize(EXAMPLES / "vllm-trace.jsonl", self.folder)
        for update in [
            dict(command="exec"),
            dict(command=[]),
            dict(command="rollback"),
            dict(version=1),
            dict(extra="untrusted"),
            dict(demo=0),
            dict(limit_reached=1),
            dict(trials=False),
            dict(events_after=True),
            dict(events_after=2),
            dict(rows_before=0),
            dict(original=dict(info["original"], request="not-an-alias")),
            dict(original=dict(info["original"], actual=14)),
            dict(reduced=dict(info["reduced"], ok=0)),
            dict(reduced=dict(info["reduced"], row=False)),
            dict(reduced=dict(info["reduced"], step=True)),
            dict(reduced=dict(info["reduced"], actual=16.0)),
            dict(reduced=dict(info["reduced"], kind="incomplete")),
            dict(reduced=dict(info["reduced"], unexpected=1)),
        ]:
            with self.subTest(update=update):
                self.report.write_text(json.dumps(info | update), "utf-8")
                self.assert_invalid("report.json")

    def test_missing_and_duplicate_files_and_keys(self):
        self.assert_invalid("report.json")
        info = minimize(None, self.folder)
        raw = json.dumps(info)
        for payload in [
            "[]",
            "{}",
            "{",
            raw.replace('"ok": false', '"ok": false, "ok": false'),
        ]:
            self.report.write_text(payload, "utf-8")
            self.assert_invalid("report.json")
        self.report.write_text(raw, "utf-8")
        self.trace.write_text('{"step":0,"step":1}', "utf-8")
        self.assert_invalid("duplicate field")
        self.trace.write_bytes((EXAMPLES / "rollback.jsonl").read_bytes())
        self.assert_invalid("different trace types")
        self.trace.unlink()
        self.assert_invalid("trace.jsonl")

    def test_edge_diagnostics_from_real_checker_shapes(self):
        batch = next(read_events(EXAMPLES / "vllm-trace.jsonl"))
        opened, resolved, copied = list(read_events(EXAMPLES / "rollback.jsonl"))[2:]
        copied["source_generation"] = 8
        for label, events in [
            ("invalid_block", [dict(batch, block_table=[[-1, 5], [3]])]),
            ("missing_block", [dict(batch, block_table=[[1], [3]])]),
            ("wrong_request", [opened, dict(resolved, request="r7")]),
            ("node", [opened, dict(resolved, accepted=[-1])]),
            ("path", [opened, dict(resolved, accepted=[2])]),
            ("duplicate_resolve", [opened, resolved, resolved]),
            ("duplicate_copy", [opened, resolved, copied, copied]),
            ("rolled_back", [opened, dict(resolved, accepted=[]), copied]),
        ]:
            with self.subTest(label=label):
                path = self.root / "custom.jsonl"
                path.write_text("\n".join(map(json.dumps, events)), "utf-8")
                out = self.root / label
                minimize(path, out)
                result = verify_bundle(out)
                self.assertEqual(result.observed["kind"], label)
                result.require_ok()
