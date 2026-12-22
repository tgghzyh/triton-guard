"""Offline layer proofs using the same fake eager worker as the service tests."""

import json
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from triton_guard import proof_suite
from triton_guard import sglang_service as service
from triton_guard._sglang_worker import _instrument
from triton_guard.cli import main
from triton_guard.tools import Toolchain
from triton_guard.trace import read_events

if __package__:
    from . import test_sglang_service as worker
else:
    import test_sglang_service as worker


def capture(root, *, reuse=False):
    requests = service.prepare_service(root, reuse=reuse)
    allocator = worker.FIFOAllocator if reuse else worker.Allocator
    baseline = worker.Scheduler(allocator())
    observed = worker.Scheduler(allocator())
    for name, scheduler in (("baseline", baseline), ("observed", observed)):
        hooks = nullcontext()
        if name == "observed":
            (root / "armed").touch()
            hooks = _instrument(
                root,
                worker.Scheduler,
                worker.Runner,
                allocator,
                worker.Pool,
                reuse=reuse,
            )
        with hooks, (root / f"{name}.jsonl").open("xb") as stream:
            for request in requests:
                response = worker.generate(scheduler, request)
                stream.write(service._encode(service.http_result(request, response)))


def files(root):
    return {
        p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes())
        for p in root.rglob("*")
        if p.is_file()
    }


class LayerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "service"
        self.tools = Toolchain(Path("antt"), Path("rattle"))

    def test_cli_rebuilds_every_layer_even_for_equal_traces(self):
        capture(self.root)
        original = service.verify_service(self.root, create=True)
        self.assertNotIn("verified_layers", original)
        before = files(self.root)

        # Exercise real proof generation, coverage, reconstruction and binding.
        # Only replace the final call out to the two external tools.
        def replay(work, report, expect, calls, antt, rattle):
            self.assertEqual((antt, rattle), (self.tools.antt, self.tools.rattle))
            self.assertTrue(calls)
            return proof_suite.TraceVerification(
                report, expect, "matched", "passed", "passed"
            )

        with (
            patch.object(service, "formal_tools", return_value=nullcontext(self.tools)),
            patch.object(proof_suite, "_replay", side_effect=replay) as checker,
            patch.object(service, "prove_trace", wraps=service.prove_trace) as created,
            patch.object(service, "check_proof", wraps=service.check_proof) as checked,
            redirect_stdout(StringIO()) as stdout,
        ):
            self.assertEqual(
                main(
                    [
                        "check-sglang-service",
                        str(self.root),
                        "--all-layers",
                        "--json",
                        "--expected-sha256",
                        original["sha256"],
                    ]
                ),
                0,
            )
        result = json.loads(stdout.getvalue())
        self.assertTrue(result["formal"])
        self.assertEqual(result["verified_layers"], 28)
        self.assertEqual(result["distinct_prefix_traces"], 1)
        self.assertEqual(checker.call_count, 30)
        self.assertEqual(created.call_count, 28)
        self.assertEqual(checked.call_count, 30)
        self.assertEqual(len(result["layer_proofs"]), 28)
        for call in checked.call_args_list:
            self.assertIs(call.kwargs["require_formal"], True)
            self.assertIs(call.kwargs["require_coverage"], True)
        prefix = original["proofs"]["prefix"]
        for layer, row in enumerate(result["layer_proofs"]):
            self.assertEqual(row["layer"], layer)
            self.assertTrue(row["ok"] and row["full_check"])
            self.assertEqual(row["events"], 8)
            self.assertEqual(row["recording_sha256"], prefix["recording_sha256"])
            self.assertEqual(row["coverage_sha256"], prefix["coverage_sha256"])
            path = created.call_args_list[layer].args[0]
            self.assertNotIn(self.root, path.parents)
            self.assertFalse(path.exists())
        self.assertEqual(files(self.root), before)

    def test_extraction_reads_the_selected_write(self):
        # A valid service trial requires equal addresses, so exercise the
        # projection separately with deliberately distinguishable slot lists.
        event = {"table": [1, 2], "stores": [[i, [i + 3]] for i in range(28)]}
        for layer in range(28):
            row = service._prefix(event, {"step": 7}, layer)
            self.assertEqual(row["slot_mapping"], [layer + 3])
            self.assertEqual(row["block_table"], [[1, 2]])

    def test_tampered_last_layer_fails_before_replay(self):
        capture(self.root)
        service.verify_service(self.root, create=True)
        path = self.root / "worker.jsonl"
        rows = list(read_events(path))
        event = rows[3]
        self.assertEqual(event["step"], 1)
        with patch.object(service, "formal_tools") as tools:
            for actual in (99, True, 29.0):
                event["stores"][27][1] = [actual]
                path.write_bytes(b"".join(map(service._encode, rows)))
                for mode in (True, False):
                    with (
                        self.subTest(actual=actual, mode=mode),
                        self.assertRaises(ValueError) as error,
                    ):
                        service.verify_service(self.root, all_layers=mode)
                    self.assertIn(
                        f"step 1, layer 27 expected slots [29], observed slots [{actual}]",
                        str(error.exception),
                    )
            event["stores"][27] = [26, [29]]
            path.write_bytes(b"".join(map(service._encode, rows)))
            with self.assertRaisesRegex(ValueError, "step 1, layer 27"):
                service.verify_service(self.root, all_layers=True)
            tools.assert_not_called()

    def test_all_layers_is_read_only_and_never_infers_reuse(self):
        capture(self.root, reuse=True)
        before = files(self.root)
        with self.assertRaisesRegex(ValueError, "existing capture"):
            service.verify_service(self.root, reuse=True, all_layers=True, create=True)
        self.assertEqual(files(self.root), before)
        service.verify_service(self.root, reuse=True, create=True)
        with self.assertRaisesRegex(ValueError, "request plan"):
            service.verify_service(self.root, all_layers=True)
        with self.assertRaisesRegex(ValueError, "both"):
            service.verify_service(
                self.root, all_layers=True, reuse=True, antt=Path(__file__)
            )
        with (
            patch(
                "triton_guard.verification.verified_tools",
                side_effect=ValueError("missing"),
            ),
            redirect_stderr(StringIO()) as stderr,
            self.assertRaises(SystemExit) as exit_code,
        ):
            main(["check-sglang-service", str(self.root), "--reuse", "--all-layers"])
        self.assertEqual(exit_code.exception.code, 2)
        self.assertIn("tools install", stderr.getvalue())
        plan = self.root / "prefix-plan.jsonl"
        plan.write_bytes(b"".join(plan.read_bytes().splitlines(keepends=True)[:-1]))
        with self.assertRaisesRegex(ValueError, "prefix-plan"):
            service.verify_service(self.root, reuse=True, all_layers=True)

    def test_later_failure_or_missing_tool_run_cannot_pass(self):
        capture(self.root)
        service.verify_service(self.root, create=True)
        before = files(self.root)
        for pair in (("failed", "passed"), ("passed", "failed"), ("not_run", "passed")):
            outcomes = iter([("passed", "passed")] * 3 + [pair])

            def replay(work, report, expect, calls, antt, rattle, outcomes=outcomes):
                return proof_suite.TraceVerification(
                    report, expect, "matched", *next(outcomes)
                )

            with (
                self.subTest(pair=pair),
                patch.object(
                    service, "formal_tools", return_value=nullcontext(self.tools)
                ),
                patch.object(proof_suite, "_replay", side_effect=replay),
                self.assertRaisesRegex(ValueError, "SGLang layer 1 failed"),
            ):
                service.verify_service(self.root, all_layers=True)
        self.assertEqual(files(self.root), before)
