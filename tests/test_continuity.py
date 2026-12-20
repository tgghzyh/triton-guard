import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from triton_guard import check_continuity, minimize, read_events, replay, verify_bundle
from triton_guard.cli import main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/page-changed.jsonl"


def batch(step, *rows, size=4, blocks=16):
    requests, starts, ends, pages = map(list, zip(*rows, strict=True))
    return dict(
        version=1,
        step=step,
        requests=requests,
        prefix_lengths=starts,
        lengths=ends,
        block_table=pages,
        block_size=size,
        num_blocks=blocks,
        slot_mapping=[
            table[t // size] * size + t % size
            for _, a, b, table in rows
            for t in range(a, b)
        ],
    )


def invoke(*args, data=""):
    out, err = io.StringIO(), io.StringIO()
    with (
        redirect_stdout(out),
        redirect_stderr(err),
        patch("sys.stdin", io.StringIO(data)),
    ):
        try:
            status = main(list(args))
        except SystemExit as exc:
            status = exc.code
    return status, out.getvalue(), err.getvalue()


class TestContinuity(unittest.TestCase):
    def test_recycled_page_is_only_a_finding_if_the_original_request_returns(self):
        events = list(read_events(ROOT / "examples/prefix-overwrite.jsonl"))
        self.assertTrue(replay(events).ok)
        self.assertTrue(check_continuity(events[:2]).ok)
        finding = check_continuity(events)
        self.assertEqual(
            (finding.kind, finding.request, finding.step, finding.previous_step),
            ("prefix_overwrite", "r0", 2, 0),
        )
        self.assertEqual(
            (finding.other_request, finding.write_step, finding.slot), ("r1", 1, 8)
        )
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "case"
            minimize(ROOT / "examples/prefix-overwrite.jsonl", dest, continuity=True)
            self.assertTrue(verify_bundle(dest).ok)
            subprocess.run(
                [sys.executable, "-B", "-S", "test_repro.py"],
                cwd=dest,
                capture_output=True,
                check=True,
            )

    def test_shared_prefix_overwrite_and_unaffected_neighbour(self):
        events = [
            batch(0, ("r0", 4, 5, [3, 4]), ("r1", 4, 5, [3, 5])),
            batch(1, ("r2", 1, 2, [3])),
            batch(2, ("r1", 5, 6, [3, 5])),
        ]
        result = check_continuity(events)
        self.assertEqual((result.kind, result.slot), ("prefix_overwrite", 13))
        events[1] = batch(1, ("r2", 2, 3, [5]))
        self.assertTrue(check_continuity(events).ok)

    def test_verify_rejects_mixed_continuity_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "case"
            report = minimize(
                ROOT / "examples/prefix-overwrite.jsonl", dest, continuity=True
            )
            report["original"] = check_continuity(read_events(EXAMPLE)).diagnostic()
            # Sorting puts "actual" before "kind". Overwrites have no "actual".
            (dest / "report.json").write_text(json.dumps(report, sort_keys=True))
            code, _, err = invoke("verify", str(dest))
            self.assertEqual(code, 2)
            self.assertIn("diagnostics disagree on kind", err)

    def test_minimize_does_not_skip_a_witness_append(self):
        events = [
            batch(0, ("r0", 0, 1, [1])),
            batch(1, ("r1", 0, 1, [2])),
            batch(2, ("r2", 0, 1, [3]), ("r1", 1, 2, [2])),
            batch(3, ("r1", 2, 3, [2])),
            batch(4, ("r0", 2, 3, [1])),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "capture.jsonl"
            src.write_text("\n".join(map(json.dumps, events)))
            dest = Path(tmp) / "case"
            minimized = minimize(src, dest, continuity=True)
            self.assertEqual(minimized["reduced"]["kind"], "prefix_length")
            self.assertTrue(verify_bundle(dest).ok)

    def test_consistent_single_batches_can_disagree_across_steps(self):
        self.assertTrue(replay(read_events(EXAMPLE)).ok)
        result = check_continuity(read_events(EXAMPLE))
        self.assertEqual(
            (result.kind, result.previous_step, result.step, result.request),
            ("page_changed", 4, 5, "r0"),
        )
        self.assertEqual(
            (result.logical_block, result.expected, result.actual), (0, 2, 5)
        )
        self.assertEqual(result.as_dict()["field"], "block_table")
        with self.assertRaisesRegex(ValueError, "logical block 0"):
            result.require_ok()

    def test_cached_start_reordering_pause_new_page_and_partial_prefix(self):
        events = [
            batch(17, ("r9", 4, 6, [3, 5]), ("r1", 5, 6, [3, 7])),
            batch(18, ("r1", 6, 10, [3, 7, 2])),
            batch(19, ("r1", 10, 11, [3, 7, 2]), ("r9", 6, 9, [3, 5, 4])),
        ]
        checked = check_continuity(iter(events))
        checked.require_ok()
        s = checked.summary
        self.assertEqual(s["first_prefix_lengths"], [4, 5])
        self.assertEqual(s["final_lengths"], [9, 11])
        self.assertEqual((s["shared_cached_pages"], s["rows"], s["slots"]), (1, 5, 11))
        self.assertIn("2 requests", str(checked))
        self.assertEqual(
            check_continuity(events[1:2]).summary["shared_cached_pages"], 0
        )

    def test_common_prefix_requires_same_physical_page_for_every_alias(self):
        rows = [("r0", 8, 9, [4, 5, 1]), ("r1", 8, 9, [4, 6, 2])]
        checked = check_continuity([batch(0, *rows), batch(1, ("r2", 8, 9, [7, 5, 3]))])
        self.assertTrue(checked.ok)
        self.assertEqual(checked.summary["shared_cached_pages"], 0)

    def test_prefix_gap_and_rewind(self):
        for start in [2, 4]:
            events = [batch(0, ("r0", 0, 3, [2])), batch(1, ("r0", start, 5, [2, 3]))]
            with self.subTest(start=start):
                report = check_continuity(events)
                self.assertEqual(
                    (report.kind, report.expected, report.actual),
                    ("prefix_length", 3, start),
                )

    def test_starts_at_arbitrary_step_and_requires_complete_fixed_pool(self):
        first = batch(3, ("r0", 0, 1, [1]))
        for key, value in [("step", 6), ("num_blocks", 15), ("block_size", 8)]:
            second = batch(4, ("r0", 1, 2, [1]), size=8 if key == "block_size" else 4)
            second[key] = value
            result = check_continuity([first, second])
            self.assertEqual((result.kind, result.field), ("incomplete", key))
            self.assertEqual(
                invoke(
                    "continuity", "-", data="\n".join(map(json.dumps, [first, second]))
                )[0],
                2,
            )
        with self.assertRaisesRegex(ValueError, "line 2"):
            check_continuity([first, first])
        with self.assertRaisesRegex(ValueError, "empty"):
            check_continuity([])

    def test_first_finding_but_validate_tail(self):
        events = list(read_events(EXAMPLE))
        bad = batch(6, ("r0", 5, 6, [5, 3]))
        bad["slot_mapping"] = [2]
        report = check_continuity(events + [bad])
        self.assertEqual(report.kind, "page_changed")
        self.assertEqual(report.summary["records"], 3)
        with self.assertRaisesRegex(ValueError, "line 4"):
            check_continuity(events + [bad, {}])
        self.assertEqual(check_continuity([bad]).diagnostic(), replay([bad]).as_dict())

    def test_tables_are_snapshotted_for_streaming_producers(self):
        def source():
            pages = [4]
            yield batch(0, ("r0", 0, 1, pages))
            pages[0] = 6
            yield batch(1, ("r0", 1, 2, pages))

        self.assertEqual(check_continuity(source()).kind, "page_changed")

    def test_raw_benchmark_traces(self):
        for case, slots in [("short", 890), ("boundary", 3160)]:
            directory = ROOT / "docs/results" / f"vllm-{case}"
            code, raw, err = invoke("audit-run", str(directory), "--json")
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(raw)["summary"]["slots"], slots)
            self.assertEqual(
                invoke("audit-run", "--example", case, "--json"), (code, raw, err)
            )
        self.assertEqual(invoke("audit-run", str(ROOT / "examples"))[0], 2)
        self.assertEqual(invoke("audit-run")[0], 2)
        self.assertEqual(invoke("audit-run", ".", "--example", "short")[0], 2)

    def test_cli_and_bundle_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "case"
            code, raw, err = invoke(
                "continuity", "-", "--json", data=EXAMPLE.read_text()
            )
            self.assertEqual((code, err), (1, ""))
            self.assertEqual(json.loads(raw)["actual"], 5)
            self.assertEqual(
                invoke("minimize", str(EXAMPLE), "--out", str(dest), "--continuity")[0],
                0,
            )
            self.assertTrue(verify_bundle(dest).ok)
            subprocess.run(
                [sys.executable, "-B", "-S", "test_repro.py"],
                cwd=dest,
                capture_output=True,
                check=True,
            )
            report = json.loads((dest / "report.json").read_text())
            self.assertEqual((report["rows_before"], report["rows_after"]), (4, 2))
            trace = dest / "trace.jsonl"
            events = list(read_events(trace))
            events[-1]["slot_mapping"][0] = 10
            trace.write_text("\n".join(map(json.dumps, events)))
            changed = verify_bundle(dest)
            self.assertEqual(changed.kind, "changed")
            self.assertIn("slot", str(changed))
            report["original"]["expected"] = True
            (dest / "report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "original"):
                verify_bundle(dest)

    def test_minimize_preserves_intervening_steps_and_discards_unrelated_history(self):
        events = [
            batch(0, ("r8", 0, 1, [7])),
            batch(1, ("r0", 0, 2, [2])),
            batch(2, ("r8", 1, 2, [7]), ("r3", 0, 2, [3])),
            batch(3, ("r0", 1, 2, [2])),
            batch(4, ("r3", 2, 3, [3])),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "trace"
            src.write_text("\n".join(map(json.dumps, events)))
            case = Path(tmp) / "case"
            report = minimize(src, case, continuity=True)
            self.assertEqual(report["events_after"], 3)
            self.assertEqual(report["rows_after"], 3)
            self.assertTrue(verify_bundle(case).ok)
            with self.assertRaisesRegex(ValueError, "recorded batch"):
                minimize(ROOT / "examples/lifetime.jsonl", case, continuity=True)
            other = Path(tmp) / "slot"
            info = minimize(
                ROOT / "examples/model-middle.jsonl", other, continuity=True
            )
            self.assertEqual(info["command"], "replay")
            self.assertTrue(verify_bundle(other).ok)

    def test_installed_prefix_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "resumed"
            code, raw, err = invoke(
                "minimize", "--continuity", "--out", str(case), "--json"
            )
            self.assertEqual((code, err), (0, ""))
            report = json.loads(raw)
            self.assertTrue(report["demo"])
            self.assertEqual(report["reduced"]["kind"], "prefix_overwrite")
            self.assertEqual(
                list(read_events(case / "trace.jsonl")),
                list(read_events(ROOT / "examples/prefix-overwrite.jsonl")),
            )
            self.assertTrue(verify_bundle(case).ok)
