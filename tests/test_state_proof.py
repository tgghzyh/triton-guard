"""Generation tags alone can replay a failure without identifying its producer."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from triton_guard import check_lifetime, check_rollback, minimize, read_events
from triton_guard.certificates import _HEADER
from triton_guard.state_proof import state_goals, state_witness

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TestStateProof(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pages, self.write = self.bundle("lifetime", None)
        self.rounds, self.copy = self.bundle("rollback", EXAMPLES / "rollback.jsonl")

    def bundle(self, command, path):
        directory = self.root / command
        report = minimize(path, directory)
        self.assertEqual(report["command"], command)
        return list(read_events(directory / "trace.jsonl")), report["reduced"]

    def test_default_minimized_write(self):
        w = state_witness("lifetime", self.pages, self.write)
        self.assertEqual(
            w,
            dict(
                block=5,
                producer_index=0,
                retirement_index=1,
                current_index=2,
                failure_index=3,
                reuses=1,
                expected=2,
                actual=1,
            ),
        )
        source = state_goals("lifetime", w)
        self.assertIn("state_stale : 1 < 2", source)
        self.assertIn("state_reuses : Equal (1 + 1) 2", source)
        self.assertNotIn("r0", source)
        control = [*self.pages[:-1], dict(self.pages[-1], generation=2, request="r1")]
        self.assertTrue(check_lifetime(control).ok)
        with self.assertRaises(ValueError):
            state_witness("lifetime", control, self.write)

    def test_detach_share_two_reuses_and_tied_steps(self):
        alloc, release, reuse, write = self.pages
        events = [
            dict(alloc, block=7),
            dict(alloc, block=7, op="detach", target=5, target_generation=1),
            dict(alloc, op="share", request="r2"),
            release,
            dict(release, request="r2", op="detach", target=8, target_generation=1),
            reuse,
            dict(reuse, op="release"),
            dict(reuse, generation=3),
            write,
        ]
        w = state_witness("lifetime", events, check_lifetime(events).as_dict())
        self.assertEqual((w["producer_index"], w["retirement_index"]), (1, 4))
        self.assertEqual((w["current_index"], w["failure_index"]), (7, 8))
        self.assertEqual(w["reuses"], 2)
        self.assertIn("Equal (1 + 2) 3", state_goals("lifetime", w))
        events.pop(4)  # r2 is still a reader at the first reuse.
        with self.assertRaisesRegex(ValueError, "invalid page reuse"):
            state_witness("lifetime", events, self.write)

    def test_stale_write_without_the_old_writer(self):
        alloc, release, reuse, write = self.pages
        for history in (
            [reuse, write],
            [dict(alloc, request="r9"), dict(release, request="r9"), reuse, write],
        ):
            self.assertEqual(check_lifetime(history).as_dict(), self.write)
            with self.assertRaisesRegex(ValueError, "writer's allocation"):
                state_witness("lifetime", history, self.write)

    def test_reject_invalid_ownership_history(self):
        alloc, release, reuse, write = self.pages
        for bad in [
            [alloc, dict(release, request="r2"), reuse, write],
            [alloc, dict(alloc, op="share"), release, reuse, write],
            [alloc, release, dict(reuse, generation=3), write],
            [alloc, release, dict(release, op="read"), reuse, write],
            [
                alloc,
                dict(release, op="detach", target=5, target_generation=2),
                reuse,
                write,
            ],
            [
                alloc,
                dict(alloc, op="share", request="r1"),
                dict(alloc, op="release", request="r1"),
                dict(alloc, op="write"),
                release,
                reuse,
                write,
            ],
        ]:
            with self.subTest(events=bad), self.assertRaises(ValueError):
                state_witness("lifetime", bad, self.write)

    def test_slot_and_accepted_node(self):
        w = state_witness("rollback", self.rounds, self.copy)
        self.assertEqual(
            w,
            dict(
                row=1,
                capacity=8,
                node=2,
                slot=10,
                actual=7,
                expected=8,
                producer_index=0,
                current_index=2,
                resolution_index=3,
                failure_index=4,
                producer_nodes=4,
                current_nodes=4,
            ),
        )
        self.assertIn("state_slot : Equal (1 * 8 + 2) 10", state_goals("rollback", w))
        control = [*self.rounds[:-1], dict(self.rounds[-1], source_generation=8)]
        self.assertTrue(check_rollback(control).ok)
        with self.assertRaises(ValueError):
            state_witness("rollback", control, self.copy)

    def test_interleaved_rows_and_nonconsecutive_generations(self):
        old, reject, current, resolve, copy = self.rounds
        events = [
            dict(old, request="r9", generation=0),
            dict(old, row=2),
            dict(reject, request="r9", generation=0, accepted=[0]),
            dict(copy, step=4, request="r9", generation=0, source_generation=0, slot=8),
            current,
            dict(reject, step=5, row=2),
            resolve,
            dict(copy, source_generation=0),
        ]
        w = state_witness("rollback", events, check_rollback(events).as_dict())
        self.assertEqual((w["actual"], w["expected"]), (0, 8))
        self.assertEqual((w["current_index"], w["resolution_index"]), (4, 6))
        events[3]["source_generation"] = 1
        with self.assertRaisesRegex(ValueError, "earlier generation"):
            state_witness("rollback", events, self.copy)

    def test_stale_source_without_a_live_producer_slot(self):
        old, reject, *tail = self.rounds
        for prefix in (
            [],
            [dict(old, row=2), dict(reject, row=2)],
            [dict(old, parents=[-1, 0]), reject],
        ):
            history = prefix + tail
            self.assertEqual(check_rollback(history).as_dict(), self.copy)
            with self.assertRaisesRegex(ValueError, "older observed producer"):
                state_witness("rollback", history, self.copy)

    def test_corrupt_rounds_and_untrusted_fields(self):
        for i, fields in [
            (0, dict(step=7)),
            (0, dict(capacity=9)),
            (0, dict(parents=[-1, 1])),
            (1, dict(accepted=[0])),
            (1, dict(request="r7")),
            (1, dict(op="copy")),
            (2, dict(generation=7)),
            (2, dict(row=True)),
            (2, dict(extra="yes")),
            (3, dict(accepted=[1, 2])),
            (3, dict(accepted=[0, -1])),
            (3, dict(accepted=[0, 2.0])),
            (3, dict(accepted=[])),
            (4, dict(slot=11)),
            (4, dict(source_generation=None)),
            (4, dict(source_generation=9)),
            (4, dict(request="r0\nmalformed")),
        ]:
            history = self.rounds.copy()
            history[i] = history[i] | fields
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                state_witness("rollback", history, self.copy)

    def test_tampered_diagnostics_and_proof_inputs(self):
        for command, events, report in (
            ("lifetime", self.pages, self.write),
            ("rollback", self.rounds, self.copy),
        ):
            w = state_witness(command, events, report)
            for key in report:
                bad = dict(report)
                value = report[key]
                bad[key] = float(value) if isinstance(value, int) else "changed"
                with self.subTest(key=key), self.assertRaises(ValueError):
                    state_witness(command, events, bad)
            for bad in (
                w | {"actual": "1\nunsafe"},
                w | {"unexpected": 0},
                w | {"expected": True},
            ):
                with self.assertRaises(ValueError):
                    state_goals(command, bad)

    @unittest.skipUnless(os.getenv("ANTT_BIN"), "optional AnTT proof checker")
    def test_antt_rejects_wrong_order_and_slot(self):
        for command, events, finding, label, before, after in (
            ("lifetime", self.pages, self.write, "state_stale", "1 < 2", "2 < 2"),
            (
                "rollback",
                self.rounds,
                self.copy,
                "state_slot",
                "Equal (1 * 8 + 2) 10",
                "Equal (1 * 8 + 2) 11",
            ),
        ):
            case = self.root / f"proof-{command}"
            src = case / "src"
            src.mkdir(parents=True)
            (case / "antt-project.json").write_text(
                json.dumps({"name": "statechecks", "native-extensions": ["nat"]}),
                "utf-8",
            )
            source = (
                _HEADER
                + "\n"
                + state_goals(command, state_witness(command, events, finding))
            )
            path = src / "Lib.antt"
            path.write_text(source, encoding="utf-8", newline="\n")
            cmd = [os.environ["ANTT_BIN"], "check", "--no-cache", str(src)]
            subprocess.run(cmd, check=True, timeout=120)
            mutant = source.replace(f"{label} : {before}", f"{label} : {after}")
            self.assertNotEqual(mutant, source)
            path.write_text(mutant, encoding="utf-8", newline="\n")
            result = subprocess.run(
                cmd,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=120,
            )
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn(label, result.stdout)
            self.assertIn("the goal does not follow", result.stdout)
