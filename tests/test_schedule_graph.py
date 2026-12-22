"""Check the bounded scheduler search and ensure it notices bad transitions."""

import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", list(sys.path)):
    graph = runpy.run_path(str(ROOT / "ci/check_schedule_graph.py"))


class ScheduleGraphTests(unittest.TestCase):
    def test_complete_graph(self):
        report, calls = graph["explore"]()
        self.assertEqual(report["states"], 568)
        self.assertEqual(report["accepted"], 1912)
        self.assertEqual(report["rejected"], 23080)
        self.assertEqual(report["checked"], report["accepted"] + report["rejected"])
        self.assertEqual(report["max_steps_to_drain"], 6)
        self.assertEqual(report["terminal_states"], 9)
        self.assertEqual(set(report["per_action"]), set(graph["OPS"]))
        self.assertEqual(len(calls), len(set(calls)))
        self.assertTrue(
            {"kv_origin", "kv_consume", "kv_completion", "kv_visible"}
            <= {name for name, _, _ in calls}
        )

    def test_wrong_acceptance_and_wrong_rejection(self):
        state = graph["State"]()
        step = graph["transition"]
        machine = graph["_Machine"]()
        with patch.object(type(machine), "step", return_value=None):
            with self.assertRaisesRegex(ValueError, "unexpected successor"):
                step(machine, state, (1, 2, 0, 0))
        with patch.object(type(machine), "step", side_effect=ValueError("bad fence")):
            with self.assertRaisesRegex(ValueError, "unexpected rejection"):
                step(machine, state, (1, 0, 0, 0))

    def test_refuses_stale_publication_marker(self):
        step = graph["transition"]
        machine = graph["_Machine"]()
        state = graph["State"]()
        for action in ((1, 0, 0, 0), (1, 4, 1, 0), (1, 7, 1, 0)):
            state, machine = step(machine, state, action)
        machine.pages[1].stamp = 2  # allocation cannot produce data
        with self.assertRaisesRegex(ValueError, "producer not live"):
            graph["inspect"](machine)
