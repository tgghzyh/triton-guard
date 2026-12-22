"""Test the preemption probe independently of the proof implementation."""

import hashlib
import importlib.util
import io
import json
import os
import runpy
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "capture_preemption.py"
_PROBE = runpy.run_path(str(_EXAMPLE))
_CAPTURE, _WORKER = _PROBE["capture"], _PROBE["_Worker"]
_TORCH = unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "needs PyTorch"
)
_OPS = (
    "start preempt resume finish alloc share read write issue complete release".split()
)


class CapturePreemptionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "new probe"

    def _expected(self, events):
        """Host sets model the intended schedule without consulting tensors."""
        phases, holders, epochs, pending, receipts = {}, {}, {}, {}, set()
        result = []
        for seq, row in enumerate(events):
            self.assertEqual(
                set(row),
                {"seq", "op", "request", "block", "generation", "peer", "ticket"},
            )
            self.assertEqual(row["seq"], seq)
            for key, value in row.items():
                if key != "op":
                    self.assertTrue(type(value) is int and 0 <= value < 2**32)
            actor, block, stamp, peer, ticket = (
                row[key] for key in ("request", "block", "generation", "peer", "ticket")
            )
            op = row["op"]
            code = _OPS.index(op)
            self.assertGreater(actor, 0)
            self.assertEqual(bool(block), code >= 4)
            self.assertEqual(bool(stamp), code >= 4)
            self.assertEqual(bool(peer), op == "share")
            self.assertEqual(bool(ticket), op in ("issue", "complete"))
            if op == "start":
                self.assertNotIn(actor, phases)
                phases[actor] = 1
            elif op == "resume":
                self.assertEqual(phases[actor], 2)
                phases[actor] = 1
            else:
                self.assertEqual(phases[actor], 1)
            if op in ("preempt", "finish"):
                self.assertFalse(any(item[0] == actor for item in pending.values()))
                if op == "finish":
                    self.assertFalse(any(actor in refs for refs in holders.values()))
                phases[actor] = 2 if op == "preempt" else 3
            if block:
                refs = holders.setdefault(block, set())
                if op != "complete":
                    self.assertNotIn(block, pending)
                if op == "alloc":
                    self.assertFalse(refs)
                    epochs[block] = epochs.get(block, 0) + 1
                    refs.add(actor)
                self.assertEqual(epochs[block], stamp)
                self.assertIn(actor, refs)
                if op == "share":
                    self.assertEqual(phases[peer], 1)
                    self.assertNotIn(peer, refs)
                    refs.add(peer)
                if op == "release":
                    refs.remove(actor)
                if op in ("write", "issue"):
                    self.assertEqual(refs, {actor})
                if op == "issue":
                    self.assertNotIn(ticket, receipts)
                    receipts.add(ticket)
                    pending[block] = actor, stamp, ticket
                if op == "complete":
                    self.assertEqual(pending.pop(block), (actor, stamp, ticket))
            result.append(
                [
                    seq,
                    code,
                    actor,
                    block,
                    stamp,
                    peer,
                    ticket,
                    phases[actor],
                    len(holders.get(block, set())),
                    int(block in pending),
                ]
            )
        self.assertFalse(pending)
        self.assertFalse(any(holders.values()))
        self.assertEqual(set(phases.values()), {3})
        return result

    def test_schedule_exercises_overlap_sharing_and_reuse(self):
        events = _PROBE["_schedule"]()
        states = self._expected(events)
        self.assertEqual(len(states), 33)
        self.assertEqual(states[7][7:], [2, 0, 0])
        self.assertEqual(states[15][8], 2)  # Paused holder retained.
        self.assertEqual(states[17][8], 2)  # Same page after resume.
        self.assertEqual(states[23][3:5], [3, 2])
        for issue, callback in ((9, 13), (25, 27)):
            self.assertEqual(states[issue][-1], 1)
            self.assertEqual(states[callback][-1], 0)
            self.assertTrue(
                any(
                    row[3] != states[issue][3] and row[1] == 6
                    for row in states[issue + 1 : callback]
                )
            )

    def test_cuda_requires_explicit_single_device_before_import(self):
        for devices in ("", "0,1", "-1", "0junk"):
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=devices),
                self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"),
            ):
                _CAPTURE(self.out, "cuda")
            self.assertFalse(self.out.exists())

    @_TORCH
    def test_cpu_recording_and_threaded_writes(self):
        stream = io.StringIO()
        threads = []
        original = _WORKER._write

        def write(runtime, block, base):
            threads.append(threading.get_ident())
            original(runtime, block, base)

        with redirect_stdout(stream), patch.object(_WORKER, "_write", write):
            _CAPTURE(self.out, "cpu")
        published, summary = map(json.loads, stream.getvalue().splitlines())
        raw = (self.out / "plan.jsonl").read_bytes()
        self.assertEqual(published["plan_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(summary["device"], "cpu")
        self.assertEqual(len(threads), 4)
        self.assertEqual(sum(t != threading.get_ident() for t in threads), 2)
        plan = list(map(json.loads, raw.splitlines()))
        for key, expected in (("worker", plan), ("observer", self._expected(plan))):
            rows = (self.out / f"{key}.jsonl").read_bytes().splitlines()
            self.assertEqual(list(map(json.loads, rows)), expected)
        with self.assertRaises(FileExistsError):
            _CAPTURE(self.out, "cpu")

    @_TORCH
    def test_worker_generations_and_receipts_are_not_copied_from_plan(self):
        for index, key in ((23, "generation"), (13, "ticket")):
            out = self.out / key
            plan = _PROBE["_schedule"]()
            intended = plan[index][key]
            plan[index][key] += 1
            with (
                redirect_stdout(io.StringIO()),
                patch.dict(_CAPTURE.__globals__, _schedule=lambda rows=plan: rows),
                self.assertRaisesRegex(RuntimeError, "dispatch diverged"),
            ):
                _CAPTURE(out, "cpu")
            record = json.loads((out / "worker.jsonl").read_bytes().splitlines()[-1])
            state = json.loads((out / "observer.jsonl").read_bytes().splitlines()[-1])
            self.assertEqual(record[key], intended)
            self.assertEqual(state[4 if key == "generation" else 6], intended)

    @_TORCH
    def test_readback_detects_async_payload_damage(self):
        original = _WORKER._write

        def corrupt(runtime, block, base):
            original(runtime, block, base)
            if block == 2:
                runtime.cache[block, 1] += 1

        with (
            redirect_stdout(io.StringIO()),
            patch.object(_WORKER, "_write", corrupt),
            self.assertRaisesRegex(RuntimeError, "page 2 readback"),
        ):
            _CAPTURE(self.out, "cpu")
        self.assertEqual(len((self.out / "plan.jsonl").read_bytes().splitlines()), 33)
        self.assertEqual(
            len((self.out / "observer.jsonl").read_bytes().splitlines()), 13
        )
