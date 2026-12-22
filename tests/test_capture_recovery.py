"""Exercise the local multi-process failover and replay its actual responses."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from triton_guard.recovery import check_recovery

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "capture_recovery.py"


class RecoveryCaptureTests(unittest.TestCase):
    def test_replica_restarts_without_uncommitted_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recording.json"
            argv = [sys.executable, "-B", "-S", str(SCRIPT), "--out", str(path)]
            result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                json.loads(result.stdout),
                dict(
                    backend="local-cpu",
                    worker_starts=4,
                    exit_code=23,
                    pending=22,
                    restored=[11],
                    readback=33,
                ),
            )
            raw = path.read_bytes()
            trace = json.loads(raw)
            events = trace["events"]
            self.assertEqual(
                [e["value"] for e in events if e["op"] == "commit"], [11, 33]
            )
            self.assertEqual(events[6], dict(op="crash", node=1))
            self.assertEqual(events[7]["voters"], [2, 3])
            self.assertEqual(events[-2]["log"], [11, 33])
            self.assertEqual(
                events[-1], dict(op="read", node=1, index=2, term=2, value=33)
            )

            options = {}
            if os.getenv("ANTT_BIN") and os.getenv("RATTLE_BIN"):
                options = dict(
                    require_formal=True,
                    antt=Path(os.environ["ANTT_BIN"]),
                    rattle=Path(os.environ["RATTLE_BIN"]),
                )
            report = check_recovery(
                path, expected_sha256=hashlib.sha256(raw).hexdigest(), **options
            )
            self.assertTrue(report["ok"])
            self.assertEqual(report["full_check"], bool(options))
            self.assertEqual(
                (report["events"], report["failures"], report["repairs"]), (13, 1, 1)
            )

            duplicate = subprocess.run(argv, capture_output=True, text=True, timeout=15)
            self.assertEqual(duplicate.returncode, 2)
            self.assertEqual(path.read_bytes(), raw)
            events[-2]["log"][-1] = 22
            path.write_text(json.dumps(trace), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "repair"):
                check_recovery(path)
