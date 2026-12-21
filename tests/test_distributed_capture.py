"""Test host-side ordering without requiring PyTorch, a rendezvous or a GPU."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from triton_guard.distributed_capture import AllReduceCapture


def tensor(start=90000, *, device="cpu", count=64, dtype="float32"):
    return SimpleNamespace(
        device=SimpleNamespace(type=device),
        layout="strided",
        requires_grad=False,
        is_quantized=False,
        is_nested=False,
        dtype=f"torch.{dtype}",
        numel=lambda: count,
        element_size=lambda: 4,
        is_contiguous=lambda: True,
        data_ptr=lambda: start,
    )


class CaptureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "rank-1.jsonl"
        self.work = Mock()
        self.work.wait.return_value = True
        self.dist = SimpleNamespace(
            get_backend=lambda pg: "gloo",
            get_rank=lambda pg: 1,
            get_world_size=lambda pg: 2,
            is_available=lambda: True,
            is_initialized=lambda: True,
            ReduceOp=SimpleNamespace(SUM="SUM"),
            all_reduce=Mock(return_value=self.work),
        )
        self.torch = SimpleNamespace(
            distributed=self.dist, is_tensor=lambda t: True, strided="strided"
        )
        fake = patch.dict(sys.modules, torch=self.torch)
        fake.start()
        self.addCleanup(fake.stop)

    def read(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_order_epoch_and_exact_schema(self):
        pg = object()
        x, y = tensor(), tensor(91000)
        with AllReduceCapture(self.path, group=15, process_group=pg) as capture:
            a = capture.enqueue(x, key=77)
            b = capture.enqueue(y, key=78)
            self.assertEqual(self.dist.all_reduce.call_count, 2)
            self.work.wait.assert_not_called()
            self.dist.all_reduce.assert_called_with(
                y, op="SUM", group=pg, async_op=True
            )
            b.wait()
            a.wait()
            c = capture.enqueue(x, key=79)
            with self.assertRaises(RuntimeError):
                a.wait()
            c.wait()
            self.assertFalse(self.path.exists())
        self.assertEqual(
            self.read(),
            [
                dict(schema="all_reduce_sum/v1", rank=1, world_size=2, group=15),
                dict(
                    op="enqueue",
                    seq=0,
                    key=77,
                    words=64,
                    dtype="float32",
                    buffer=0,
                    epoch=0,
                ),
                dict(
                    op="enqueue",
                    seq=1,
                    key=78,
                    words=64,
                    dtype="float32",
                    buffer=1,
                    epoch=0,
                ),
                dict(op="complete", seq=1, buffer=1, epoch=0),
                dict(op="complete", seq=0, buffer=0, epoch=0),
                dict(
                    op="enqueue",
                    seq=2,
                    key=79,
                    words=64,
                    dtype="float32",
                    buffer=0,
                    epoch=1,
                ),
                dict(op="complete", seq=2, buffer=0, epoch=1),
            ],
        )
        with self.assertRaises(RuntimeError):
            capture.enqueue(tensor(), key=80)

    def test_reject_aliases_and_bad_inputs_before_launch(self):
        with AllReduceCapture(self.path) as capture:
            first = capture.enqueue(tensor(), key=0)
            for bad, key in [
                (tensor(), 1),
                (tensor(90004), 1),
                (tensor(89996), 1),
                (tensor(91000), 0),
                (tensor(91000), False),
                (tensor(91000), 2**32),
                (tensor(91000), -1),
                (tensor(91000, count=0), 1),
                (tensor(91000, count=2**32), 1),
                (tensor(91000, dtype="bool"), 1),
                (tensor(91000, device="cuda"), 1),
            ]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    capture.enqueue(bad, key=key)
            self.assertEqual(self.dist.all_reduce.call_count, 1)
            first.wait()
            with self.assertRaisesRegex(ValueError, "overlapping"):
                capture.enqueue(tensor(90004), key=1)
            capture.enqueue(tensor(), key=1).wait()
        self.assertEqual(self.read()[-1]["epoch"], 1)

    def test_cuda_wait_must_be_observed_on_the_host(self):
        log = []
        self.dist.get_backend = lambda pg: "nccl"
        self.work.wait.side_effect = lambda: log.append("wait") or True
        event = SimpleNamespace(
            record=lambda stream: log.append(("record", stream)),
            synchronize=lambda: log.append("synchronize"),
        )
        self.torch.cuda = SimpleNamespace(
            device=lambda device: nullcontext(),
            Event=lambda: event,
            current_stream=lambda device: "current",
        )
        with AllReduceCapture(self.path) as capture:
            h = capture.enqueue(tensor(device="cuda"), key=77)
            self.assertFalse(log)
            h.wait()
            self.assertEqual(log, ["wait", ("record", "current"), "synchronize"])
        self.assertEqual(self.read()[-1]["op"], "complete")
        event.synchronize = Mock(side_effect=RuntimeError("device failed"))
        second = self.path.with_name("failure")
        with (
            self.assertRaisesRegex(RuntimeError, "device failed"),
            AllReduceCapture(second) as capture,
        ):
            capture.enqueue(tensor(device="cuda"), key=77).wait()
        self.assertFalse(second.exists())

    def test_missing_completion_failure_and_changed_storage_never_publish(self):
        with (
            self.assertRaisesRegex(RuntimeError, "every handle"),
            AllReduceCapture(self.path) as capture,
        ):
            capture.enqueue(tensor(), key=0)
        with (
            self.assertRaisesRegex(ValueError, "storage"),
            AllReduceCapture(self.path) as capture,
        ):
            x = tensor()
            pending = capture.enqueue(x, key=0)
            x.data_ptr = lambda: 98765
            pending.wait()
        self.work.wait.return_value = False
        with (
            self.assertRaisesRegex(RuntimeError, "Gloo"),
            AllReduceCapture(self.path) as capture,
        ):
            capture.enqueue(tensor(), key=0).wait()
        self.assertFalse(self.path.exists())

    def test_invalid_group_and_no_overwrites(self):
        with self.assertRaises(ValueError):
            AllReduceCapture(self.path, group=True)
        self.dist.get_rank = lambda pg: -1
        with self.assertRaisesRegex(ValueError, "rank"), AllReduceCapture(self.path):
            self.fail("nonmember entered")
        self.dist.get_rank = lambda pg: 1
        with self.assertRaises(FileExistsError), AllReduceCapture(self.path) as capture:
            capture.enqueue(tensor(), key=1).wait()
            self.path.write_text("original")
        self.assertEqual(self.path.read_text(), "original")
        with self.assertRaises(FileExistsError), AllReduceCapture(self.path):
            self.fail("existing capture overwritten")


@unittest.skipUnless(
    os.getenv("TRITON_GUARD_TEST_GLOO") == "1", "opt in to two local PyTorch workers"
)
class RealGlooTests(unittest.TestCase):
    def test_two_cpu_workers(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "sum"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    root / "examples/capture_collectives.py",
                    "--backend",
                    "gloo",
                    "--world-size",
                    "2",
                    "--out",
                    out,
                ],
                check=True,
                timeout=180,
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    OMP_NUM_THREADS="1",
                    PYTHONPATH=str(root / "src"),
                ),
            )
            self.assertEqual(
                {p.name for p in out.iterdir()}, {"rank-0.jsonl", "rank-1.jsonl"}
            )
            for rank in range(2):
                records = [
                    json.loads(line)
                    for line in (out / f"rank-{rank}.jsonl").read_text().splitlines()
                ]
                self.assertEqual(len(records), 7)
                self.assertEqual(records[0]["rank"], rank)
                self.assertEqual(
                    [e["key"] for e in records[1:] if e["op"] == "enqueue"],
                    [77, 78, 79],
                )
                self.assertEqual(
                    records[-1], dict(op="complete", seq=2, buffer=0, epoch=1)
                )
