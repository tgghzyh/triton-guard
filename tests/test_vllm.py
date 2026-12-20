import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from triton_guard.trace import TraceWriter, read_events, replay
from triton_guard.vllm import capture_vllm, capture_vllm_batch


class FullAttentionManager:
    pass


class Runner:
    def __init__(self, prepared):
        self.prepared = prepared
        self.pcp_manager = None
        self.dcp_size = 1
        self.group = SimpleNamespace(
            block_size=4,
            manager_cls=FullAttentionManager,
            uses_slot_mapping=True,
            host_resident=False,
            sliding_window_reach=0,
        )
        self.kv_cache_config = SimpleNamespace(
            num_blocks=8, kv_cache_groups=[self.group]
        )

    def prepare_attn(self, input_batch):
        return self.prepared


class TestVLLMCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("requires PyTorch for metadata fixtures") from None
        cls.torch = torch

    def setUp(self):
        t = self.torch.tensor
        self.batch = SimpleNamespace(
            num_reqs=2,
            num_tokens=4,
            fast_prefill=None,
            req_ids=["private-ID-B", "private-ID-A"],
            idx_mapping=t([1, 0]),
            query_start_loc=t([0, 3, 4, 4]),
            seq_lens=t([6, 1, 0]),
            positions=t([3, 4, 5, 0, 999]),
            # Deliberately wrong CPU upper bounds. Device values take priority.
            seq_lens_cpu_upper_bound=t([11, 12]),
            num_scheduled_tokens=[6, 7],
            input_ids=t([101, 102, 103, 104]),
        )
        self.table = t([[1, 5, 999], [3, 999, 999], [999, 999, 999]])
        self.slots = t([[7, 20, 21, 12, 999]])
        self.runner = Runner(((self.table,), self.slots))
        self.records = []

    def save(self, **fields):
        self.records.append(fields)
        return "saved"

    def capture(self):
        return capture_vllm_batch(
            self.runner, self.batch, self.runner.prepared, step=5, emit=self.save
        )

    def test_snapshot_only_the_gathered_live_data(self):
        self.assertEqual(self.capture(), "saved")
        self.table.zero_()
        self.slots.zero_()
        self.batch.req_ids.clear()
        self.assertEqual(
            self.records[0],
            dict(
                step=5,
                request_ids=["private-ID-B", "private-ID-A"],
                block_table=[[1, 5], [3]],
                lengths=[6, 1],
                prefix_lengths=[3, 0],
                block_size=4,
                num_blocks=8,
                slot_mapping=[7, 20, 21, 12],
            ),
        )

    def test_instance_scope_and_offline_failure(self):
        other = Runner(self.runner.prepared)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            with (
                TraceWriter(path) as writer,
                capture_vllm(self.runner, writer.capture, start_step=8),
            ):
                self.assertIs(
                    self.runner.prepare_attn(self.batch), self.runner.prepared
                )
                other.prepare_attn(self.batch)
                self.slots[0, 3] = 16
                self.runner.prepare_attn(input_batch=self.batch)
            self.assertNotIn("prepare_attn", vars(self.runner))
            self.assertNotIn("private-ID", path.read_text())
            events = list(read_events(path))
            self.assertEqual([r["step"] for r in events], [8, 9])
            report = replay(events)
            self.assertEqual(
                (report.step, report.request, report.kind), (9, "r1", "slot")
            )
            self.assertEqual((report.result.actual, report.result.expected), (16, 12))

    def test_restores_existing_override_on_error(self):
        def override(input_batch):
            return self.runner.prepared

        def fail(**fields):
            raise OSError("write failed")

        self.runner.prepare_attn = override
        with (
            self.assertRaisesRegex(OSError, "write failed"),
            capture_vllm(self.runner, fail),
        ):
            with (
                self.assertRaisesRegex(ValueError, "already"),
                capture_vllm(self.runner, fail),
            ):
                self.fail("a second hook must not be installed")
            self.runner.prepare_attn(self.batch)
        self.assertIs(self.runner.prepare_attn, override)

    def test_never_emits_unsupported_or_invalid_layouts(self):
        t = self.torch.tensor
        for obj, attr, value in [
            (self.runner, "dcp_size", 2),
            (self.runner, "pcp_manager", object()),
            (self.runner.kv_cache_config, "kv_cache_groups", [self.runner.group] * 2),
            (self.runner.group, "manager_cls", object),
            (self.runner.group, "host_resident", True),
            (self.runner.group, "sliding_window_reach", 12),
            (self.runner.group, "uses_slot_mapping", False),
            (self.batch, "req_ids", ["X", "X"]),
            (self.batch, "fast_prefill", object()),
            (self.batch, "idx_mapping", t([1, -1])),
            (self.batch, "seq_lens", t([1, 1])),
            (self.batch, "query_start_loc", t([0, 1, 3])),
            (self.batch, "positions", t([1, 2, 3, 0])),
            (self.runner, "prepared", ((self.table,), self.slots[0])),
            (self.runner, "prepared", ((self.table,), self.slots[:, :2])),
            (self.runner, "prepared", ((self.table,), self.slots.float())),
        ]:
            previous = getattr(obj, attr)
            setattr(obj, attr, value)
            with self.subTest(attr=attr), self.assertRaises((ValueError, TypeError)):
                self.capture()
            setattr(obj, attr, previous)
        self.table[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "null"):
            self.capture()
        self.assertEqual(self.records, [])
