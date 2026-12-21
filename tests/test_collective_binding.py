"""Mutation checks for the independent all-reduce evidence consumer."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from triton_guard import collectives
from triton_guard._collective_binding import bind_group


def group():
    traces = []
    for rank in range(3):
        rows = [dict(schema="all_reduce_sum/v1", rank=rank, world_size=3, group=5)]
        # Overlap two operations and reuse the first buffer. Different ranks
        # need not agree on buffer IDs or on the order of completions.
        for seq in range(3):
            buffer = 99 - rank - seq % 2
            rows.append(
                dict(
                    op="enqueue",
                    seq=seq,
                    buffer=buffer,
                    epoch=seq // 2,
                    key=2**32 - 1 - seq,
                    words=2**32 - 1,
                    dtype=("float16", "bfloat16", "float64")[seq],
                )
            )
            if seq == 1:
                for done in (0, 1) if rank else (1, 0):
                    rows.append(
                        dict(op="complete", seq=done, epoch=0, buffer=99 - rank - done)
                    )
        rows.append(dict(op="complete", seq=2, epoch=1, buffer=99 - rank))
        traces.append(rows)
    return traces


class TestCollectiveBinding(unittest.TestCase):
    def setUp(self):
        self.traces = group()
        self.report, self.calls, self.claims = collectives._derive_group(self.traces)

    def reject(self, calls, claims):
        # Even if the extractor revises both totals to match its output,
        # omitted or substituted obligations must not be accepted.
        report = replace(self.report, decisions=len(calls), claims=len(claims))
        with self.assertRaisesRegex(ValueError, "collective"):
            bind_group(self.traces, report, calls, claims)

    def test_every_decision_and_each_of_its_arguments(self):
        bind_group(self.traces, self.report, self.calls, self.claims)
        self.assertEqual(self.report.kind, "ok")
        for i, (cmd, args, answer) in enumerate(self.calls):
            with self.subTest(i=i, cmd=cmd):
                left, right = self.calls[:i], self.calls[i + 1 :]
                self.reject(left + right, self.claims)
                self.reject(left + [(cmd, args, answer ^ 1)] + right, self.claims)
                self.reject(left + [("unknown", args, answer)] + right, self.claims)
                for k, n in enumerate(args):
                    changed = (*args[:k], n ^ 1, *args[k + 1 :])
                    self.reject(left + [(cmd, changed, answer)] + right, self.claims)
        self.reject(self.calls + self.calls[-1:], self.claims)
        self.reject(self.calls[::-1], self.claims)

    def test_boolean_integer_coercion(self):
        for index, item in (
            (0, ("joined", (3, 3), 1)),
            (1, ("collective", self.calls[1][1], True)),
            (2, ("flight", (False, 0, 1, 1), 1)),
        ):
            changed = self.calls.copy()
            changed[index] = item
            self.assertEqual(self.calls, changed)
            self.reject(changed, self.claims)

    def test_claim_order_and_completeness(self):
        for i in range(len(self.claims)):
            with self.subTest(i=i):
                self.reject(self.calls, self.claims[:i] + self.claims[i + 1 :])
                changed = self.claims.copy()
                changed[i] = "Equal 91 91"
                self.reject(self.calls, changed)
        self.reject(self.calls, self.claims + self.claims[:1])
        self.reject(self.calls, self.claims[::-1])

    def test_first_fault_and_complete_digest(self):
        for index, change, kind in [
            (1, dict(words=0, dtype="int32", key=0, seq=3), "collective_mismatch"),
            (2, dict(buffer=98, epoch=2), "buffer_busy"),
            (3, dict(seq=1), "unmatched_completion"),
            (5, dict(epoch=0), "stale_epoch"),
            (6, None, "pending_collective"),
            (5, None, "collective_count"),
            (0, None, "collective_count"),
        ]:
            with self.subTest(kind=kind, index=index):
                traces = group()
                if change is None:
                    del traces[1][max(index, 1) :]
                else:
                    traces[1][index].update(change)
                report, calls, claims = collectives._derive_group(traces)
                self.assertEqual(report.kind, kind)
                bind_group(traces, report, calls, claims)
                for field, value in [
                    ("kind", "ok"),
                    ("step", False),
                    ("detail", "rank 2"),
                    ("model", "tickets"),
                    ("coverage_sha256", "0" * 64),
                    ("events", report.events + 1),
                    ("claims", report.claims - 1),
                    ("decisions", report.decisions + 1),
                ]:
                    with self.assertRaisesRegex(ValueError, "collective report"):
                        bind_group(
                            traces, replace(report, **{field: value}), calls, claims
                        )
                with self.assertRaisesRegex(ValueError, "trailing collective"):
                    bind_group(traces, report, calls + self.calls[-1:], claims)
                # Facts stop at the first failure. Later ranks still bind to
                # the digest so a changed suffix cannot be silently accepted.
                traces[2][-1]["epoch"] = 33
                with self.assertRaisesRegex(ValueError, "collective report"):
                    bind_group(traces, report, calls, claims)

    def test_missing_fence_stops_before_tool_lookup(self):
        short = self.calls[:-1]
        report = replace(self.report, decisions=len(short))
        with (
            patch.object(collectives, "_read_group", return_value=self.traces),
            patch.object(
                collectives, "_derive_group", return_value=(report, short, self.claims)
            ),
            patch.object(collectives, "formal_tools") as tools,
            patch.object(collectives, "_replay") as replay,
            self.assertRaisesRegex(ValueError, "missing collective decision"),
        ):
            collectives.check_collectives(".", world_size=3, require_formal=True)
        tools.assert_not_called()
        replay.assert_not_called()

    def test_one_extraction_and_two_input_reads(self):
        with (
            patch.object(collectives, "_read_group", return_value=self.traces) as read,
            patch.object(
                collectives, "_derive_group", wraps=collectives._derive_group
            ) as derive,
        ):
            result = collectives.check_collectives(".", world_size=3)
        self.assertTrue(result.ok)
        self.assertEqual(read.call_count, 2)
        derive.assert_called_once()
