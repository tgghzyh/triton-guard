import contextlib
import io
import itertools
import json
import unittest
from pathlib import Path

from triton_guard import check_rollback, sglang_verify_events
from triton_guard.cli import main
from triton_guard.speculative import check_speculative


def observation(op, **updates):
    base = dict(request="r0", row=1, step=5, generation=8, op=op)
    payload = {
        "verify": dict(parents=[-1, 0, 0, 2], capacity=8),
        "resolve": dict(accepted=[0, 2]),
        "copy": dict(slot=10, source_generation=8),
    }
    return base | payload[op] | updates


VERIFY = observation("verify")
RESOLVE = observation("resolve")
COPY = observation("copy")
ROUND = [VERIFY, RESOLVE, COPY]


class TestRollback(unittest.TestCase):
    def test_command(self):
        path = Path(__file__).resolve().parents[1] / "examples/rollback.jsonl"
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["rollback", str(path), "--json"]), 1)
        self.assertEqual(json.loads(output.getvalue())["kind"], "stale_source")

    def test_fixture_stale_at_correct_address(self):
        path = Path(__file__).resolve().parents[1] / "examples/rollback.jsonl"
        events = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
        self.assertTrue(
            check_speculative(
                parents=[events[2]["parents"]],
                accepted=[events[3]["accepted"]],
                capacity=8,
                cache_rows=[1],
                committed_slots=[events[4]["slot"]],
            )
        )
        check = check_rollback(iter(events))
        self.assertFalse(check)
        self.assertEqual(
            check.as_dict(),
            dict(
                kind="stale_source",
                step=5,
                request="r0",
                row=1,
                generation=8,
                node=2,
                slot=10,
                expected=8,
                actual=7,
                ok=False,
            ),
        )
        with self.assertRaisesRegex(ValueError, "STALE_SOURCE.*slot 10"):
            check.require_ok()
        events[-1]["source_generation"] = 8
        check_rollback(events).require_ok()

    def test_interleaved_rows_and_legitimate_reuse(self):
        other = [e | dict(request="r1", row=3) for e in ROUND]
        other[-1]["slot"] = 26
        schedule = [e for pair in zip(ROUND, other, strict=True) for e in pair]
        schedule += [e | dict(step=9, generation=13, request="r7") for e in ROUND]
        schedule[-1]["source_generation"] = 13
        self.assertTrue(check_rollback(schedule))
        late = COPY | dict(step=10)
        self.assertEqual(check_rollback([*schedule, late]).kind, "stale_generation")

    def test_reuse_explains_strict_advance_and_u32_exhaustion(self):
        rejected = [VERIFY, observation("resolve", accepted=[])]
        repeated = check_rollback([*rejected, VERIFY])
        self.assertEqual(repeated.expected, "a generation greater than 8")
        self.assertEqual(repeated.actual, 8)
        maximum = 2**32 - 1
        old = [e | {"generation": maximum} for e in rejected]
        stale = check_rollback([*old, observation("verify", generation=0)])
        self.assertEqual(stale.kind, "stale_generation")
        self.assertIn("u32 exhausted", str(stale))
        self.assertNotIn(str(maximum + 1), str(stale))
        # The general host replay still accepts wider counters.
        wide = [e | {"generation": maximum + 1} for e in rejected]
        self.assertTrue(check_rollback([*old, *wide]))

    def test_rejection_and_incorrect_source(self):
        rejected = [VERIFY, observation("resolve", accepted=[])]
        self.assertTrue(check_rollback(rejected))
        self.assertEqual(check_rollback([*rejected, COPY]).kind, "rolled_back")
        for slot, kind in [
            (8, "slot"),
            (9, "rolled_back"),
            (11, "rolled_back"),
            (12, "padding"),
            (2, "wrong_row"),
        ]:
            with self.subTest(slot=slot):
                result = check_rollback(
                    [VERIFY, RESOLVE, observation("copy", slot=slot)]
                )
                self.assertEqual(
                    (result.kind, result.expected, result.actual), (kind, 10, slot)
                )

    def test_path_order_and_identity(self):
        for events, kind in [
            ([VERIFY, observation("resolve", accepted=[0, 1, 3])], "path"),
            ([VERIFY, observation("resolve", accepted=[4])], "node"),
            ([*ROUND, COPY], "duplicate_copy"),
            ([*ROUND, RESOLVE], "duplicate_resolve"),
            ([*ROUND, VERIFY], "stale_generation"),
            ([VERIFY, observation("resolve", request="r2")], "wrong_request"),
            (
                [VERIFY, RESOLVE, observation("copy", source_generation=9)],
                "future_source",
            ),
        ]:
            with self.subTest(kind=kind):
                self.assertEqual(check_rollback(events).kind, kind)

    def test_incomplete_rounds(self):
        for events in [
            [COPY],
            [RESOLVE],
            [VERIFY],
            [VERIFY, RESOLVE],
            [VERIFY, COPY],
            [VERIFY, observation("resolve", generation=9)],
            [VERIFY, RESOLVE, observation("verify", generation=9)],
            [VERIFY, RESOLVE, observation("copy", source_generation=None)],
        ]:
            with self.subTest(events=events):
                self.assertEqual(check_rollback(events).kind, "incomplete")

    def test_first_missing_action_after_row_reuse(self):
        prior = [VERIFY, observation("resolve", accepted=[])]
        first = observation("verify", row=2, request="r1", step=6)
        for later in (6, 8):
            with self.subTest(later=later):
                second = observation("verify", request="r2", step=later, generation=9)
                result = check_rollback([*prior, first, second])
                self.assertEqual(
                    (
                        result.kind,
                        result.request,
                        result.row,
                        result.step,
                        result.expected,
                    ),
                    ("incomplete", "r1", 2, 6, "resolve"),
                )

    def test_resolve_starts_a_new_wait_even_within_one_step(self):
        other = observation("verify", request="r1", row=2)
        before = check_rollback([VERIFY, other, RESOLVE])
        after = check_rollback([VERIFY, RESOLVE, other])
        self.assertEqual((before.request, before.expected), ("r1", "resolve"))
        self.assertEqual((after.request, after.expected), ("r0", "copy"))

    def test_early_reuse_identifies_displaced_round(self):
        newer = observation("verify", request="r1", generation=9, step=9)
        for pending, expected, step in [
            ([VERIFY], "resolve", 5),
            ([VERIFY, observation("resolve", step=6)], "copy", 6),
        ]:
            with self.subTest(expected=expected):
                result = check_rollback([*pending, newer])
                self.assertEqual(
                    (
                        result.kind,
                        result.request,
                        result.generation,
                        result.step,
                        result.expected,
                        result.actual,
                    ),
                    ("incomplete", "r0", 8, step, expected, "verify"),
                )

    def test_malformed_traces_including_after_first_failure(self):
        for events in [
            [],
            [None],
            [VERIFY | {"prompt": "sensitive"}],
            [VERIFY | {"op": "bad"}],
            [observation("verify", capacity=False)],
            [observation("verify", parents=[0])],
            [observation("verify", capacity=3)],
            [observation("verify", row=-1)],
            [*ROUND, observation("verify", capacity=9, generation=9)],
            [observation("resolve", accepted="0")],
            [observation("copy", slot=-1)],
            [observation("verify", request="user/private")],
            [COPY, observation("copy", step=4)],
            [COPY, COPY | {"tokens": [1]}],
        ]:
            with (
                self.subTest(events=events),
                self.assertRaises((TypeError, ValueError)),
            ):
                check_rollback(events)

    def test_only_the_tagged_final_candidate_can_resume(self):
        for row, target, tag, slot in itertools.product(
            range(3), range(4), (6, 7, 8), range(16)
        ):
            # Linear draft accepts a prefix. Compute its final slot directly.
            start = dict(row=row, generation=7)
            events = [
                observation("verify", **start, parents=[-1, 0, 1, 2], capacity=5),
                observation("resolve", **start, accepted=list(range(target + 1))),
                observation("copy", **start, source_generation=tag, slot=slot),
            ]
            self.assertEqual(
                check_rollback(events).ok, tag == 7 and slot == row * 5 + target
            )


class TestSGLangAdapter(unittest.TestCase):
    def setUp(self):
        self.args = dict(
            step=5,
            requests=["r0", "r1"],
            generations=[8, 5],
            state_batch_indices=[6, -1],
            capacity=8,
            steps=4,
        )

    def test_explicit_rows_and_padding(self):
        events = sglang_verify_events(
            **self.args,
            retrieve_parent_token=[[0, -1, 0, 2], [-1] * 4],
            intermediate_state_indices=[1, -1],
        )
        self.assertEqual(events, [VERIFY])
        check_rollback([*events, RESOLVE, COPY]).require_ok()

    def test_implicit_linear_chain(self):
        self.assertEqual(
            sglang_verify_events(**self.args),
            [observation("verify", row=6, parents=[-1, 0, 1, 2])],
        )

    def test_malformed_batch(self):
        for update in [
            dict(steps=9),
            dict(requests=["r1"]),
            dict(generations=[-1, 2]),
            dict(intermediate_state_indices=[-1, 2]),
            dict(state_batch_indices=[1, 1]),
            dict(retrieve_parent_token=[[0] * 4]),
            dict(retrieve_parent_token=[[0], []]),
            dict(retrieve_parent_token=[[-1, 1, 0, 0], [-1] * 4]),
        ]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                sglang_verify_events(**(self.args | update))
