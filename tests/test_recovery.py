"""Adversarial histories for the fixed-membership KV metadata checker."""

import argparse
import hashlib
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from triton_guard import recovery as rec


def elect(leader=1, voters=(1, 2, 3), term=1):
    return dict(op="elect", term=term, leader=leader, voters=list(voters))


def event(op, node=1, index=1, value=17, term=1):
    entry = dict(op=op, term=term, index=index, value=value)
    if op != "commit":
        entry["node"] = node
    return entry


def crash(node):
    return dict(op="crash", node=node)


def repair(node, *log, source=1, term=1):
    return dict(op="repair", node=node, source=source, term=term, log=list(log))


E = elect()
P = event("propose")
A = event("ack", 2)
B = event("ack", 3)
C = event("commit")
FULL = [E, P, A, B, C]
PARTIAL = [E, P, A, C]
U32 = 2**32 - 1


def cli(*args):
    parser = argparse.ArgumentParser()
    rec.register_recovery(parser.add_subparsers(required=True))
    return rec.run_recovery(parser.parse_args(["recovery", *args]))


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "recovery.json"

    def write(self, events, members=3):
        self.path.write_bytes(json.dumps(dict(members=members, events=events)).encode())
        return self.path

    def replay(self, events, members=3, **options):
        return rec.check_recovery(self.write(events, members), **options)

    def rejects_last(self, events, members=3):
        # Require failure on this specific event. An invalid final state
        # alone would also fail for most prefixes used in these tests.
        with self.assertRaisesRegex(ValueError, rf"event {len(events)}\b"):
            self.replay(events, members)

    def test_builtin_replay_and_cli(self):
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(cli("--example", "--json"), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result, rec.check_recovery())
        self.assertTrue(result["ok"])
        self.assertFalse(result["full_check"])
        self.assertEqual(
            (
                result["events"],
                result["commits"],
                result["dropped"],
                result["failures"],
                result["repairs"],
            ),
            (14, 2, 1, 1, 2),
        )
        self.write(FULL)
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(cli(str(self.path)), 0)
        self.assertIn("1 commit", out.getvalue())
        for args in [[], ["--example", str(self.path)]]:
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                cli(*args)

    def test_all_election_subsets_to_five_members(self):
        for n in range(1, 6):
            group = range(1, n + 1)
            for k in range(n + 1):
                for voters in combinations(group, k):
                    first = elect(voters=voters)
                    with self.subTest(n=n, voters=voters):
                        if 1 not in voters or k * 2 <= n:
                            self.rejects_last([first], n)
                        else:
                            history = [
                                first,
                                P,
                                *(event("ack", i) for i in group if i != 1),
                                C,
                            ]
                            self.assertTrue(self.replay(history, n)["ok"])

    def test_all_commit_subsets_and_retransmissions_to_five_members(self):
        for n in range(1, 6):
            group = range(1, n + 1)
            followers = range(2, n + 1)
            for count in range(n):
                for voters in combinations(followers, count):
                    with self.subTest(n=n, voters=voters):
                        # Every follower retransmits. The leader votes implicitly.
                        history = [
                            elect(voters=group),
                            P,
                            *(event("ack", i) for i in voters for _ in range(2)),
                            C,
                        ]
                        if 2 * (1 + count) <= n:
                            self.rejects_last(history, n)
                        else:
                            history.extend(
                                repair(i, 17) for i in followers if i not in voters
                            )
                            self.assertTrue(self.replay(history, n)["ok"])

    def test_invalid_election_certificates_and_nonmonotonic_terms(self):
        for voters in ([1, 1, 2], [1, 2, 2], [2, 3], [], [1, 4], [1, False]):
            self.rejects_last([elect(voters=voters)])
        self.rejects_last([E, E])
        self.rejects_last([elect(term=3), elect(term=2)])
        self.rejects_last([crash(3), E])
        self.rejects_last([*PARTIAL, elect(2, [2, 3], 2)])

    def test_invalid_event_order_and_indices(self):
        for history in [
            [P],
            [E, A],
            [E, C],
            [E, event("drop", 2)],
            [E, event("propose", 2)],
            [E, event("propose", index=2)],
            [E, P, P],
            [E, P, event("ack", 1)],
            [E, P, event("ack", 2, index=2)],
            [E, P, A, event("ack", 2, value=18)],
            [E, P, A, event("commit", index=2)],
            [E, P, A, event("commit", value=18)],
            [*FULL, C],
            [*FULL, P],
            [*FULL, A],
            [*FULL, event("propose", index=3)],
            [*FULL, event("read", index=2)],
            [E, P, A, event("read")],
            [E, crash(2), crash(2)],
        ]:
            with self.subTest(history=history):
                self.rejects_last(history)

    def test_drop_loses_a_vote_and_retry_can_ack(self):
        loss = event("drop", 2)
        self.rejects_last([E, P, loss, C])
        self.rejects_last([E, P, A, loss])
        self.rejects_last([E, P, event("drop", 2, index=2)])
        self.rejects_last([E, P, event("drop", 2, value=22)])
        report = self.replay([E, P, loss, A, B, C])
        self.assertEqual(report["dropped"], 1)
        self.assertEqual(report["commits"], 1)

    def test_follower_crash_withdraws_its_vote(self):
        self.rejects_last([E, P, A, crash(2), C])
        self.rejects_last([E, P, crash(2), A])
        self.rejects_last([E, P, A, crash(2), repair(2), C])
        report = self.replay([E, P, A, crash(2), B, C, repair(2, 17)])
        self.assertEqual((report["failures"], report["repairs"]), (1, 1))

    def test_pre_crash_ack_cannot_reenter_an_open_proposal(self):
        for prior in ([], [A]):
            with self.subTest(delivered=bool(prior)):
                self.rejects_last([E, P, *prior, crash(2), repair(2), A])

    def test_node_can_vote_on_the_next_index_or_new_term(self):
        retired = [E, P, A, crash(2), repair(2)]
        next_index = [
            event("propose", index=2),
            event("ack", 2, index=2),
            event("ack", 3, index=2),
            event("commit", index=2),
        ]
        result = self.replay([*retired, B, C, repair(2, 17), *next_index])
        self.assertEqual(result["commits"], 2)
        new_term = [
            elect(term=2),
            event("propose", term=2),
            event("ack", 2, term=2),
            event("ack", 3, term=2),
            event("commit", term=2),
        ]
        result = self.replay([*retired, *new_term])
        self.assertEqual((result["commits"], result["term"]), (1, 2))

    def test_leader_crash_requires_new_election_and_fresh_votes(self):
        crashed = [E, P, A, crash(1)]
        for stale in (C, B, repair(1, source=2), event("read", 2)):
            self.rejects_last([*crashed, stale])
        fresh = [*crashed, elect(2, [2, 3], 2), event("propose", 2, term=2)]
        self.rejects_last([*fresh, event("commit", term=2)])
        self.rejects_last([*fresh, B])
        self.rejects_last([*fresh, event("ack", 3, term=2), C])
        report = self.replay(
            [
                *fresh,
                event("ack", 3, term=2),
                event("commit", term=2),
                repair(1, 17, source=2, term=2),
            ]
        )
        self.assertEqual(report["commits"], 1)

    def test_new_election_fences_every_old_message_type(self):
        base = [*FULL, elect(2, term=7)]
        stale = [
            event("propose", 2, index=2),
            event("read", 2),
            repair(3, 17, source=2),
        ]
        for e in stale:
            self.rejects_last([*base, *([crash(3)] if e["op"] == "repair" else []), e])
        pending = [*base, event("propose", 2, index=2, term=7)]
        for op in ("ack", "drop"):
            self.rejects_last([*pending, event(op, 3, index=2)])
        self.rejects_last(
            [*pending, event("ack", 3, index=2, term=7), event("commit", index=2)]
        )
        self.rejects_last([*pending, event("ack", 3, index=2, term=8)])

    def test_committed_history_survives_repeated_leadership_changes(self):
        history = [
            *FULL,
            crash(1),
            elect(2, [2, 3], 3),
            repair(1, 17, source=3, term=3),
            event("propose", 2, 2, 18, 3),
            event("ack", 1, 2, 18, 3),
            event("ack", 3, 2, 18, 3),
            event("commit", 2, 2, 18, 3),
            elect(3, term=8),
            event("read", 1, 1, 17, 8),
            event("read", 3, 2, 18, 8),
        ]
        self.assertEqual(self.replay(history)["term"], 8)
        self.rejects_last([*history, event("read", 3, 1, 18, 8)])
        self.rejects_last([*history, event("propose", 3, 1, 18, 8)])

    def test_stale_replica_cannot_vote_read_ack_or_supply_repair(self):
        self.rejects_last([*PARTIAL, event("read", 3)])
        # Replica 3 still has slot 1. Missing slot 2 disqualifies even
        # a read of the older, locally available committed entry.
        self.rejects_last(
            [
                *FULL,
                event("propose", index=2),
                event("ack", 2, index=2),
                event("commit", index=2),
                event("read", 3, index=1),
            ]
        )
        self.rejects_last([*PARTIAL, elect(3, term=2)])
        self.rejects_last(
            [*PARTIAL, event("propose", index=2), event("ack", 3, index=2)]
        )
        self.rejects_last([*PARTIAL, crash(2), repair(2, 17, source=3)])
        self.rejects_last([*FULL, crash(3), event("read", 3)])
        self.rejects_last([*FULL, crash(2), crash(3), repair(3, 17, source=2)])

    def test_repair_needs_distinct_source_and_the_full_committed_log(self):
        history = [
            *PARTIAL,
            event("propose", index=2, value=19),
            event("ack", 2, index=2, value=19),
            event("commit", index=2, value=19),
        ]
        for log in ([], [17], [17, 18], [18, 19], [19, 17], [17, 19, 20]):
            with self.subTest(log=log):
                self.rejects_last([*history, repair(3, *log)])
        self.rejects_last([*history, repair(3, 17, 19, source=3)])
        self.rejects_last([*history, repair(2, 17, 19)])
        valid = [
            *history,
            repair(3, 17, 19, source=2),
            event("read", 3, index=2, value=19),
        ]
        self.assertTrue(self.replay(valid)["ok"])
        self.rejects_last([*valid, repair(3, 17, 19)])

    def test_final_state_requires_a_commit_and_all_replicas_current(self):
        for history in (
            [E],
            [E, P, A],
            PARTIAL,
            [*FULL, crash(2)],
            [*FULL, event("propose", index=2)],
        ):
            with self.subTest(history=history), self.assertRaises(ValueError):
                self.replay(history)

    def test_numeric_and_structural_validation(self):
        for n in (True, 0, -1, 1.0, 4097, None):
            with self.assertRaises(ValueError):
                self.replay(FULL, n)
        for invalid in (
            [],
            [E] * 4097,
            None,
            "events",
            [None],
            [{"op": "inject"}],
            [dict(E, extra=0)],
            [{"op": "crash"}],
        ):
            with self.assertRaises(ValueError):
                self.replay(invalid)
        for value in (True, 0, -1, U32 + 1, 1.0, None, "1", []):
            self.rejects_last([E, dict(P, value=value)])
            self.rejects_last([E, dict(P, index=value)])
            self.rejects_last([dict(E, term=value)])
            self.rejects_last([*PARTIAL, repair(3, value)])
        for node in (0, 4, True, None):
            self.rejects_last([dict(E, leader=node)])
            self.rejects_last([E, crash(node)])
            self.rejects_last([*PARTIAL, repair(3, 17, source=node)])
        self.rejects_last([dict(E, voters=1)])
        self.rejects_last([*PARTIAL, dict(repair(3), log=17)])
        max_trace = [
            elect(voters=[1], term=U32),
            event("propose", value=U32, term=U32),
            event("commit", value=U32, term=U32),
        ]
        self.assertTrue(self.replay(max_trace, 1)["ok"])

    def test_duplicate_keys_file_limit_digest_and_mid_replay_changes(self):
        valid = self.write(FULL).read_bytes()
        for raw, reason in (
            (b'{"members":1,' + valid[1:], "duplicate"),
            (valid.replace(b'"op":', b'"op":"ignored","op":', 1), "duplicate"),
            (valid.ljust(2**20 + 1), "1 MiB"),
            (b'{"extra":true,' + valid[1:], "members and events"),
        ):
            self.path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, reason):
                rec.check_recovery(self.path)
        self.write(FULL)
        raw = self.path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        self.assertTrue(rec.check_recovery(self.path, expected_sha256=digest)["ok"])
        with self.assertRaisesRegex(ValueError, "digest"):
            rec.check_recovery(self.path, expected_sha256="0" * 64)
        with (
            patch.object(rec, "_snapshot", side_effect=[raw, raw + b" "]),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            rec.check_recovery(self.path)

    def test_incomplete_formal_runs_fail_closed(self):
        for arg in ("antt", "rattle"):
            with self.assertRaisesRegex(ValueError, "both"):
                rec.check_recovery(**{arg: self.path})
        with (
            patch.object(
                rec,
                "_replay",
                return_value=argparse.Namespace(
                    ok=True, full_check=False, error="missing"
                ),
            ),
            self.assertRaisesRegex(ValueError, "verification failed"),
        ):
            rec.check_recovery(
                require_formal=True,
                antt=Path(__file__).resolve(),
                rattle=Path(__file__).resolve(),
            )

    @unittest.skipUnless(
        os.getenv("ANTT_BIN") and os.getenv("RATTLE_BIN"), "both proof tools required"
    )
    def test_strict_repair_and_overlapping_majorities(self):
        history = [
            elect(voters=[1, 2, 3]),
            P,
            B,
            event("ack", 4),
            C,
            repair(2, 17, source=4),
            repair(5, 17, source=3),
        ]
        report = self.replay(
            history,
            5,
            require_formal=True,
            antt=Path(os.environ["ANTT_BIN"]),
            rattle=Path(os.environ["RATTLE_BIN"]),
        )
        self.assertTrue(report["full_check"])
        self.assertEqual((report["antt"], report["rattle"]), ("passed", "passed"))
