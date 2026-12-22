"""Small offline fixtures for two-host topology, SUM and replay checks."""

import hashlib
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from triton_guard import multinode
from triton_guard.cli import main
from triton_guard.collectives import check_collectives

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class Group:
    def __init__(self, root, n=1, backend="gloo", salt="one"):
        self.n = n
        self.nodes = (root / "node0", root / "node1")
        self.opts = dict(run_id="demo", backend=backend, nproc_per_node=n)
        self.ranks = range(2 * n)
        self.ids = []
        for rank in self.ranks:
            node, local = divmod(rank, n)
            tags = dict(
                host=digest(encode(["host", node])),
                boot=digest(encode(["boot", node])),
                process=digest(encode(["pid", rank])),
                nonce=digest(encode([salt, rank])),
            )
            if backend == "nccl":
                tags["gpu"] = digest(encode(["gpu", local]))
            self.ids.append(multinode._identity(rank, "demo", backend, n, **tags))
        self.session = digest(encode(self.ids))
        tag = int(self.session[8:12], 16) + 1
        group = int(self.session[:8], 16)
        self.traces = []
        self.records = []
        for rank in self.ranks:
            trace = [
                dict(
                    schema="all_reduce_sum/v1", rank=rank, group=group, world_size=2 * n
                )
            ]
            timing = []
            for i, (op, seq) in enumerate(
                [
                    ("enqueue", 0),
                    ("enqueue", 1),
                    ("complete", rank % 2),
                    ("complete", 1 - rank % 2),
                    ("enqueue", 2),
                    ("complete", 2),
                ]
            ):
                row = dict(op=op, seq=seq, epoch=seq // 2, buffer=seq % 2)
                if op == "enqueue":
                    row.update(words=64, dtype="float32", key=group ^ (77 + seq))
                trace.append(row)
                timing.append(dict(op=op, seq=seq, begin_ns=10 * i, end_ns=10 * i + 3))
            self.traces.append(trace)
            inputs = [
                [float(i + 2**rank) for i in range(64)],
                [float((i + 3) * (rank + 1) + tag) for i in range(64)],
                [float(2**rank - i * (rank + 1) - tag) for i in range(64)],
            ]
            self.records.append(
                dict(identity=self.ids[rank], timing=timing, inputs=inputs)
            )
        # Sum the actual independent inputs, without using the verifier's formula.
        sums = [
            [sum(r["inputs"][seq][i] for r in self.records) for i in range(64)]
            for seq in range(3)
        ]
        for record in self.records:
            record["outputs"] = [list(x) for x in sums]
        self.write()

    def write(self):
        receipts = []
        for rank in self.ranks:
            node = self.nodes[rank // self.n]
            node.mkdir(parents=True, exist_ok=True)
            data = b"".join(map(encode, self.traces[rank]))
            (node / f"rank-{rank}.jsonl").write_bytes(data)
            self.records[rank]["trace_sha256"] = digest(data)
            record = encode(self.records[rank])
            (node / f"rank-{rank}.json").write_bytes(record)
            receipts.append(digest(record))
        for index, node in enumerate(self.nodes):
            manifest = dict(
                schema="two_node_sum/v1",
                node_rank=index,
                rank_sha256=receipts,
                session_sha256=self.session,
            )
            (node / "node.json").write_bytes(encode(manifest))

    def check(self, **kwargs):
        return multinode.check_multinode(*self.nodes, **(self.opts | kwargs))


class TestMultinode(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_all_supported_topologies_and_merged_trace(self):
        for n in (1, 3, 6):
            for backend in ("nccl", "gloo"):
                with self.subTest(n=n, backend=backend):
                    root = self.root / f"{backend}-{n}"
                    case = Group(root, n, backend)
                    result = case.check(
                        out=root / "merged", session_sha256=case.session
                    )
                    self.assertTrue(result["ok"])
                    self.assertFalse(result["full_check"])
                    self.assertEqual(result["numeric_antt"], "not_run")
                    self.assertEqual(
                        result["sum_claims"] + result["broadcast_claims"], 0
                    )
                    self.assertEqual(result["output_words_checked"], 384 * n)
                    self.assertEqual(result["events"], 12 * n)
                    again = check_collectives(root / "merged", world_size=2 * n)
                    self.assertEqual(
                        again.report.recording_sha256, result["recording_sha256"]
                    )
                    with self.assertRaises(ValueError):
                        case.check(out=root / "merged")

    def test_same_label_different_sessions_and_wrong_options(self):
        a = Group(self.root / "a")
        b = Group(self.root / "b", salt="another")
        for options in [
            dict(run_id="wrong"),
            dict(session_sha256=b.session),
            dict(backend="nccl"),
            dict(nproc_per_node=3),
            dict(nproc_per_node=True),
            dict(out=a.nodes[0] / "nested"),
        ]:
            with self.assertRaises(ValueError):
                a.check(**options)
        for left, right in [
            (a.nodes[0], b.nodes[1]),
            (a.nodes[1], a.nodes[0]),
            (a.nodes[0], a.nodes[0]),
        ]:
            with self.assertRaises(ValueError):
                multinode.check_multinode(left, right, **a.opts)

    @unittest.skipUnless(
        os.environ.get("ANTT_BIN") and os.environ.get("RATTLE_BIN"),
        "requires both proof tools",
    )
    def test_formal_replay_of_synthetic_twelve_rank_fixture(self):
        case = Group(self.root, 6, "nccl")
        report = case.check(
            require_formal=True,
            antt=os.environ["ANTT_BIN"],
            rattle=os.environ["RATTLE_BIN"],
        )
        self.assertTrue(report["ok"] and report["full_check"])
        self.assertEqual(report["decisions"], 144)
        self.assertEqual(report["numeric_antt"], "passed")
        self.assertEqual(report["sum_claims"], 192)
        self.assertEqual(report["broadcast_claims"], 2112)

    @unittest.skipUnless(
        os.environ.get("ANTT_BIN") and os.environ.get("RATTLE_BIN"),
        "requires both proof tools",
    )
    def test_real_antt_rejects_wrong_inputs_and_individual_outputs(self):
        # Recompute the receipts and disable the Python oracle to isolate
        # the arithmetic checker. The scheduling evidence is unchanged.
        case = Group(self.root)
        for rank, key, seq in [(0, "inputs", 0), (0, "outputs", 1), (1, "outputs", 2)]:
            vector = case.records[rank][key][seq]
            vector[63] += 1
            case.write()
            with (
                self.subTest(rank=rank, key=key, seq=seq),
                patch.object(multinode, "_check_vectors"),
                self.assertRaisesRegex(ValueError, "AnTT rejected numeric SUM"),
            ):
                case.check(antt=os.environ["ANTT_BIN"], rattle=os.environ["RATTLE_BIN"])
            vector[63] -= 1

    def test_numeric_claims_use_real_values_and_reject_incomplete_sources(self):
        case = Group(self.root)
        work = self.root / "numeric"
        with patch.object(multinode, "_check_antt", return_value=(True, 0)) as checker:
            self.assertEqual(
                multinode._numeric_proof(case.records, "tool", work), (192, 192)
            )
        self.assertEqual(checker.call_count, 3)
        facts = [
            line.partition(" : ")[2]
            for src in sorted(work.glob("part-*/src/Lib.antt"))
            for line in src.read_text(encoding="utf-8").splitlines()
            if line.startswith("pub fact")
        ]
        self.assertEqual(len(facts), 384)
        self.assertEqual(facts[:2], ["Equal 3 (1 + 2)", "Equal 3 3"])
        x, y = (int(row["inputs"][2][-1]) + 131072 for row in case.records)
        self.assertEqual(
            facts[-2:], [f"Equal {x + y} ({x} + {y})", f"Equal {x + y} {x + y}"]
        )
        write = multinode._write_projects
        with (
            patch.object(
                multinode,
                "_write_projects",
                side_effect=lambda p, claims: write(p, claims[:-1]),
            ),
            patch.object(multinode, "_check_antt", return_value=(True, 0)),
            self.assertRaisesRegex(ValueError, "incomplete multinode arithmetic"),
        ):
            multinode._numeric_proof(case.records, "tool", self.root / "truncated")
        for value in (True, 1.25, float("inf"), 2.0**24, -1.0):
            with self.assertRaises(ValueError):
                multinode._natural(value, 0)

    def test_numeric_rejection_blocks_formal_success_and_export(self):
        case = Group(self.root)
        pair = SimpleNamespace(antt="a", rattle="r")
        passed = SimpleNamespace(ok=True, full_check=True)
        with (
            patch.object(multinode, "formal_tools", return_value=nullcontext(pair)),
            patch.object(multinode, "check_collectives", return_value=passed),
            patch.object(multinode, "_check_antt", side_effect=[(True, 0), (False, 1)]),
            self.assertRaisesRegex(ValueError, "part-001"),
        ):
            case.check(require_formal=True, out=self.root / "merged")
        self.assertFalse((self.root / "merged").exists())

    def test_worker_identity_even_with_updated_receipts(self):
        case = Group(self.root, 3, "nccl")
        for field, value in [
            ("world_size", 8),
            ("node_rank", 1),
            ("rank", 1),
            ("local_rank", True),
            ("process", case.ids[1]["process"]),
            ("nonce", case.ids[1]["nonce"]),
            ("gpu", case.ids[1]["gpu"]),
            ("device", "cuda:2"),
            ("host", case.ids[3]["host"]),
            ("boot", case.ids[3]["boot"]),
        ]:
            with self.subTest(field=field), patch.dict(case.ids[0], {field: value}):
                case.write()
                with self.assertRaises(ValueError):
                    case.check()
        for field in ("host", "boot"):
            single = Group(self.root / field)
            single.ids[1][field] = single.ids[0][field]
            single.write()
            with self.assertRaisesRegex(ValueError, "two distinct nodes"):
                single.check()

    def test_missing_extra_or_changed_evidence(self):
        case = Group(self.root)
        node = case.nodes[1]
        for path in list(node.iterdir()):
            data = path.read_bytes()
            path.unlink()
            with self.assertRaises(ValueError):
                case.check()
            path.write_bytes(data + b" ")
            with self.assertRaises(ValueError):
                case.check()
            path.write_bytes(data)
        (node / "stale").touch()
        with self.assertRaises(ValueError):
            case.check()

    def test_timing_and_oracle_even_with_updated_receipts(self):
        case = Group(self.root)
        rec = case.records[1]
        for field, value in [
            ("begin_ns", 9),
            ("end_ns", 19),
            ("seq", True),
            ("op", "enqueue"),
        ]:
            with patch.dict(rec["timing"][2], {field: value}):
                case.write()
                with self.assertRaisesRegex(ValueError, "timing"):
                    case.check()
        for name in ("inputs", "outputs"):
            for seq in range(3):
                vec = rec[name][seq]
                vec[-1] += 1
                case.write()
                with self.assertRaisesRegex(ValueError, "oracle"):
                    case.check()
                vec[-1] -= 1
        rec["outputs"][0].pop()
        case.write()
        with self.assertRaisesRegex(ValueError, "complete"):
            case.check()

    def test_reordered_waits_or_changed_keys_with_matching_hashes(self):
        case = Group(self.root)
        for i, mutation in [
            (0, dict(rank=False)),
            (1, dict(key=3)),
            (3, dict(seq=1)),
            (5, dict(epoch=0)),
            (6, dict(buffer=1)),
        ]:
            with patch.dict(case.traces[0][i], mutation):
                case.write()
                with self.assertRaises(ValueError):
                    case.check()

    def test_formal_failure_and_input_change_leave_no_output(self):
        case = Group(self.root)
        target = self.root / "merged"
        incomplete = SimpleNamespace(ok=True, full_check=False)
        pair = SimpleNamespace(antt="a", rattle="r")
        with (
            patch.object(multinode, "formal_tools", return_value=nullcontext(pair)),
            patch.object(
                multinode, "check_collectives", return_value=incomplete
            ) as replay,
        ):
            with self.assertRaisesRegex(ValueError, "verification failed"):
                case.check(out=target, require_formal=True)
            self.assertTrue(replay.call_args.kwargs["require_formal"])
        self.assertFalse(target.exists())

        def change(*args, **kwargs):
            result = check_collectives(*args, **kwargs)
            (case.nodes[0] / "node.json").write_bytes(b"{}")
            return result

        with patch.object(multinode, "check_collectives", side_effect=change):
            with self.assertRaisesRegex(ValueError, "changed"):
                case.check(out=target)
        self.assertFalse(target.exists())

    def test_examples_offline_and_torchrun_environment(self):
        case = Group(self.root)
        command = [
            str(EXAMPLES / "check_multinode.py"),
            *map(str, case.nodes),
            "--backend",
            "gloo",
            "--run-id",
            "demo",
            "--nproc-per-node",
            "1",
            "--json",
        ]
        with patch.object(sys, "argv", command), redirect_stdout(StringIO()) as stream:
            runpy.run_path(command[0], run_name="__main__")
        self.assertEqual(json.loads(stream.getvalue())["session_sha256"], case.session)
        with redirect_stdout(StringIO()) as cli:
            self.assertEqual(main(["multinode", *command[1:]]), 0)
        self.assertEqual(json.loads(cli.getvalue()), json.loads(stream.getvalue()))
        layout = runpy.run_path(str(EXAMPLES / "capture_multinode.py"))["_layout"]
        args = SimpleNamespace(run_id="demo", backend="nccl", local_rank=2)
        env = dict(
            RANK="5",
            GROUP_RANK="1",
            WORLD_SIZE="6",
            LOCAL_RANK="2",
            LOCAL_WORLD_SIZE="3",
        )
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(layout(args), (5, 1, 2, 3))
            for key, value in (
                ("RANK", "1"),
                ("LOCAL_RANK", "0"),
                ("TORCHELASTIC_RESTART_COUNT", "1"),
            ):
                with (
                    patch.dict(os.environ, {key: value}),
                    self.assertRaises(ValueError),
                ):
                    layout(args)
