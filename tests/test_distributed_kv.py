"""Offline fixtures for the bounded two-node sharded KV workload."""

import argparse
import json
import os
import socket
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from triton_guard import distributed_kv as kv
from triton_guard.multinode import _encode, _identity, _sha

ANTT = os.getenv("ANTT_BIN")
RATTLE = os.getenv("RATTLE_BIN")


def _local_worker(rank, root, port, n):
    """Run real CPU workers on one Linux host with two test-only node labels."""
    node, local = divmod(rank, n)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(2 * n),
        GROUP_RANK=str(node),
        RANK=str(rank),
        LOCAL_RANK=str(local),
        LOCAL_WORLD_SIZE=str(n),
        TORCHELASTIC_RESTART_COUNT="0",
        GLOO_SOCKET_IFNAME="lo",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import capture_distributed_kv as capture

    worker = capture._worker

    def local_identity(*args):
        identity = worker(*args)
        for field in ("host", "boot"):
            identity[field] = _sha(_encode(["single-host-test", node, identity[field]]))
        return identity

    args = argparse.Namespace(
        backend="gloo",
        run_id="single-host-gloo",
        local_rank=None,
        out=root / f"node{node}",
        timeout_seconds=45,
    )
    with (
        patch.object(capture, "_worker", local_identity),
        (root / f"console-{rank}.log").open("x", encoding="utf-8") as log,
        redirect_stdout(log),
    ):
        capture.capture(args)


def _bits(values):
    return list(
        struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
    )


class Fixture:
    """Build complete receipts, with no CUDA or PyTorch dependency."""

    def __init__(self, root, backend="gloo", n=1):
        self.nodes = [root / f"node{i}" for i in (0, 1)]
        for p in self.nodes:
            p.mkdir(parents=True)
        self.opts = dict(backend=backend, run_id="test", nproc_per_node=n)
        self.n = n
        self.records = []
        self.traces = []
        for rank in range(2 * n):
            node = rank // n
            tags = dict(
                host=f"{node:064x}",
                boot=f"{10 + node:064x}",
                process=f"{20 + rank:064x}",
                nonce=f"{50 + rank:064x}",
            )
            if backend == "nccl":
                tags["gpu"] = f"{80 + rank:064x}"
            identity = _identity(rank, "test", backend, n, **tags)
            self.records.append(
                dict(identity=identity, shard=[rank, rank + 1], steps=[])
            )
        roster = _sha(_encode([r["identity"] for r in self.records]))
        self.plan = kv._plan(roster, 2 * n)
        seed = previous = _sha(_encode(self.plan))
        group = int(seed[:8], 16)
        for rank in range(2 * n):
            self.traces.append(
                [
                    dict(
                        schema="all_reduce_sum/v1",
                        rank=rank,
                        world_size=2 * n,
                        group=group,
                    )
                ]
            )
        pages = [[0.0] * 64 for _ in self.records]
        for step, slots in enumerate(([3, 0, 4, 7], [1, 2, 5, 6], [2, 1, 3, 0])):
            for rank, pageset in enumerate(pages):
                self.traces[rank].extend(
                    [
                        dict(
                            op="enqueue",
                            seq=step,
                            epoch=step,
                            buffer=0,
                            key=group ^ (step + 1),
                            words=64,
                            dtype="float32",
                        ),
                        dict(op="complete", seq=step, epoch=step, buffer=0),
                    ]
                )
                before = _bits(pageset)
                source = [
                    float(1 + int(seed[8:12], 16) + rank * 512 + step * 64 + i)
                    for i in range(16)
                ]
                addresses = []
                for i, slot in enumerate(slots):
                    pageset[4 * slot : 4 * slot + 4] = source[4 * i : 4 * i + 4]
                    addresses.extend(range(4 * slot, 4 * slot + 4))
                scatter = dict(
                    step=step,
                    num_blocks=4,
                    block_size=4,
                    width=4,
                    slot_mapping=list(slots),
                    source=_bits(source),
                    before=before,
                    after=_bits(pageset),
                    addresses=addresses,
                )
                self.records[rank]["steps"].append(
                    dict(
                        previous=previous,
                        ownership=kv._lifetime(self.plan, step),
                        scatter=scatter,
                        owners=[11 if step < 2 else 29, 11, 0, 0],
                        generations=[1 if step < 2 else 2, 1, 0, 0],
                        inputs=pageset.copy(),
                    )
                )
            outputs = [sum(x) for x in zip(*pages, strict=True)]
            for rec in self.records:
                rec["steps"][step]["outputs"] = outputs.copy()
            previous = _sha(
                _encode([_sha(_encode(rec["steps"][step])) for rec in self.records])
            )
        for record in self.records:
            record["final"] = previous
        self.save()

    def save(self):
        """Reissue outer receipts to exercise semantic checks after mutations."""
        receipts = []
        for rank, record in enumerate(self.records):
            directory = self.nodes[rank // self.n]
            raw = b"".join(map(_encode, self.traces[rank]))
            (directory / f"rank-{rank}.jsonl").write_bytes(raw)
            record["trace_sha256"] = _sha(raw)
            data = _encode(record)
            (directory / f"rank-{rank}.json").write_bytes(data)
            receipts.append(_sha(data))
        for i, node in enumerate(self.nodes):
            manifest = kv._manifest(i, self.plan, receipts)
            (node / "node.json").write_bytes(_encode(manifest))
        self.opts["session_sha256"] = manifest["session_sha256"]

    def check(self, **opts):
        return kv.check_distributed_kv(*self.nodes, **(self.opts | opts))


class DistributedKV(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_unverified_tools_never_count_as_full(self):
        for n in (1, 3, 6):
            for backend in ("gloo", "nccl"):
                run = Fixture(self.root / f"{backend}{n}", backend, n)
                result = run.check()
                self.assertFalse(result["full_check"])
                self.assertTrue(result["ok"])
                self.assertEqual(result["output_words_checked"], 384 * n)
                self.assertEqual(result["sum_claims"], 0)
                self.assertEqual(result["rank_proofs"], [])
                self.assertEqual(result["collectives"]["events"], 12 * n)

    def test_cli_requires_the_independent_session(self):
        run = Fixture(self.root)
        from triton_guard.cli import main

        argv = [
            "distributed-kv",
            *map(str, run.nodes),
            "--run-id",
            "test",
            "--backend",
            "gloo",
            "--nproc-per-node",
            "1",
            "--session-sha256",
            run.opts["session_sha256"],
            "--json",
        ]
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main(argv), 0)
        self.assertFalse(json.loads(out.getvalue())["full_check"])
        with self.assertRaisesRegex(ValueError, "launcher session"):
            run.check(session_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "both --antt and --rattle"):
            run.check(antt="antt")

    def test_faults_even_with_reissued_receipts(self):
        for i, (field, expect) in enumerate(
            [
                ("shard", "rank 1 shard"),
                ("slot", "rank 1 step 2 scatter.slot_mapping"),
                ("word", "rank 1 step 2 scatter.source"),
                ("address", "rank 1 step 2 scatter.addresses"),
                ("untouched", "rank 1 step 2 scatter.after"),
                ("before", "rank 1 step 2 scatter.before"),
                ("generation", "rank 1 step 2 generations"),
                ("owner", "rank 1 step 2 owners"),
                ("release", "rank 1 step 2 ownership"),
                ("stale", "rank 1 step 2 ownership"),
                ("order", "rank 1 collective"),
                ("previous", "rank 1 step 2 previous"),
                ("inputs", "rank 1 step 2 inputs"),
                ("outputs", "rank 1 step 2 outputs"),
                ("final", "rank 1 final"),
            ]
        ):
            with self.subTest(field=field):
                run = Fixture(self.root / str(i))
                row = run.records[1]
                turn = row["steps"][2]
                scatter = turn["scatter"]
                if field == "shard":
                    row["shard"] = [0, 1]
                elif field == "slot":
                    scatter["slot_mapping"][0] = 1
                elif field == "word":
                    scatter["source"][3] ^= 1
                elif field == "address":
                    scatter["addresses"][1] += 1
                elif field == "untouched":
                    scatter["after"][63] += 1
                elif field == "before":
                    scatter["before"][0] ^= 1
                elif field == "generation":
                    turn["generations"][0] = 1
                elif field == "owner":
                    turn["owners"][0] = 11
                elif field == "release":
                    del turn["ownership"][0]
                elif field == "stale":
                    turn["ownership"][2]["generation"] = 1
                elif field == "order":
                    run.traces[1][5]["key"] ^= 1
                elif field == "previous":
                    turn["previous"] = row["steps"][0]["previous"]
                elif field in ("inputs", "outputs"):
                    turn[field][2] += 1
                elif field == "final":
                    row["final"] = "0" * 64
                run.save()
                with self.assertRaisesRegex(ValueError, expect):
                    run.check()

    def test_refuse_mixed_plan_or_edited_files(self):
        run = Fixture(self.root)
        run.plan["shards"][1] = [0, 1]
        run.save()
        with self.assertRaisesRegex(ValueError, "manifest.plan.shards"):
            run.check()
        (run.nodes[1] / "rank-1.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "complete, separate"):
            run.check()

    @unittest.skipUnless(
        os.getenv("TRITON_GUARD_TEST_GLOO") == "1", "opt-in: single-host CPU Gloo"
    )
    def test_single_host_gloo(self):
        import torch.multiprocessing as mp

        n = int(os.getenv("TRITON_GUARD_TEST_GLOO_LOCAL_SIZE", "1"))
        self.assertIn(n, (1, 3, 6))
        destination = os.getenv("TRITON_GUARD_TEST_GLOO_OUT")
        root = Path(destination) if destination else self.root / "single-host"
        root.mkdir(parents=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        mp.spawn(_local_worker, args=(root, port, n), nprocs=2 * n, join=True)
        sessions = []
        for rank in (0, 1):
            log = (root / f"console-{rank * n}.log").read_text(encoding="utf-8")
            receipt = json.loads(log.strip().splitlines()[-1])
            self.assertEqual(receipt["node_rank"], rank)
            sessions.append(receipt["session_sha256"])
        self.assertEqual(*sessions)
        result = kv.check_distributed_kv(
            root / "node0",
            root / "node1",
            backend="gloo",
            run_id="single-host-gloo",
            nproc_per_node=n,
            session_sha256=sessions[0],
            antt=ANTT,
            rattle=RATTLE,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["full_check"], bool(ANTT and RATTLE))
        self.assertEqual(result["writes_checked"], 96 * n)
        self.assertEqual(result["output_words_checked"], 384 * n)
        summary = dict(
            physical_hosts=1,
            cpu_workers=2 * n,
            simulated_fields=["host", "boot"],
            verification=result,
        )
        (root / "single-host-gloo.json").write_bytes(_encode(summary))

    @unittest.skipUnless(ANTT and RATTLE, "requires AnTT and Rattle")
    def test_strict_rank_proofs_and_numerics(self):
        run = Fixture(self.root)
        result = run.check(antt=ANTT, rattle=RATTLE, require_formal=True)
        self.assertTrue(result["full_check"])
        self.assertTrue(result["collectives"]["full_check"])
        self.assertEqual(len(result["rank_proofs"]), 2)
        for rank in result["rank_proofs"]:
            for model in ("scatter", "ownership"):
                self.assertTrue(rank[model]["full_check"])
                self.assertTrue(rank[model]["coverage_sha256"])
        self.assertEqual((result["sum_claims"], result["broadcast_claims"]), (192, 192))
        with (
            patch.object(kv, "_numeric_proof", return_value=(191, 192)),
            self.assertRaisesRegex(ValueError, "incomplete KV SUM proof"),
        ):
            run.check(antt=ANTT, rattle=RATTLE)
