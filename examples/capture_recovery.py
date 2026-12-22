"""Crash a local KV metadata replica before commit, replace the leader and repair it."""

import argparse
import json
import multiprocessing as mp
import os
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

CRASH = 23
TIMEOUT = 15


def _replica(node, disk, pipe):
    # Only committed metadata survives the worker's abrupt exit.
    log = json.loads(disk.read_text()) if disk.exists() else []
    term = leader = 0
    pending = None
    pipe.send(log)
    while True:
        try:
            op, arg = pipe.recv()
        except EOFError:
            return
        if op == "vote" and arg[0] > term:
            term, leader = arg
            pipe.send(node)
        elif op in ("propose", "ack") and pending is None:
            if op == "propose" and node == leader:
                pending = arg
            elif (
                op == "ack"
                and arg["term"] == term
                and arg["node"] == leader
                and arg["index"] == len(log) + 1
            ):
                pending = arg["value"]
            else:
                raise ValueError("bad replication request")
            pipe.send(
                dict(op=op, term=term, node=node, index=len(log) + 1, value=pending)
            )
        elif (
            op == "commit"
            and pending is not None
            and len(set(arg)) >= 2
            and node in arg
        ):
            log.append(pending)
            disk.write_text(json.dumps(log))
            pending = None
            pipe.send(dict(op=op, term=term, index=len(log), value=log[-1]))
        elif op == "crash" and node == leader and pending is not None:
            pipe.send((log, pending))
            os._exit(CRASH)
        elif op == "snapshot" and node == leader:
            pipe.send((term, node, log))
        elif op == "repair" and arg[0] > term and arg[2][: len(log)] == log:
            term, leader, log = arg
            disk.write_text(json.dumps(log))
            pipe.send(dict(op=op, node=node, source=leader, term=term, log=log))
        elif op == "read":
            pipe.send(dict(op=op, term=term, node=node, index=arg, value=log[arg - 1]))
        else:
            raise ValueError("unexpected replica operation")


def _request(worker, op=None, arg=None):
    process, pipe = worker
    if op is not None:
        pipe.send((op, arg))
    if not pipe.poll(TIMEOUT):
        raise TimeoutError(f"{process.name} timed out during {op or 'startup'}")
    return pipe.recv()


@contextmanager
def _worker(root, node):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(
        target=_replica,
        args=(node, root / f"{node}.json", child),
        name=f"replica-{node}",
    )
    process.start()
    child.close()
    try:
        yield process, parent
    finally:
        parent.close()
        process.join(2)
        if process.is_alive():
            process.kill()
            process.join(TIMEOUT)
        process.close()


def capture():
    events = []
    starts = 0
    with tempfile.TemporaryDirectory() as folder, ExitStack() as workers:

        def start(node):
            nonlocal starts
            worker = workers.enter_context(_worker(Path(folder), node))
            starts += 1
            return worker

        live = {node: start(node) for node in (1, 2, 3)}
        for worker in live.values():
            if _request(worker) != []:
                raise RuntimeError("expected a fresh replica")

        def round_trip(term, leader, value):
            voters = [_request(w, "vote", (term, leader)) for w in live.values()]
            events.append(dict(op="elect", term=term, leader=leader, voters=voters))
            proposal = _request(live[leader], "propose", value)
            events.append(proposal)
            acks = [proposal["node"]]
            for node, w in live.items():
                if node != leader:
                    response = _request(w, "ack", proposal)
                    events.append(response)
                    acks.append(response["node"])
            commits = [_request(w, "commit", acks) for w in live.values()]
            if any(c != commits[0] for c in commits):
                raise RuntimeError("replicas disagree about the commit")
            events.append(commits[0])

        round_trip(1, 1, 11)
        failed = live.pop(1)
        events.append(_request(failed, "propose", 22))
        committed, pending = _request(failed, "crash")
        process = failed[0]
        process.join(TIMEOUT)
        if process.exitcode != CRASH or pending != 22 or committed != [11]:
            raise RuntimeError("did not observe the intended pre-commit crash")
        events.append(dict(op="crash", node=1))

        round_trip(2, 2, 33)
        live[1] = start(1)
        restored = _request(live[1])
        if restored != committed:
            raise RuntimeError("restart lost a commit or retained a pending value")
        snapshot = _request(live[2], "snapshot")
        events.append(_request(live[1], "repair", snapshot))
        events.append(_request(live[1], "read", 2))
        if events[-1]["value"] != 33:
            raise RuntimeError("read after repair failed")
        summary = dict(
            backend="local-cpu",
            worker_starts=starts,
            exit_code=process.exitcode,
            pending=pending,
            restored=restored,
            readback=events[-1]["value"],
        )
    return dict(members=3, events=events), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if os.path.lexists(args.out):
            raise ValueError("choose a new recording filename")
        recording, summary = capture()
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(recording, f, sort_keys=True, separators=(",", ":"))
            f.write("\n")
        print(json.dumps(summary))
    except (EOFError, OSError, RuntimeError, ValueError) as exc:
        parser.error(f"capture failed: {exc}")


if __name__ == "__main__":
    main()
