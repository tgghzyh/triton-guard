"""Check sealed dispatches, runtime operations and independent resource observations."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .proof_suite import TraceProof, _Call, _decision, _replay, _write_projects
from .trace import unique_fields
from .verification import formal_tools

OPS = (
    "start",
    "preempt",
    "resume",
    "finish",
    "alloc",
    "share",
    "read",
    "write",
    "issue",
    "complete",
    "release",
)
_FIELDS = ("seq", "op", "request", "block", "generation", "peer", "ticket")
_FILES = ("plan.jsonl", "worker.jsonl", "observer.jsonl")
# Row = current phase, column = operation. 4 is the rejecting state.
_PHASE = (
    (1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4),
    (4, 2, 4, 3, 1, 1, 1, 1, 1, 1, 1),
    (4, 4, 1, 4, 4, 4, 4, 4, 4, 4, 4),
    (4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4),
)


def _snapshot(root: Path) -> dict[str, bytes]:
    data: dict[str, bytes] = {}
    for name in _FILES:
        path = root / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 2**20:
            raise ValueError(f"invalid or oversized schedule file {name}")
        if any(path.samefile(root / previous) for previous in data):
            raise ValueError("plan, worker and observer must be distinct files")
        data[name] = path.read_bytes()
    return data


def _rows(name: str, data: bytes) -> list[list[int]]:
    rows = []
    lines = data.splitlines()
    if not 1 <= len(lines) <= 512:
        raise ValueError(f"{name} requires 1 to 512 records")
    for index, line in enumerate(lines):
        try:
            raw = json.loads(line, object_pairs_hook=unique_fields)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"{name} invalid JSON at event {index}") from exc
        if name == "observer.jsonl":
            if not isinstance(raw, list) or len(raw) != 10:
                raise ValueError(f"observer needs ten fields at event {index}")
            row = raw
        else:
            if (
                not isinstance(raw, dict)
                or set(raw) != set(_FIELDS)
                or raw["op"] not in OPS
            ):
                raise ValueError(f"{name} invalid record at event {index}")
            raw["op"] = OPS.index(raw["op"])
            row = [raw[k] for k in _FIELDS]
        if any(type(v) is not int or not 0 <= v < 2**32 for v in row):
            raise ValueError(f"{name} expected unsigned 32-bit fields at event {index}")
        rows.append(row)
    return rows


@dataclass
class _Page:
    generation: int = 0
    owners: set[int] = field(default_factory=set)
    ticket: int = 0
    published: int = 0
    stamp: int = 0


class _Machine:
    """Reference implementation, with one ordered primitive call per guarded update."""

    def __init__(self) -> None:
        self.phases: dict[int, int] = {}
        self.pages: dict[int, _Page] = {}
        self.issued: dict[int, tuple[int, int, int, int]] = {}
        self.completed: set[int] = set()
        self.calls: list[_Call] = []
        self.claims: list[str] = []
        self.position = 0
        self.reuses = 0
        self.peak = 0
        self.receipts: list[list[int]] = []
        self.consumptions: list[dict[str, int | str]] = []

    def require(self, ok: bool, reason: str) -> None:
        if not ok:
            raise ValueError(f"schedule event {self.position}: {reason}")

    def call(self, name: str, args: list[int], answer: int | bool) -> None:
        self.calls.append(_decision(name, args, answer))

    def equal(self, left: int, right: int) -> None:
        self.claims.append(f"Equal {left} {right}")

    def step(self, n: int, plan: list[int], worker: list[int], obs: list[int]) -> None:
        i = self.position
        self.require(
            plan[0] == worker[0] == obs[0] == i, "gap, duplicate or reordered sequence"
        )
        self.call("capture_position", [i, plan[0], worker[0], obs[0], n], i + 1)
        self.claims.extend([f"Equal {i + 1} ({i} + 1)", f"{i} < {n}"])
        for j in range(1, 7):
            self.require(
                plan[j] == worker[j] == obs[j],
                f"{_FIELDS[j]} differs across plan, worker or observer",
            )
            self.call("capture_field", [plan[j], worker[j], obs[j]], True)
            self.equal(plan[j], worker[j])
            self.equal(worker[j], obs[j])
        _, op, actor, block, tag, peer, ticket = worker
        self.require(
            actor > 0
            and (block > 0) == (op >= 4)
            and (tag > 0) == (op >= 4)
            and (peer > 0) == (op == 5)
            and (ticket > 0) == (op in (8, 9)),
            "missing ID or nonzero unused field",
        )
        old = self.phases.get(actor, 0)
        phase = _PHASE[old][op]
        self.require(phase != 4, f"invalid {OPS[op]} from phase {old}")
        self.call("sched_phase", [old, op], phase)
        self.require(obs[7] == phase, "observer phase mismatch")
        self.equal(obs[7], phase)
        if op <= 3:
            held = [p for p in self.pages.values() if actor in p.owners]
            pending = sum(bool(p.ticket) for p in held)
            self.require(
                not pending and (not held or op in (1, 2)),
                "scheduler fence still has outstanding writes or leases",
            )
            self.call("sched_fence", [op, len(held), pending], True)
            self.call("sched_commit", [old, op, len(held), pending, obs[7]], True)
            self.equal(pending, 0)
            if op in (0, 3):
                self.equal(len(held), 0)
            self.require(obs[8:] == [0, 0], "non-page operation has resource state")
            self.phases[actor] = phase
            self.require(len(self.phases) <= 32, "at most 32 requests per window")
            self.peak = max(self.peak, sum(p in (1, 2) for p in self.phases.values()))
        else:
            self._page(i, op, actor, block, tag, peer, ticket, obs)
        self.call("joined", [phase, obs[7]], True)
        self.receipts.append(obs.copy())
        self.position += 1

    def _visibility(
        self, page: _Page, op: int, actor: int, block: int, tag: int, ticket: int
    ) -> None:
        """Cross-check the forward state against an independent reverse search."""
        seq = self.position
        old_tag, old_stamp = page.published, page.stamp
        last = int(op == 10 and len(page.owners) == 1)
        source = 0
        if op in (5, 6):
            # Follow the observer history backwards. A new allocation, issue
            # or last release invalidates all older producers on this block.
            for receipt in reversed(self.receipts):
                if receipt[3] != block:
                    continue
                previous = receipt[1]
                if previous in (4, 8) or (previous == 10 and receipt[8] == 0):
                    break
                if previous in (7, 9):
                    producer, _, writer, _, epoch = receipt[:5]
                    self.require(epoch == tag, "unpublished generation")
                    source = producer + 1
                    self.consumptions.append(
                        dict(
                            seq=seq,
                            request=actor,
                            block=block,
                            generation=tag,
                            producer=producer,
                            writer=writer,
                            kind=OPS[op],
                        )
                    )
                    self.claims.extend(
                        [
                            f"{producer} < {seq}",
                            f"Equal {old_stamp} ({producer} + 1)",
                            f"Equal {old_tag} {epoch}",
                        ]
                    )
                    break
            self.require(
                0 < source == old_stamp <= seq and old_tag == tag and not page.ticket,
                "unpublished page or mismatched producer",
            )
        self.call("kv_origin", [op, seq, old_stamp, source], True)
        self.call("kv_consume", [op, tag, old_tag, int(bool(page.ticket))], True)
        owner, original_block, generation, _ = self.issued.get(
            page.ticket, (0, 0, 0, 0)
        )
        self.call(
            "kv_completion",
            [
                op,
                page.ticket,
                ticket,
                actor,
                owner,
                block,
                original_block,
                tag,
                generation,
            ],
            True,
        )
        if op in (7, 9):
            page.published, page.stamp = tag, seq + 1
        elif op in (4, 8) or last:
            page.published = page.stamp = 0
        self.call("kv_visible", [op, tag, old_tag, last], page.published)
        self.call("kv_visible", [op, seq + 1, old_stamp, last], page.stamp)

    def _page(
        self,
        i: int,
        op: int,
        actor: int,
        block: int,
        tag: int,
        peer: int,
        ticket: int,
        obs: list[int],
    ) -> None:
        page = self.pages.setdefault(block, _Page())
        holders = page.owners.copy()
        prior = len(holders)
        waiting = int(page.ticket != 0)
        if op == 4:
            self.require(not holders, "allocation overlaps a live page")
            self.reuses += int(page.generation > 0)
        else:
            self.require(actor in holders, "request does not own this page")
        self.require(
            tag == page.generation + int(op == 4), "generation is stale or skipped"
        )
        self.call("kv_epoch", [page.generation, tag, int(op == 4)], tag)
        self.claims.append(f"Equal {tag} ({page.generation} + {int(op == 4)})")
        self.require(
            (op == 9) == bool(waiting),
            "unpublished page while a write is pending"
            if op in (5, 6)
            else "missing completion or use while a write is pending",
        )
        if op in (7, 8, 9):
            self.require(prior == 1, "shared page must be detached before writing")
            self.equal(prior, 1)
        if op == 5:
            self.require(
                self.phases.get(peer) == 1 and peer not in holders,
                "share requires another active non-holder",
            )
            self.call("sched_phase", [self.phases[peer], 6], 1)
        if op == 9:
            self.require(
                page.ticket == ticket
                and ticket in self.issued
                and ticket not in self.completed,
                "completion ticket mismatch",
            )
            original = self.issued[ticket]
            self.require(
                original[:3] == (actor, block, tag), "completion ownership mismatch"
            )
        self._visibility(page, op, actor, block, tag, ticket)
        if op == 8:
            self.require(ticket not in self.issued, "repeated ticket")
            self.issued[ticket] = (actor, block, tag, i)
            page.ticket = ticket
            self.call("ticket_link", [0, 1, ticket, ticket, i, i], i)
        elif op == 9:
            original = self.issued[ticket]
            for x, y in zip(original[:3], (actor, block, tag), strict=True):
                self.call("joined", [x, y], True)
            self.call(
                "ticket_link", [1, 2, ticket, page.ticket, i, original[3]], original[3]
            )
            self.claims.append(f"{original[3]} < {i}")
            self.completed.add(ticket)
            page.ticket = 0
        action = {4: 0, 5: 1, 10: 2}.get(op, 3)
        changed = peer if op == 5 else actor
        if op in (4, 5):
            page.owners.add(changed)
        if op == 10:
            page.owners.remove(actor)
        page.generation = tag
        new_refs = len(page.owners)
        new_pending = int(bool(page.ticket))
        self.require(
            obs[8:] == [new_refs, new_pending],
            "observer reference count or pending state mismatch",
        )
        self.call(
            "kv_refs", [op, prior, int(actor in holders), int(peer in holders)], obs[8]
        )
        self.call("kv_pending", [op, waiting], obs[9])
        self.call(
            "kv_commit",
            [
                self.phases[actor],
                op,
                prior,
                int(actor in holders),
                int(peer in holders),
                waiting,
                *obs[7:],
            ],
            True,
        )
        for req in self.phases:
            self.call(
                "owner_member",
                [action, changed, req, int(req in holders)],
                int(req in page.owners),
            )
        self.claims.extend(
            [
                f"Equal ({prior} + {int(op in (4, 5))}) ({obs[8]} + {int(op == 10)})",
                f"Equal ({waiting} + {int(op == 8)}) ({obs[9]} + {int(op == 9)})",
            ]
        )

    def finish(self, total: int) -> None:
        self.require(
            all(p == 3 for p in self.phases.values()),
            "unfinished requests at final seal",
        )
        self.require(
            all(not p.owners and not p.ticket for p in self.pages.values()),
            "live pages at final seal",
        )
        self.require(
            self.completed == self.issued.keys(), "unmatched issue at final seal"
        )
        self.require(bool(self.pages), "no page operations")
        self.equal(self.position, total)
        self.equal(len(self.completed), len(self.issued))
        self.call("joined", [self.position, total], True)
        for p in self.phases.values():
            self.call("joined", [p, 3], True)


def _projection(receipts: list[list[int]]) -> tuple[list[str], int]:
    """Derive per-request leases and per-ticket intervals from receipts alone.

    The forward interpreter stores owner sets per page. This pass uses
    a ledger indexed by request, with no access to those sets or phases.
    """
    leases: dict[int, dict[int, int]] = {}
    paused: dict[int, tuple[int, dict[int, int]]] = {}
    outstanding: dict[int, tuple[int, int, int, int]] = {}
    epochs: dict[int, int] = {}
    visible: set[tuple[int, int]] = set()
    goals: list[str] = []
    intervals = 0
    for seq, op, req, block, tag, peer, ticket, phase, refs, pending in receipts:

        def ensure(ok: bool, index: int = seq) -> None:
            if not ok:
                raise ValueError(f"observer projection diverged at event {index}")

        if op == 0:
            ensure(req not in leases)
            leases[req] = {}
        ensure(req in leases)
        held = leases[req]
        if op == 1:
            ensure(req not in paused and all(w[0] != req for w in outstanding.values()))
            paused[req] = (seq, held.copy())
        elif op == 2:
            ensure(req in paused)
            start, pinned = paused.pop(req)
            ensure(held == pinned)
            goals.append(f"{start} < {seq}")
            for page, prior in pinned.items():
                ensure(epochs[page] == prior)
                goals.append(f"Equal {epochs[page]} {prior}")
                intervals += 1
        elif op == 3:
            ensure(not held and req not in paused)
            del leases[req]
        elif op >= 4:
            ensure(req not in paused)
            previous = epochs.get(block, 0)
            before = sum(block in pages for pages in leases.values())
            writers = [k for k, v in outstanding.items() if v[1] == block]
            ensure(writers == ([ticket] if op == 9 else []))
            ensure(tag == previous + int(op == 4))
            if before:
                ensure(tag == previous)
                goals.append(f"Equal {previous} {tag}")
            if op == 4:
                ensure(not before)
                epochs[block] = tag
                held[block] = tag
            else:
                ensure(held.get(block) == tag)
            if op in (5, 6):
                ensure((block, tag) in visible)
            if op in (7, 9):
                visible.add((block, tag))
            if op == 8 or (op == 10 and before == 1):
                visible.discard((block, tag))
            if op == 5:
                ensure(
                    peer in leases and peer not in paused and block not in leases[peer]
                )
                leases[peer][block] = tag
            if op in (7, 8, 9):
                ensure(before == 1)
            if op == 8:
                ensure(ticket not in outstanding)
                outstanding[ticket] = (req, block, tag, seq)
            elif op == 9:
                actor, page, prior, start = outstanding.pop(ticket)
                ensure((actor, page, prior) == (req, block, tag))
                goals.extend([f"{start} < {seq}", f"Equal {prior} {tag}"])
                intervals += 1
            elif op == 10:
                del held[block]
            after = sum(block in pages for pages in leases.values())
            waiting = sum(v[1] == block for v in outstanding.values())
            ensure((after, waiting) == (refs, pending) and waiting <= after)
            goals.extend(
                [
                    f"Equal {after} {refs}",
                    f"{waiting} < ({after} + 1)",
                    f"{waiting} < 2",
                ]
            )
            for owner, (_, snapshot) in paused.items():
                if block in snapshot:
                    ensure(
                        block in leases[owner] and snapshot[block] == tag and after > 0
                    )
                    goals.extend(
                        [f"1 < ({after} + 1)", f"Equal {snapshot[block]} {tag}"]
                    )
        current = 2 if req in paused else 1 if req in leases else 3
        ensure(phase == current)
        goals.append(f"Equal {current} {phase}")
    if leases or paused or outstanding or visible:
        raise ValueError("observer projection did not drain")
    return goals, intervals


def check_schedule(
    root: Path,
    *,
    plan_sha256: str,
    require_formal: bool = False,
    antt: Path | None = None,
    rattle: Path | None = None,
) -> dict[str, Any]:
    """Compare three independently supplied streams against a pinned dispatch plan."""
    snapshot = _snapshot(root)
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in snapshot.items()}
    if hashes["plan.jsonl"] != plan_sha256:
        raise ValueError("the dispatch plan differs from its external seal")
    streams = [_rows(name, snapshot[name]) for name in _FILES]
    n = len(streams[0])
    if any(len(s) != n for s in streams):
        raise ValueError("plan, worker and observer counts differ")
    machine = _Machine()
    for prescribed, observed, receipt in zip(*streams, strict=True):
        machine.step(n, prescribed, observed, receipt)
    machine.finish(n)
    additional, intervals = _projection(streams[2])
    claims = list(dict.fromkeys(machine.claims + additional))
    strict = bool(require_formal or antt is not None or rattle is not None)
    report = TraceProof(
        "schedule",
        "ok",
        None,
        "dispatch, ownership and asynchronous receipt checks passed",
        hashlib.sha256(
            snapshot["worker.jsonl"] + b"\0" + snapshot["observer.jsonl"]
        ).hexdigest(),
        n,
        len(machine.calls),
        len(claims),
        plan_sha256,
    )
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        _write_projects(work, claims)
        if strict:
            with formal_tools(antt, rattle) as tools:
                verdict = _replay(
                    work, report, "ok", machine.calls, tools.antt, tools.rattle
                )
        else:
            verdict = _replay(work, report, "ok", machine.calls, None, None)
    if not verdict.ok or (strict and not verdict.full_check):
        raise ValueError(f"schedule proof rejected: {verdict.error}")
    if snapshot != _snapshot(root):
        raise ValueError("schedule changed during replay")
    return dict(
        **verdict.as_dict(),
        digests=hashes,
        requests=len(machine.phases),
        peak_requests=machine.peak,
        pages=len(machine.pages),
        reuses=machine.reuses,
        completed=len(machine.completed),
        pinned_intervals=intervals,
        consumptions=machine.consumptions,
    )


def register_schedule(commands: Any) -> None:
    p = commands.add_parser(
        "schedule", help="Check a sealed plan against runtime and observer records"
    )
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument(
        "--example", action="store_true", help="Replay the bundled CPU schedule"
    )
    p.add_argument("--plan-sha256", help="Trusted digest saved before dispatch")
    p.add_argument("--require-formal", action="store_true")
    p.add_argument("--antt", type=Path)
    p.add_argument("--rattle", type=Path)
    p.add_argument("--json", action="store_true")


def run_schedule(args: argparse.Namespace) -> int:
    directory, pin = args.directory, args.plan_sha256
    if args.example:
        if directory is not None or pin is not None:
            raise ValueError("--example takes no directory or plan digest")
        package = Path(__file__).resolve().parent
        directory = package / "_preemption"
        if not directory.is_dir() and package.parent.name == "src":
            directory = package.parent.parent / "docs/results/preemption-cpu"
        pin = "88257f0a2756fd16c8bbeadb7ebab7ee4aed1206962b3f36be66d2b1ec766643"
    if directory is None or not pin:
        raise ValueError("provide DIRECTORY and --plan-sha256, or use --example")
    result = check_schedule(
        directory,
        plan_sha256=pin,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        print(
            f"PASS  {result['events']} events, {result['requests']} requests, {result['reuses']} page reuse(s), "
            f"{result['completed']} completions  "
            + ("AnTT + Rattle" if result["full_check"] else "Python only")
        )
    return 0
