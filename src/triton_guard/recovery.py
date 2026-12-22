"""Check crash-stop failover of a majority-replicated KV metadata log."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .proof_suite import TraceProof, _Call, _decision, _replay, _write_projects
from .trace import unique_fields
from .verification import formal_tools

_FIELDS = {
    "elect": "term leader voters",
    "propose": "term node index value",
    "drop": "term node index value",
    "ack": "term node index value",
    "commit": "term index value",
    "crash": "node",
    "repair": "node source term log",
    "read": "term node index value",
}


def _example() -> bytes:
    events = [
        dict(op="elect", term=1, leader=1, voters=[1, 2, 3]),
        dict(op="propose", term=1, node=1, index=1, value=17),
        dict(op="drop", term=1, node=3, index=1, value=17),
        dict(op="ack", term=1, node=2, index=1, value=17),
        dict(op="commit", term=1, index=1, value=17),
        dict(op="repair", node=3, source=2, term=1, log=[17]),
        dict(op="propose", term=1, node=1, index=2, value=21),
        dict(op="crash", node=1),
        dict(op="elect", term=2, leader=2, voters=[2, 3]),
        dict(op="propose", term=2, node=2, index=2, value=23),
        dict(op="ack", term=2, node=3, index=2, value=23),
        dict(op="commit", term=2, index=2, value=23),
        dict(op="repair", node=1, source=2, term=2, log=[17, 23]),
        dict(op="read", term=2, node=1, index=2, value=23),
    ]
    return (
        json.dumps(dict(members=3, events=events), separators=(",", ":")) + "\n"
    ).encode()


def _require(valid: bool, message: str) -> None:
    if not valid:
        raise ValueError(message)


def _positive(value: object, limit: int = 2**32 - 1) -> bool:
    return type(value) is int and 1 <= value <= limit


def _snapshot(path: Path) -> bytes:
    _require(
        not path.is_symlink() and path.is_file(), "expected a regular recovery file"
    )
    with path.open("rb") as stream:
        raw = stream.read(2**20 + 1)
    _require(len(raw) <= 2**20, "recording exceeds 1 MiB")
    return raw


def _parse(data: bytes) -> tuple[int, list[dict[str, Any]]]:
    try:
        obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
    except RecursionError as exc:
        raise ValueError("invalid recovery nesting") from exc
    _require(
        isinstance(obj, dict) and set(obj) == {"members", "events"},
        "expected members and events",
    )
    n, events = obj["members"], obj["events"]
    _require(_positive(n, 4096), "invalid group size")
    _require(
        isinstance(events, list) and 1 <= len(events) <= 4096, "expected 1..4096 events"
    )
    for i, e in enumerate(events, 1):
        op = e.get("op") if isinstance(e, dict) else None
        _require(
            isinstance(op, str)
            and op in _FIELDS
            and set(e) == {"op", *_FIELDS[op].split()},
            f"event {i}: invalid operation or fields",
        )
        assert isinstance(op, str)
        for k in _FIELDS[op].split():
            limit = n if k in {"leader", "node", "voters", "source"} else 2**32 - 1
            items = e[k] if k in {"voters", "log"} else [e[k]]
            _require(
                isinstance(items, list) and all(_positive(x, limit) for x in items),
                f"event {i}: invalid {k}",
            )
    return n, events


@dataclass
class _Log:
    members: int
    # Each replica's durable state is a prefix. A proposal is not a prefix
    # entry until commit, even if one of the followers has acknowledged it.
    tip: dict[int, int] = field(default_factory=dict)
    down: set[int] = field(default_factory=set)
    committed: list[int] = field(default_factory=list)
    term: int = 0
    leader: int = 0
    proposal: int = 0
    votes: set[int] = field(default_factory=set)
    retired: set[int] = field(default_factory=set)
    certificate: set[int] = field(default_factory=set)
    calls: list[_Call] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)

    def current(self, node: int) -> bool:
        return node not in self.down and self.tip.get(node, 0) == len(self.committed)

    def majority(self, voters: set[int]) -> None:
        n, v = self.members, len(voters)
        ok = 2 * v > n
        self.calls.append(_decision("quorum", [n, v], ok))
        _require(ok, "missing live majority")
        self.goals.append(f"{n} < {v} + {v}")
        if self.certificate:
            previous = len(self.certificate)
            overlap = len(voters & self.certificate)
            _require(overlap > 0, "disjoint certificates")
            self.goals.extend(
                [f"{previous} + {v} < {n} + {overlap} + 1", f"0 < {overlap}"]
            )
        self.certificate = voters.copy()

    def step(self, e: dict[str, Any]) -> None:
        op, node = e["op"], e.get("node", 0)
        incoming, index, value = e.get("term", 0), e.get("index", 0), e.get("value", 0)
        base = len(self.committed)
        if op == "crash":
            _require(node not in self.down, "duplicate failure")
            self.down.add(node)
            self.votes.discard(node)
            if self.proposal:
                self.retired.add(node)
            if node == self.leader:
                self.leader = self.proposal = 0
                self.votes.clear()
            return
        if op == "elect":
            voters = set(e["voters"])
            _require(incoming > self.term, "stale election")
            _require(
                len(voters) == len(e["voters"]) and e["leader"] in voters,
                "invalid voter set",
            )
            _require(all(self.current(v) for v in voters), "unavailable or stale voter")
            self.majority(voters)
            self.goals.append(f"{self.term} < {incoming}")
            self.leader, self.term = e["leader"], incoming
            self.proposal = 0
            self.votes.clear()
            return
        _require(self.leader != 0 and self.term == incoming, "no leader or fenced term")
        if op == "repair":
            source, log = e["source"], e["log"]
            _require(source != node and self.current(source), "invalid repair source")
            _require(
                node in self.down or not self.current(node),
                "replica is already current",
            )
            common = 0
            for a, b in zip(self.committed, log, strict=False):
                if a != b:
                    break
                common += 1
            ok = log == self.committed
            self.calls.append(
                _decision(
                    "recover_tip", [self.term, incoming, base, len(log), common], ok
                )
            )
            _require(ok, "repair must install the entire certified prefix")
            self.goals.extend([f"Equal {common} {base}", f"Equal {len(log)} {base}"])
            self.goals.extend(
                f"Equal {a} {b}" for a, b in zip(self.committed, log, strict=True)
            )
            self.down.discard(node)
            self.tip[node] = base
        elif op == "read":
            _require(
                self.current(node) and index <= base,
                "read requires a current replica and committed index",
            )
            stored = self.committed[index - 1]
            _require(value == stored, "read disagrees with certificate")
            self.goals.extend([f"{index} < {base} + 1", f"Equal {value} {stored}"])
        elif op == "commit":
            _require(
                self.proposal == value and index == base + 1,
                "commit does not match proposal",
            )
            self.majority(self.votes)
            self.goals.append(f"Equal {index} ({base} + 1)")
            self.committed.append(value)
            for v in self.votes:
                self.tip[v] = index
            self.votes.clear()
            self.proposal = 0
        else:
            if op == "propose":
                _require(
                    node == self.leader and not self.proposal,
                    "concurrent or nonleader proposal",
                )
                self.proposal = value
                self.retired.clear()
            else:
                _require(
                    node != self.leader and value == self.proposal,
                    "wrong follower or conflicting payload",
                )
            if op == "drop":
                _require(
                    index == base + 1 and node not in self.votes, "invalid lost message"
                )
                return
            # The wire record carries no boot id. A delayed ACK from a
            # crashed incarnation cannot count toward this proposal.
            live = self.current(node) and node not in self.retired
            match = value == self.proposal
            ok = live and match and index == base + 1
            self.calls.append(
                _decision(
                    "replica_ack",
                    [self.term, incoming, base, index, int(live), int(match)],
                    ok,
                )
            )
            _require(ok, "unavailable, stale or out-of-order acknowledgement")
            self.goals.extend(
                [
                    f"Equal {index} ({base} + 1)",
                    f"Equal {incoming} {self.term}",
                    f"Equal {value} {self.proposal}",
                ]
            )
            # A retransmission cannot manufacture an extra vote.
            self.votes.add(node)


def check_recovery(
    recording: Path | None = None,
    *,
    expected_sha256: str | None = None,
    require_formal: bool = False,
    antt: Path | None = None,
    rattle: Path | None = None,
) -> dict[str, Any]:
    raw = _example() if recording is None else _snapshot(recording)
    digest = hashlib.sha256(raw).hexdigest()
    _require(
        expected_sha256 is None or expected_sha256 == digest, "recovery digest mismatch"
    )
    members, events = _parse(raw)
    log = _Log(members)
    for pos, event in enumerate(events, 1):
        try:
            log.step(event)
        except ValueError as exc:
            raise ValueError(f"event {pos} ({event['op']}): {exc}") from exc
    _require(
        bool(log.committed) and not log.proposal,
        "expected a committed log and no open proposal",
    )
    _require(
        all(log.current(n) for n in range(1, members + 1)),
        "end of recording has failed or stale replicas",
    )
    claims = list(dict.fromkeys(log.goals))
    report = TraceProof(
        "recovery",
        "ok",
        None,
        "all replicas reached the certified prefix",
        digest,
        len(events),
        len(log.calls),
        len(claims),
    )
    strict = require_formal or antt is not None or rattle is not None
    with (
        TemporaryDirectory() as tmp,
        formal_tools(antt, rattle) if strict else nullcontext(None) as tools,
    ):
        work = Path(tmp)
        _write_projects(work, claims)
        verified = _replay(
            work,
            report,
            "ok",
            log.calls,
            tools.antt if tools else None,
            tools.rattle if tools else None,
        )
    _require(
        verified.ok and (not strict or verified.full_check),
        f"recovery verification failed: {verified.error}",
    )
    if recording is not None:
        _require(
            _snapshot(recording) == raw, "recovery file changed during verification"
        )
    return dict(
        **verified.as_dict(),
        members=members,
        term=log.term,
        commits=len(log.committed),
        failures=sum(e["op"] == "crash" for e in events),
        repairs=sum(e["op"] == "repair" for e in events),
        dropped=sum(e["op"] == "drop" for e in events),
    )


def register_recovery(commands: Any) -> None:
    p = commands.add_parser(
        "recovery", help="Check quorum commits, failover and replica repairs"
    )
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("recording", nargs="?", type=Path)
    inputs.add_argument("--example", action="store_true")
    p.add_argument("--expected-sha256")
    p.add_argument("--require-formal", action="store_true")
    p.add_argument("--antt", type=Path)
    p.add_argument("--rattle", type=Path)
    p.add_argument("--json", action="store_true")


def run_recovery(args: argparse.Namespace) -> int:
    result = check_recovery(
        args.recording,
        expected_sha256=args.expected_sha256,
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        mode = "AnTT + Rattle" if result["full_check"] else "Python replay only"
        print(
            f"PASS  {result['commits']} commits, {result['members']} replicas, {result['repairs']} repairs  {mode}"
        )
    return 0
