"""Check speculative sampler, tensor-parallel candidates and budget recordings."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .numerics import _formal
from .proof_suite import _Call, _decision
from .trace import unique_fields

_MAX_ITEMS = 65536


def _int(value: Any, low: int = 0, high: int = 2**31 - 1) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"expected an integer in [{low}, {high}]")
    return value


def _list(values: Any, *, empty: bool = False) -> list[Any]:
    if (
        not isinstance(values, list)
        or len(values) > _MAX_ITEMS
        or (not empty and not values)
    ):
        raise ValueError("invalid array length")
    return values


def _keys(row: dict[str, Any], fields: str) -> None:
    expected = {"kind", *fields.split()}
    if set(row) != expected:
        raise ValueError("expected fields " + ", ".join(sorted(expected)))


@dataclass(frozen=True)
class DecodeReport:
    records: int
    tokens: int
    requests: int
    formal: bool
    decisions: int
    claims: int


@dataclass
class _Facts:
    calls: dict[_Call, None] = field(default_factory=dict)
    goals: dict[str, None] = field(default_factory=dict)
    tokens: int = 0
    requests: int = 0

    def equal(self, a: int, b: int, what: str) -> None:
        if a != b:
            raise ValueError(f"{what} expected {a}, observed {b}")
        # Rattle joined reserves zero for a missing value.
        self.calls[_decision("joined", [a + 1, b + 1], True)] = None
        self.goals[f"Equal {a} {b}"] = None

    def below(self, a: int, b: int, what: str) -> None:
        if a >= b:
            raise ValueError(f"{what} expected {a} < {b}")
        self.calls[_decision("ordered", [a, b], True)] = None
        self.goals[f"{a} < {b}"] = None

    def rejection(self, row: dict[str, Any]) -> None:
        _keys(row, "drafts reference observed")
        drafts = [_int(d, -1) for d in _list(row["drafts"], empty=True)]
        # The first placeholder terminates the prefix, even if a later slot
        # still contains an ID. The recovery or bonus adds exactly one token.
        limit = drafts.index(-1) if -1 in drafts else len(drafts)
        ref, obs = _list(row["reference"]), _list(row["observed"])
        self.equal(len(ref), len(obs), "returned count")
        self.below(len(obs) - 1, limit + 1, "accepted past first placeholder or bonus")
        for j, (x, y) in enumerate(zip(ref, obs, strict=True)):
            self.equal(_int(x), _int(y), f"output token {j}")
            if j + 1 < len(obs):
                self.equal(drafts[j], y, f"accepted draft {j}")
        self.tokens += len(obs)
        self.requests += 1

    def candidates(self, row: dict[str, Any]) -> None:
        _keys(row, "vocab reference observed")
        size = _int(row["vocab"], 1)
        ref, obs = _list(row["reference"]), _list(row["observed"])
        self.equal(len(ref), len(obs), "candidate count")
        seen = set()
        for j, (x, y) in enumerate(zip(ref, obs, strict=True)):
            # ID and signed int32 view of the FP32 score. Preserve signed zero.
            if len(_list(x)) != 2 or len(_list(y)) != 2:
                raise ValueError("expected [token, fp32_bits]")
            a, b = _int(x[0]), _int(y[0])
            self.below(a, size, f"candidate {j} outside vocabulary")
            self.equal(a, b, f"candidate {j} token")
            if b in seen:
                raise ValueError(f"duplicate candidate {j}")
            seen.add(b)
            u, v = (_int(t[1], -(2**31)) & 0xFFFFFFFF for t in (x, y))
            if (u & 0x7FFFFFFF) > 0x7F800000 or u == 0x7F800000:
                raise ValueError(f"invalid score for candidate {j}")
            self.equal(u, v, f"candidate {j} score bits")
        self.tokens += len(obs)
        self.requests += 1

    def budget(self, row: dict[str, Any]) -> None:
        _keys(row, "scores budget observed")
        scores, observed = _list(row["scores"]), _list(row["observed"])
        budget = _int(row["budget"], 0, _MAX_ITEMS)
        if len(scores) != len(observed):
            raise ValueError("missing request allocation")
        ranked = []
        for i, req in enumerate(scores):
            prev = 0x3F800000
            for step, bits in enumerate(_list(req, empty=True)):
                # Positive FP32 survival probabilities order like their bits.
                value = _int(bits, 0, prev)
                prev = value
                ranked.append((-value, i, step))
            if len(ranked) > _MAX_ITEMS:
                raise ValueError("too many draft slots")
        self.below(budget, len(ranked) + 1, "budget exceeds capacity")
        # Independent stable reference. No GPU threshold search is reproduced.
        expected = [0] * len(scores)
        ranked.sort()
        for _, i, _ in ranked[:budget]:
            expected[i] += 1
        if 0 < budget < len(ranked):
            # Check both sides of the cut. At equal scores, the first losing
            # slot must follow the last winner in request and then step order.
            a, left, step = ranked[budget - 1]
            b, right, other = ranked[budget]
            if a != b:
                self.below(-b, -a, "survival cutoff")
            else:
                self.equal(-a, -b, "cutoff tie")
                if left == right:
                    self.below(step, other, "tie within a request")
                else:
                    self.below(left, right, "tie across requests")
        total = 0
        for i, (n, actual) in enumerate(zip(expected, observed, strict=True)):
            count = _int(actual)
            self.below(count, len(scores[i]) + 1, f"request {i} over capacity")
            self.equal(n, count, f"request {i} allocation")
            total += count
        self.equal(budget, total, "total draft budget")
        self.requests += len(scores)


def check_spec_decode(
    records: Iterable[dict[str, Any]],
    *,
    require_formal: bool = False,
    antt: Path | None = None,
    rattle: Path | None = None,
) -> DecodeReport:
    """Check ordered, unpadded output rows. Raises at the first inconsistency.

    Python derives the prefix and stable global allocation. With require_formal,
    Rattle and AnTT additionally replay the distinct integer comparisons.
    """
    facts = _Facts()
    handlers = {
        "rejection": facts.rejection,
        "candidates": facts.candidates,
        "budget": facts.budget,
    }
    count = 0
    for count, row in enumerate(records, 1):
        try:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("kind"), str)
                or row["kind"] not in handlers
            ):
                raise ValueError("unknown speculative record kind")
            handlers[row["kind"]](row)
        except ValueError as exc:
            raise ValueError(f"record {count} {exc}") from exc
    if not count:
        raise ValueError("empty speculative recording")
    if require_formal:
        _formal(list(facts.calls), list(facts.goals), antt, rattle)
    elif antt or rattle:
        raise ValueError("explicit checkers require --require-formal")
    return DecodeReport(
        count,
        facts.tokens,
        facts.requests,
        require_formal,
        len(facts.calls),
        len(facts.goals),
    )


def _read(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            try:
                yield json.loads(line, object_pairs_hook=unique_fields)
            except ValueError as exc:
                raise ValueError(f"line {n} {exc}") from exc


def register_spec_decode(commands: Any) -> None:
    p = commands.add_parser(
        "spec-decode", help="Replay speculative sampler, TP and budget rows"
    )
    p.add_argument("recording", type=Path)
    p.add_argument("--require-formal", action="store_true")
    p.add_argument("--rattle", type=Path)
    p.add_argument("--antt", type=Path)


def run_spec_decode(args: argparse.Namespace) -> int:
    report = check_spec_decode(
        _read(args.recording),
        require_formal=args.require_formal,
        antt=args.antt,
        rattle=args.rattle,
    )
    print(json.dumps(asdict(report), sort_keys=True))
    return 0
