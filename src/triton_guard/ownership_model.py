"""Extract ownership, retirement and copy obligations for one KV pool."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .lifetime import _advance, _Page, _validate

_Record = dict[str, Any]
_VECTORS = ("before", "retained", "copied")
_SNAPSHOT = {"words", *_VECTORS}
_ALLOC, _SHARE, _DROP, _READ, _WRITE = range(5)
_ACTION = {
    "alloc": _ALLOC,
    "share": _SHARE,
    "release": _DROP,
    "detach": _DROP,
    "read": _READ,
    "write": _WRITE,
}
_INVALID = 1 << 32


def _issue(action: int, tag: int, page: _State | None, member: int) -> int:
    """Predict the diagnostic before any scalar state is updated."""
    if page is None:
        return 0 if action == _ALLOC else 8
    current = page.generation
    if action == _ALLOC:
        if tag > current + 1:
            return 8
        if page.refs:
            return 1
        return 2 if tag <= current else 0
    if tag < current:
        return 3 if action == _WRITE else 2
    if tag > current:
        return 8
    if not page.refs:
        return 4
    if action == _SHARE:
        if member:
            return 5
        return 8 if page.refs == _INVALID - 1 else 0
    if not member:
        return 6
    if action == _WRITE and (page.frozen or page.refs > 1):
        return 7
    return 0


def _word(value: Any) -> bool:
    return type(value) is int and 0 <= value < 2**32


def _check_events(events: list[_Record]) -> None:
    """Validate the whole input, including events after the first violation."""
    if not events:
        raise ValueError("expected at least one ownership event")
    previous = -1
    for index, e in enumerate(events, 1):
        if not isinstance(e, dict):
            raise ValueError(f"event {index} must be an object")
        metadata = e
        if e.get("op") == "detach":
            metadata = {k: v for k, v in e.items() if k not in _SNAPSHOT}
            for name in _VECTORS:
                if name in e and (
                    not isinstance(e[name], list) or not all(map(_word, e[name]))
                ):
                    raise ValueError(f"event {index} needs u32 words in {name}")
            if "words" in e and (not _word(e["words"]) or e["words"] == 0):
                raise ValueError(f"event {index} needs a positive u32 word count")
        for key in ("step", "block", "generation", "target", "target_generation"):
            if key in metadata and not _word(metadata[key]):
                raise ValueError(f"event {index} needs a u32 {key}")
        previous = _validate(metadata, previous)


def _compare(left: int, right: int, expression: str | None = None) -> str:
    """Prove the observed numeric relation, even when equality failed."""
    lhs = expression or str(left)
    if left == right:
        return f"Equal {lhs} {right}"
    return f"{lhs} < {right}" if left < right else f"{right} < {lhs}"


@dataclass
class _State:
    """Last admitted scalar outputs and a sparse map of live alias bits."""

    generation: int
    refs: int
    frozen: int
    live: set[int] = field(default_factory=set)


@dataclass
class _Update:
    block: int
    actor: int
    old_refs: int
    member: int
    state: _State

    def commit(self, states: dict[int, _State], expected: _Page, request: str) -> None:
        # owner_member preserves every other alias for a non-allocation.
        # A fresh generation has its own empty set. Only the actor changes.
        state = self.state
        if self.member:
            state.live.add(self.actor)
        else:
            state.live.discard(self.actor)
        if (
            state.generation != expected.generation
            or state.refs != len(state.live)
            or state.refs != len(expected.holders)
            or state.frozen != int(expected.readonly)
            or self.member != int(request in expected.holders)
        ):
            raise ValueError("ownership transition disagrees with the lifetime checker")
        states[self.block] = state


@dataclass
class _Evidence:
    calls: list[tuple[str, list[int], bool | int]] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)

    def _bound(self) -> None:
        if max(len(self.calls), len(self.goals)) > 65536:
            raise ValueError("too many ownership obligations for one proof")

    def result(self, kind: str, step: int | None, detail: str) -> _Record:
        self._bound()
        if kind == "incomplete":
            return dict(kind=kind, step=step, detail=detail, calls=[], goals=[])
        return dict(
            kind=kind, step=step, detail=detail, calls=self.calls, goals=self.goals
        )

    def transition(
        self, block: int, actor: int, action: int, tag: int, page: _State | None
    ) -> _Update | None:
        """Predict the scalar returns checked by the compiled Rattle driver."""
        old = page or _State(0, 0, 0)
        current, refs, frozen = old.generation, old.refs, old.frozen
        member = int(actor in old.live)
        known = int(page is not None)
        issue = _issue(action, tag, page, member)
        self.calls.append(
            ("owner_issue", [action, known, tag, current, refs, member, frozen], issue)
        )
        valid = issue == 0
        if action == _ALLOC:
            stamp = tag if valid else _INVALID
            self.calls.append(("owner_stamp", [known, refs, current, tag], stamp))
            self.goals.append(_compare(refs, 0))
            if known:
                self.goals.append(_compare(current + 1, tag, f"({current} + 1)"))
                self.calls.append(("reusable", [refs, current, tag], valid))
            if not valid:
                return None
            current = stamp
            self.goals.append(_compare(stamp, tag))
        elif action == _WRITE:
            self.goals.extend(
                [
                    _compare(tag, current),
                    _compare(refs, 1),
                    _compare(member, 1),
                    _compare(frozen, 0),
                ]
            )
        else:
            joining = int(action == _SHARE)
            self.goals.extend(
                [
                    _compare(tag, current),
                    _compare(refs, 0),
                    _compare(member + joining, 1, f"({member} + {joining})"),
                ]
            )

        count = refs + int(action in (_ALLOC, _SHARE)) - int(action == _DROP)
        args = [tag, current, refs, member, frozen]
        self.calls.append(("owner_refs", [action, *args], count if valid else _INVALID))
        if action == _WRITE:
            self.calls.append(("writable", args, valid))
        elif action != _ALLOC:
            self.calls.append(("reference", [*args[:4], int(action == _SHARE)], valid))
        if not valid:
            return None

        held = int(action != _DROP)
        locked = action if action in (_ALLOC, _SHARE) else frozen
        self.calls.extend(
            [
                ("owner_member", [action, actor, actor, member], held),
                ("owner_frozen", [action, frozen], locked),
                (
                    "owner_post",
                    [action, refs, member, frozen, count, held, locked],
                    True,
                ),
            ]
        )
        # Conservation across a single alias update. Addition avoids signed
        # subtraction in the generated natural-number obligations.
        self.goals.append(f"Equal ({refs} + {held}) ({count} + {member})")
        if action != _ALLOC:
            self.goals.append(f"{locked} < 2")
            if frozen:
                self.goals.append(f"Equal {locked} 1")
        live = set() if action == _ALLOC else old.live
        return _Update(block, actor, refs, held, _State(current, count, locked, live))

    def _commit_copy(
        self, src: _Update, dst: _Update, words: int, verified: int
    ) -> None:
        args = [
            src.block,
            dst.block,
            src.actor,
            dst.actor,
            src.old_refs,
            src.state.refs,
            src.member,
            dst.state.refs,
            dst.member,
            dst.state.frozen,
            words,
            verified,
        ]
        self.calls.append(("detach_commit", args, words == verified))
        self.goals.extend(
            (
                f"Equal {src.actor} {dst.actor}",
                f"Equal {src.old_refs} ({src.state.refs} + {dst.state.refs})",
                _compare(verified, words),
            )
        )

    def detach(
        self,
        e: _Record,
        snapshots: dict[int, list[int]],
        src: _Update,
        dst: _Update,
    ) -> _Record | None:
        step, block, target = e["step"], e["block"], e["target"]
        if not _SNAPSHOT.issubset(e) or any(
            len(e[name]) != e["words"] for name in _VECTORS
        ):
            return self.result("incomplete", step, "need a complete detach snapshot")
        earlier = snapshots.get(block)
        if earlier is not None and len(earlier) != e["words"]:
            return self.result("incomplete", step, "observed copy extent changed")
        self.goals.extend([_compare(block, target), f"0 < {e['words']}"])
        for i, (before, retained, copied) in enumerate(
            zip(e["before"], e["retained"], e["copied"], strict=True)
        ):
            self._bound()
            # Check the synchronized copy first. Then check that an earlier
            # snapshot still agrees if no write or reuse intervened.
            values = [before] if earlier is None else [before, earlier[i]]
            for expected in values:
                args = [block, target, expected, retained, copied]
                issue = 1 if expected != retained else 2 if expected != copied else 0
                self.calls.append(("cow_issue", [expected, retained, copied], issue))
                self.calls.append(("cow", args, issue == 0))
                self.goals.extend(
                    [_compare(expected, retained), _compare(expected, copied)]
                )
                if issue:
                    self._commit_copy(src, dst, e["words"], i)
                    source = issue == 1
                    return self.result(
                        "source_changed" if source else "copy_mismatch",
                        step,
                        f"block {block if source else target} word {i} expected {expected}, "
                        f"observed {retained if source else copied}",
                    )
        self._commit_copy(src, dst, e["words"], e["words"])
        snapshots[block] = e["retained"]
        snapshots[target] = e["copied"]
        return None


@dataclass
class _History:
    """An incremental ownership check used by both page and ticket traces."""

    pages: dict[int, _Page] = field(default_factory=dict)
    states: dict[int, _State] = field(default_factory=dict)
    aliases: dict[str, int] = field(default_factory=dict)
    snapshots: dict[int, list[int]] = field(default_factory=dict)
    evidence: _Evidence = field(default_factory=_Evidence)
    edges: dict[int, tuple[int, int, int]] = field(default_factory=dict)

    def edge(
        self,
        block: int,
        tag: int,
        position: int,
        pending: int,
        action: int,
        allocate: bool,
    ) -> tuple[int, int, int]:
        """Stage a page transition. Only an admitted event may publish it."""
        old = self.states.get(block)
        previous_block, previous, prior = self.edges.get(block, (block, 0, 0))
        current, refs = (old.generation, old.refs) if old is not None else (0, 0)
        mode = int(old is not None) if allocate else action + 2
        after = pending + (1 if action == 1 else -1 if action else 0)
        blocked = action == 0 and pending != 0
        if blocked:
            after = 0
        if (
            not _word(after)
            or previous >= position
            or previous_block != block
            or prior != (current << 32) + pending
            or bool(previous) != bool(old)
        ):
            raise ValueError("page chain disagrees with the previous event")
        next_state = 2**64 - 1 if blocked else (tag << 32) + after
        args = [
            prior,
            previous_block,
            block,
            previous,
            position,
            current,
            tag,
            refs,
            pending,
            after,
            mode,
        ]
        self.evidence.calls.append(("page_chain", args, next_state))
        self.evidence.goals.extend(
            (
                f"Equal {previous_block} {block}",
                f"{previous} < {position}",
                f"Equal ({current} * 4294967296 + {pending}) {prior}",
            )
        )
        if not blocked:
            self.evidence.goals.append(
                f"Equal ({tag} * 4294967296 + {after}) {next_state}"
            )
        return block, position, next_state

    def admit(
        self, e: _Record, position: int, action: int = 0, pending: int = 0
    ) -> _Record | None:
        evidence, states = self.evidence, self.states
        evidence._bound()
        op, step = e["op"], e["step"]
        if op == "gap":
            return evidence.result("incomplete", step, "missing page history")
        block, request = e["block"], e["request"]
        if op != "alloc" and block not in states:
            return evidence.result("incomplete", step, "missing source allocation")
        # Intern strings by exact identity. In particular, r01 and r1 differ.
        actor = self.aliases.setdefault(request, len(self.aliases))
        source = evidence.transition(
            block, actor, _ACTION[op], e["generation"], states.get(block)
        )
        dest = None
        if source is not None and op == "detach":
            dst = e["target"]
            dest = evidence.transition(
                dst, actor, _ALLOC, e["target_generation"], states.get(dst)
            )
        allowed = source is not None and (op != "detach" or dest is not None)
        # Cross-check the existing lifetime implementation on its own map.
        # Stage both sides of a detach before changing either alias set.
        failure = _advance(self.pages, e, step)
        if allowed != (failure is None):
            raise ValueError("ownership decision disagrees with the lifetime checker")
        if failure is not None:
            return evidence.result(failure.kind, step, str(failure))
        staged = [
            self.edge(block, e["generation"], position, pending, action, op == "alloc")
        ]
        if source is not None and dest is not None:
            staged.append(
                self.edge(dest.block, e["target_generation"], position, 0, 0, True)
            )
            mismatch = evidence.detach(e, self.snapshots, source, dest)
            if mismatch is not None:
                return mismatch
        elif op == "alloc" or (op == "write" and action != 1):
            self.snapshots.pop(block, None)
        for update in (source, dest):
            if update is not None:
                update.commit(states, self.pages[update.block], request)
        for edge in staged:
            self.edges[edge[0]] = edge
        return None


def analyze(events: list[_Record]) -> _Record:
    """Replay ownership metadata and check all supplied copy observations."""
    _check_events(events)
    history = _History()
    for position, e in enumerate(events, 1):
        failure = history.admit(e, position)
        if failure is not None:
            return failure

    if all(e["op"] == "alloc" for e in events):
        return history.evidence.result(
            "incomplete", events[-1]["step"], "only initial allocations observed"
        )
    return history.evidence.result(
        "ok", None, "observed ownership and copy decisions agree"
    )
