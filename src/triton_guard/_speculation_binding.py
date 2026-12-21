"""Bind a speculative decision stream to the original, validated records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

_Take = Callable[..., int | bool]
_COPY_CODES = {
    None: 0,
    "wrong_row": 1,
    "padding": 2,
    "slot": 3,
    "rolled_back": 4,
    "unexpected_copy": 5,
    "incomplete": 6,
    "stale_source": 7,
    "future_source": 8,
}


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("inconsistent speculative transition evidence")


@dataclass(slots=True)
class _Row:
    owner: int
    generation: int
    parents: list[int]
    width: int
    base: int
    phase: int = 0
    code: int = 0
    accepted: list[int] = field(default_factory=list)
    copies: int = 0

    def issue(self, row: int, actor: int, tag: int, action: int, take: _Take) -> int:
        result = take(
            "round_issue",
            self.base,
            row,
            self.width,
            self.owner,
            actor,
            self.generation,
            tag,
            self.phase,
            action,
            self.code,
        )
        _require(self.base == row * self.width)
        return result

    def finish(self, take: _Take) -> bool:
        closed = take(
            "finish_round", self.phase, self.code, len(self.accepted), self.copies
        )
        _require(closed is (self.phase == 2))
        if closed:
            _require(len(self.accepted) <= self.code <= len(self.parents))
            _require(self.copies == int(bool(self.accepted)))
            _require(bool(self.accepted) == bool(self.code))
        return bool(closed)

    def resolve(self, path: list[int], allowed: bool, take: _Take) -> str | None:
        if not allowed:
            _require(take("advance", self.phase, 0, self.code) == 3)
            return "duplicate_resolve"
        # Read only the addressed parent from the original tree. The next
        # link consumes the returned code, never a fresh lookup in path.
        live = len(self.parents)
        for child in path:
            parent = self.parents[child] + 1 if child < live else 0
            link = (live, child, parent, self.code)
            self.code = take("extend", *link)
            issue = take("edge_issue", *link)
            _require(take("edge", *link) is (self.code != 0))
            if self.code == 0:
                _require(child >= live or parent != link[-1])
                _require(issue == (1 if child >= live else 2))
                return "node" if issue == 1 else "path"
            _require(issue == 0)
            _require(self.code == child + 1 and parent == link[-1] and child < live)
            self.accepted.append(self.code)
        self.phase = take("advance", self.phase, 0, self.code)
        if not self.code:
            _require(self.phase == 2 and take("resolution", 0, 0) is True)
        else:
            _require(self.phase == 1)
        return None

    def address_issue(self, observed: int, take: _Take) -> str | None:
        if observed == self.code:
            return None
        if observed == 0:
            return "wrong_row"
        if observed == 1 << 32:
            return "padding"
        seen = False
        for code in self.accepted:
            result = take("path_seen", int(seen), code, observed)
            _require(result is (seen or code == observed))
            seen = bool(result)
        return "slot" if seen else "rolled_back"

    def copy(
        self, event: dict[str, Any], allowed: bool, commit: int | None, take: _Take
    ) -> str | None:
        self.copies += 1
        complete = take("resolution", len(self.accepted), self.copies)
        if self.copies > 1:
            _require(not allowed and not complete)
            return "duplicate_copy"
        row, slot = event["row"], event["slot"]
        live = len(self.parents)
        observed = take("location", row, self.width, live, slot)
        if not self.base <= slot < self.base + self.width:
            _require(observed == 0)
        elif slot >= self.base + live:
            _require(observed == 1 << 32)
        else:
            _require(self.base + observed == slot + 1)
        within = take("live_slot", row, self.width, live, slot)
        _require(within is (0 < observed <= live))
        source = event["source_generation"]
        if self.code:
            wrong = self.address_issue(observed, take)
        else:
            wrong = "rolled_back" if within else "unexpected_copy"
        issue = take(
            "copy_issue",
            self.code,
            observed,
            int(wrong == "slot"),
            self.generation,
            int(source is not None),
            0 if source is None else source,
        )
        if self.code == 0:
            _require(not allowed and not complete)
            _require(issue == _COPY_CODES[wrong])
            return wrong
        _require(allowed and bool(complete))
        selected = take("select", row, self.width, self.code)
        _require(selected + 1 == self.base + self.code)
        address = row, self.width, self.code - 1
        if source is None:
            # Missing producer metadata permits only a slot contradiction.
            _require(
                take("slot", *address) == selected
                and selected != slot
                and wrong is not None
                and issue == _COPY_CODES[wrong]
            )
            return wrong
        tag_issue = None
        if self.generation != source:
            newer = take("newer", self.generation, source)
            _require(newer is (self.generation < source))
            tag_issue = "future_source" if newer else "stale_source"
        matches = take("copy", *address, self.generation, source, slot)
        _require(matches is (selected == slot and self.generation == source))
        _require(commit is not None and matches is (commit == 2))
        _require(issue == _COPY_CODES[wrong or tag_issue])
        if commit != 2:
            _require(wrong is not None or tag_issue is not None)
            return wrong or tag_issue
        _require(wrong is None and tag_issue is None)
        self.phase = commit
        return None


def bind(events: list[dict[str, Any]], take: _Take) -> tuple[str, int | None]:
    """Consume typed results in event order, including the first contradiction.

    The caller checks every requested command and argument against the wire
    stream, checks exhaustion, and verifies the results with the driver.
    """
    rows: dict[int, _Row] = {}
    aliases: dict[str, int] = {}
    pool = 0
    words: dict[int, tuple[int, int]] = {}

    def chain(
        row: int, position: int, actor: int, tag: int, mode: int, allowed: bool
    ) -> None:
        state = rows.get(row)
        old = words.get(row)
        last, carried = old or (0, 0)
        previous = events[last - 1]["row"] if last else row
        _require(previous == row and (state is None) == (old is None))
        current = state.generation if state else 0
        owner = state.owner if state else 0
        code = state.code if state and mode else 0
        result = take(
            "round_chain",
            carried,
            previous,
            row,
            last,
            position,
            current,
            tag,
            owner,
            actor,
            mode,
            code,
        )
        _require(type(result) is int)
        if not allowed:
            _require(result == 2**64 - 1)
            return
        generation, low = divmod(result, 2**32)
        _require(generation == tag and position > last)
        if last:
            _require(carried < result)
        if not mode:
            _require(low == 0)
            if last:
                _require(divmod(carried, 2**32) == (current, 2**32 - 2))
        else:
            _require(current == tag and actor == owner)
            _require(divmod(carried, 2**32) == (current, code if mode == 2 else 0))
            _require(low == (code if mode == 1 and code else 2**32 - 2))
        words[row] = position, result

    for position, event in enumerate(events, 1):
        row, tag = event["row"], event["generation"]
        actor = aliases.setdefault(event["request"], len(aliases))
        if event["op"] == "verify":
            old = rows.get(row)
            parents, width = event["parents"], event["capacity"]
            pool = pool or width
            live = len(parents)
            _require(0 < live <= width == pool)
            closed = fresh = True
            if old is not None:
                issue = old.issue(row, actor, tag, 3, take)
                closed = old.finish(take)
                admitted = take("newer", old.generation, tag)
                _require(admitted is (old.generation < tag))
                fresh = bool(admitted)
                _require(issue == (2 if not fresh else 0 if closed else 3))
            base = take(
                "open_round",
                int(old is not None),
                old.phase if old else 0,
                old.generation if old else 0,
                tag,
                row,
                pool,
                width,
                live,
            )
            for child, parent in enumerate(parents):
                _require(take("draft_parent", live, child, parent + 1) is True)
            chain(row, position, actor, tag, 0, fresh and closed)
            if not fresh:
                _require(base == (1 << 64) - 1)
                return "stale_generation", int(event["step"])
            _require(closed and base == row * width)
            rows[row] = _Row(actor, tag, parents, width, base)
            continue

        _require(row in rows)
        state = rows[row]
        identity = state.owner, actor, state.generation, tag
        action = int(event["op"] == "copy")
        if state.owner != actor or tag != state.generation or state.phase != action:
            chain(row, position, actor, tag, action + 1, False)
        commit = None
        if action:
            proposed = take("advance", state.phase, action, state.code)
            _require(proposed == (2 if state.phase == 1 else 3))
            if event["source_generation"] is not None:
                commit = take(
                    "commit",
                    state.phase,
                    state.code,
                    row,
                    state.width,
                    len(state.parents),
                    *identity,
                    event["source_generation"],
                    event["slot"],
                )
                _require(commit == 3 or commit == proposed == 2)
        if tag != state.generation:
            _require(tag < state.generation)
            _require(take("newer", state.generation, tag) is False)
        issue = state.issue(row, actor, tag, action, take)
        allowed = take("round", *identity, state.phase, action) is True
        if state.owner != actor or state.generation != tag:
            _require(not allowed and commit in (None, 3))
            _require(issue == (2 if state.generation != tag else 4))
            mismatch = "stale_generation" if issue == 2 else "wrong_request"
            return mismatch, int(event["step"])
        _require(allowed is (state.phase == action))
        if allowed:
            _require(issue == 0)
        elif action == 0:
            _require(issue == 5)
        else:
            _require(state.phase == 2 and issue == (6 if state.copies else 7))
        if action:
            reason = state.copy(event, allowed, commit, take)
        else:
            reason = state.resolve(event["accepted"], allowed, take)
        if reason:
            return reason, int(event["step"])
        chain(row, position, actor, tag, action + 1, True)
    _require(bool(rows))
    for row, state in rows.items():
        _require(divmod(words[row][1], 2**32) == (state.generation, 2**32 - 2))
        _require(state.issue(row, state.owner, state.generation, 2, take) == 0)
        _require(state.finish(take))
    return "ok", None
