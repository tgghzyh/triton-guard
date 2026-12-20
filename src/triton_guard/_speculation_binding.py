"""Bind a speculative decision stream to the original, validated records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_Take = Callable[..., int | bool]


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("inconsistent speculative transition evidence")


@dataclass(slots=True)
class _Row:
    owner: int
    generation: int
    parents: list[int]
    width: int
    phase: int = 0
    code: int = 0
    accepted: int = 0
    copies: int = 0

    def resolve(self, path: list[int], allowed: bool, take: _Take) -> bool:
        if not allowed:
            _require(take("advance", self.phase, 0, self.code) == 3)
            return False
        # Read only the addressed parent from the original tree. The next
        # link consumes the returned code, never a fresh lookup in path.
        live = len(self.parents)
        for child in path:
            parent = self.parents[child] + 1 if child < live else 0
            link = (live, child, parent, self.code)
            self.code = take("extend", *link)
            _require(take("edge", *link) is (self.code != 0))
            if self.code == 0:
                return False
            _require(self.code == child + 1)
            self.accepted += 1
        self.phase = take("advance", self.phase, 0, self.code)
        if not self.code:
            _require(self.phase == 2 and take("resolution", 0, 0) is True)
        else:
            _require(self.phase == 1)
        return True

    def copy(
        self, event: dict[str, Any], allowed: bool, commit: int | None, take: _Take
    ) -> bool:
        self.copies += 1
        complete = take("resolution", self.accepted, self.copies)
        if self.copies > 1:
            _require(not allowed and not complete)
            return False
        row, slot = event["row"], event["slot"]
        live = len(self.parents)
        within = take("live_slot", row, self.width, live, slot)
        _require(within is (0 <= slot - row * self.width < live))
        if self.code == 0:
            _require(not allowed and not complete)
            return False
        _require(allowed and bool(complete))
        selected = take("select", row, self.width, self.code)
        _require(selected + 1 == row * self.width + self.code)
        source = event["source_generation"]
        address = row, self.width, self.code - 1
        if source is None:
            # Missing producer metadata permits only a slot contradiction.
            _require(take("slot", *address) == selected and selected != slot)
            return False
        if self.generation != source:
            _require(
                take("newer", self.generation, source) is (self.generation < source)
            )
        matches = take("copy", *address, self.generation, source, slot)
        _require(matches is (selected == slot and self.generation == source))
        _require(commit is not None and matches is (commit == 2))
        if commit != 2:
            return False
        self.phase = commit
        return True


def bind(events: list[dict[str, Any]], take: Callable[..., int | bool]) -> int | None:
    """Consume typed results in event order, including the first contradiction.

    The caller checks every requested command and argument against the wire
    stream, checks exhaustion, and verifies the results with the driver.
    """
    rows: dict[int, _Row] = {}
    aliases: dict[str, int] = {}
    for event in events:
        row, tag = event["row"], event["generation"]
        actor = aliases.setdefault(event["request"], len(aliases))
        if event["op"] == "verify":
            if row in rows:
                old = rows[row]
                admitted = take("newer", old.generation, tag)
                _require(admitted is (old.generation < tag))
                if not admitted:
                    return int(event["step"])
                _require(old.phase == 2)
            rows[row] = _Row(actor, tag, event["parents"], event["capacity"])
            continue

        _require(row in rows)
        state = rows[row]
        identity = state.owner, actor, state.generation, tag
        action = int(event["op"] == "copy")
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
            _require(take("newer", state.generation, tag) is False)
        allowed = take("round", *identity, state.phase, action) is True
        if state.owner != actor or state.generation != tag:
            _require(not allowed and commit in (None, 3))
            return int(event["step"])
        _require(allowed is (state.phase == action))
        if action:
            if not state.copy(event, allowed, commit, take):
                return int(event["step"])
        elif not state.resolve(event["accepted"], allowed, take):
            return int(event["step"])
    _require(bool(rows) and all(state.phase == 2 for state in rows.values()))
    return None
