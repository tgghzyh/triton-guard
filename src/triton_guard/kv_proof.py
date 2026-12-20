"""Recover concrete evidence from the reduced rows, independent of prefix tracking."""

from __future__ import annotations

from typing import Any

_Event = dict[str, Any]


def _row(event: _Event, alias: str) -> int:
    try:
        aliases: list[str] = event["requests"]
        return aliases.index(alias)
    except ValueError as exc:
        raise ValueError("missing witness request") from exc


def kv_witness(events: list[_Event], finding: _Event) -> dict[str, int]:
    """Require the endpoint observations and check physical slot identities."""
    if finding["kind"] not in {"prefix_overwrite", "page_changed"}:
        raise ValueError("expected prefix_overwrite or page_changed")
    first, last = events[0], events[-1]
    alias = finding["request"]
    if (
        first["step"] != finding["previous_step"]
        or last["step"] != finding["step"]
        or any(alias in e["requests"] for e in events[1:-1])
    ):
        raise ValueError("expected a reduced window between consecutive observations")
    size = first["block_size"]
    for i, event in enumerate(events):
        if (
            event["step"] != first["step"] + i
            or event["block_size"] != size
            or event["num_blocks"] != first["num_blocks"]
        ):
            raise ValueError("incomplete witness window")
    before, after = _row(first, alias), _row(last, alias)
    length = first["lengths"][before]
    if length != last["prefix_lengths"][after]:
        raise ValueError("the old prefix was not resumed")
    old = first["block_table"][before]
    new = last["block_table"][after]
    base = dict(
        previous=first["step"],
        resume=last["step"],
        capacity=size,
        pool=first["num_blocks"],
        length=length,
        prior_row=before,
        resume_row=after,
    )
    if finding["kind"] == "page_changed":
        logical = finding["logical_block"]
        if (
            logical * size >= length
            or old[:logical] != new[:logical]
            or old[logical] == new[logical]
            or old[logical] != finding["expected"]
            or new[logical] != finding["actual"]
        ):
            raise ValueError("page change does not match the prefix")
        return dict(
            base,
            logical=logical,
            old=old[logical],
            new=new[logical],
            offset=0,
            slot=old[logical] * size,
            new_slot=new[logical] * size,
        )
    if old != new[: len(old)]:
        raise ValueError("the cached pages changed")
    # Assign dense identities, preserving equality rather than interpreting
    # decimal suffixes. Distinct aliases such as r01 and r1 stay distinct.
    aliases = list(dict.fromkeys(r for e in events for r in e["requests"]))
    page_index = {page: i for i, page in reversed(list(enumerate(old)))}
    # Look up actual slot entries in the writer's row. The streaming
    # checker instead tracks page holders and the first overlapping offset.
    for event in events[1:-1]:
        cursor = 0
        for row, writer in enumerate(event["requests"]):
            start = event["prefix_lengths"][row]
            end = event["lengths"][row]
            for position in range(start, end):
                slot = event["slot_mapping"][cursor]
                cursor += 1
                page, offset = divmod(slot, size)
                if page not in page_index:
                    continue
                logical = page_index[page]
                cached = min(size, length - logical * size)
                if offset >= cached:
                    continue
                writer_block = position // size
                if (
                    writer != finding["other_request"]
                    or writer == alias
                    or event["step"] != finding["write_step"]
                    or slot != finding["slot"]
                    or event["block_table"][row][writer_block] != page
                    or position % size != offset
                ):
                    raise ValueError(
                        "first overlapping write disagrees with the report"
                    )
                return dict(
                    base,
                    logical=logical,
                    old=old[logical],
                    writer_page=event["block_table"][row][writer_block],
                    owner=aliases.index(alias),
                    writer=aliases.index(writer),
                    new=new[logical],
                    offset=offset,
                    slot=slot,
                    write=event["step"],
                    writer_row=row,
                    writer_block=writer_block,
                    writer_start=start,
                    writer_end=end,
                    write_index=cursor - 1,
                    position=position,
                    cached=cached,
                    stop=min(size, end - writer_block * size),
                )
    raise ValueError("no overlapping append in the observed window")


def kv_goals(kind: str, w: dict[str, int]) -> str:
    """Only trusted labels and natural-number literals enter the AnTT project."""
    goals: list[str] = []

    def goal(name: str, claim: str) -> None:
        goals.extend([f"pub kv_{name} : {claim}", f"kv_{name} = omega", ""])

    size, offset = w["capacity"], w["offset"]
    old, new = w["old"], w["new"]
    goal("steps", f"{w['previous']} < {w['resume']}")
    goal("live", f"{w['logical']} * {size} + {offset} < {w['length']}")
    goal("offset", f"{offset} < {size}")
    goal("old_page", f"{old} < {w['pool']}")
    goal("new_page", f"{new} < {w['pool']}")
    goal("old", f"Equal ({old} * {size} + {offset}) {w['slot']}")
    if kind == "page_changed":
        goal("new", f"Equal ({new} * {size} + {offset}) {w['new_slot']}")
        low, high = sorted((old, new))
        goal("changed", f"{low} * {size} + {offset} < {high} * {size} + {offset}")
    elif kind == "prefix_overwrite":
        low, high = sorted((w["owner"], w["writer"]))
        goal("different_requests", f"{low} < {high}")
        goal("written_page", f"Equal {old} {w['writer_page']}")
        goal("pause", f"{w['previous']} < {w['write']}")
        goal("return", f"{w['write']} < {w['resume']}")
        goal("same", f"Equal ({new} * {size} + {offset}) {w['slot']}")
        goal(
            "writer", f"Equal ({w['writer_block']} * {size} + {offset}) {w['position']}"
        )
        goal("starts", f"{w['writer_start']} < {w['position']} + 1")
        goal("ends", f"{w['position']} < {w['writer_end']}")
        goal("nonempty", f"{offset} < {w['stop']}")
        goal("bound", f"{w['stop']} < {size} + 1")
        goal("cached", f"{w['cached']} < {size} + 1")
        goal("inside", f"{w['logical']} * {size} + {w['cached']} < {w['length']} + 1")
        goal("overlap", f"{offset} < {w['cached']}")
    else:
        raise ValueError("unsupported KV proof")
    return "\n".join(goals)
