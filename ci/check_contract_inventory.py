"""Check static links among library contracts, named mutations and replay cases."""

from __future__ import annotations

import argparse
import ast
import json
import re
import shlex
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = (
    "rattle/src/lib.rt",
    "rattle/check.sh",
    "rattle/replay/src/main.rt",
    "rattle/replay/compare.py",
    "rattle/replay/model-cases.json",
    "rattle/replay/layout-cases.json",
    "src/triton_guard/cases.json",
)

# Reviewed minimum number of distinct input vectors per function. Listing
# the names independently also catches a simultaneous deletion in all files.
GROUPS = {
    "layout": {
        "row_one_matches": 0,
        "packed_gap": 0,
        "row_offset": 0,
        "wide_product": 0,
        "product_fits": 0,
        "layout_inside": 8,
        "layout_last_safe": 9,
        "layout_first": 19,
        "layout_kind": 19,
        "layout_boundary": 18,
    },
    "prefix": {
        "physical_slot": 2,
        "prefix_overlap": 2,
        "prefix_conflict": 3,
        "same_slot": 2,
        "generation_matches": 2,
        "prefix_transition": 9,
        "prefix_extent": 4,
        "prefix_remap_total": 4,
        "prefix_hit_total": 6,
        "prefix_earlier": 5,
        "prefix_protected": 11,
        "prefix_mapped": 17,
        "prefix_ordered": 6,
        "prefix_diagnosis": 9,
        "prefix_entry": 4,
        "prefix_chain": 15,
    },
    "ownership": {
        "write_permitted": 5,
        "cow_cell": 4,
        "page_reusable": 5,
        "reference_valid": 7,
        "owner_stamp": 5,
        "owner_refs": 13,
        "owner_frozen": 4,
        "owner_member": 5,
        "owner_issue": 23,
        "cow_issue": 5,
        "owner_post": 12,
        "detach_commit": 15,
    },
    "speculation": {
        "copy_matches": 3,
        "accepted_edge": 7,
        "resolution_complete": 5,
        "round_action": 6,
        "strictly_newer": 5,
        "extend_path": 7,
        "advance_round": 8,
        "selected_slot": 3,
        "slot_in_draft": 6,
        "commit_copy": 12,
        "open_round": 14,
        "draft_parent": 7,
        "finish_round": 10,
        "draft_location": 9,
        "path_seen": 5,
        "round_issue": 19,
        "edge_issue": 6,
        "copy_issue": 13,
        "round_chain": 27,
    },
    "capture": {
        "consume_record": 8,
        "planned_row": 7,
        "event_order": 6,
        "snapshot_extent": 6,
        "capture_position": 4,
        "capture_field": 2,
    },
    "tickets": {
        "ticket_step": 30,
        "ticket_count": 12,
        "ticket_fence": 9,
        "ticket_link": 18,
        "lease_guard": 15,
        "page_chain": 16,
        "ticket_span": 16,
    },
    "collectives": {"collective": 7, "flight": 11, "joined": 6},
    "scatter": {
        "scatter_route": 12,
        "scatter_claim": 8,
        "scatter_word": 10,
        "scatter_effect": 12,
    },
    "scheduler": {
        "sched_phase": 44,
        "sched_fence": 2,
        "kv_epoch": 2,
        "kv_refs": 4,
        "kv_pending": 2,
        "sched_commit": 5,
        "kv_commit": 9,
        "kv_visible": 8,
        "kv_consume": 5,
        "kv_origin": 5,
        "kv_completion": 7,
    },
    "inference": {
        "attention_visible": 6,
        "memory_race": 7,
        "quant_bound": 4,
        "quorum": 6,
        "replica_ack": 7,
        "recover_tip": 6,
        "queue_budget": 4,
        "queue_head": 6,
    },
}

# Legacy public command names are not always the library function names.
ALIASES = {
    "physical_slot": "slot",
    "prefix_overlap": "overlap",
    "prefix_conflict": "conflict",
    "same_slot": "page",
    "generation_matches": "generation",
    "copy_matches": "copy",
    "prefix_transition": "transition",
    "write_permitted": "writable",
    "cow_cell": "cow",
    "page_reusable": "reusable",
    "reference_valid": "reference",
    "accepted_edge": "edge",
    "resolution_complete": "resolution",
    "round_action": "round",
    "strictly_newer": "newer",
    "extend_path": "extend",
    "advance_round": "advance",
    "selected_slot": "select",
    "slot_in_draft": "live_slot",
    "commit_copy": "commit",
    "prefix_extent": "extent",
    "prefix_remap_total": "remaps",
    "prefix_hit_total": "hits",
    "prefix_earlier": "earlier",
    "consume_record": "consume",
    "draft_location": "location",
    "prefix_protected": "protect",
    "prefix_mapped": "mapped",
    "prefix_ordered": "ordered",
    "prefix_diagnosis": "diagnosis",
}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _code(source):
    # The current Rattle files use only line comments. Fail visibly on a
    # syntax change instead of counting declarations inside block comments.
    source = re.sub(r"//[^\n]*", "", source)
    _require("/*" not in source, "inventory does not support block comments")
    return source


def _library(source, mutations):
    text = _code(source)
    starts = list(re.finditer(r"(?m)^[ \t]*pub\s+fn\s+(\w+)", text))
    signatures, bodies = {}, {}
    for i, fn in enumerate(starts):
        name = fn[1]
        _require(name not in signatures, f"duplicate function {name}")
        _require(
            text[: fn.start()].rstrip().endswith("#[total]"),
            f"{name}: missing #[total]",
        )
        block = text[
            fn.start() : starts[i + 1].start() if i + 1 < len(starts) else len(text)
        ]
        header, sep, body = block.partition("\n{")
        sig = re.match(r"pub fn \w+\(([^)]*)\)\s*->\s*(u32|u64|bool)\b", header)
        _require(sep and sig, f"{name}: unsupported public declaration")
        goals = re.findall(r"\bensures\s*\{([^{}]*)\}", header)
        _require(
            len(goals) == 1 and re.search(r"\bresult\b", goals[0]),
            f"{name}: missing result ensures",
        )
        params = [p.strip() for p in sig[1].split(",") if p.strip()]
        _require(
            all(re.fullmatch(r"\w+:\s*u(?:32|64)", p) for p in params),
            f"{name}: unsupported parameter",
        )
        signatures[name] = ([p.split(":")[1].strip() for p in params], sig[2])
        bodies[name] = body.partition("\n}")[0].splitlines()
    required = [name for group in GROUPS.values() for name in group]
    _require(len(set(required)) == len(required), "duplicate name in inventory")
    _require(
        set(required) == signatures.keys(),
        f"inventory differs from library: {sorted(set(required) ^ signatures.keys())}",
    )
    seen = set()
    for line in mutations.splitlines():
        if not re.match(r"^\s*reject\s+", line):
            continue
        parts = shlex.split(line, comments=True)
        _require(len(parts) == 4, f"malformed mutation: {line}")
        _, name, old, new = parts
        _require(
            name in bodies and name not in seen,
            f"unknown or duplicate mutation: {name}",
        )
        _require(
            old.strip() != new.strip() and bodies[name].count(old) == 1,
            f"mutation must target one body line: {name}",
        )
        seen.add(name)
    _require(
        seen == signatures.keys(),
        f"missing mutations: {sorted(signatures.keys() - seen)}",
    )
    return signatures


def _driver(source, signatures):
    named, marker, layout = _code(source).partition(
        "let rows: u32 = first.parse().unwrap();"
    )
    _require(marker, "missing composite layout dispatch")
    expected = {
        ALIASES.get(fn, fn): fn
        for group in GROUPS.values()
        for fn, count in group.items()
        if count
    }
    parts = re.split(r'if first\.as_str\(\) == "(\w+)" \{', named)
    found = {}
    for cmd, branch in zip(parts[1::2], parts[2::2], strict=True):
        _require(
            cmd in expected and cmd not in found,
            f"unknown or duplicate driver branch: {cmd}",
        )
        matches = re.findall(
            r'let (\w+) = rowguard::(\w+)\(([^)]*)\);\s*println!\("\{(\w+)\}"\);\s*continue;',
            branch,
        )
        _require(
            len(matches) == 1 and branch.count("rowguard::") == 1,
            f"{cmd}: missing direct driver call or response",
        )
        var, fn, args, output = matches[0]
        _require(
            var == output and fn == expected[cmd],
            f"{cmd}: expected driver mapping to {expected[cmd]}",
        )
        parsed = re.findall(
            r"let (\w+): (u32|u64) = args\.next\(\)\.unwrap\(\)\.parse\(\)\.unwrap\(\);",
            branch,
        )
        actual = [v.strip() for v in args.split(",") if v.strip()]
        _require(
            [v for v, _ in parsed] == actual
            and [t for _, t in parsed] == signatures[fn][0],
            f"{cmd}: driver argument order or width mismatch",
        )
        found[cmd] = fn
    _require(
        found == expected,
        f"missing driver branches: {sorted(expected.keys() - found.keys())}",
    )
    calls = re.findall(r"rowguard::(\w+)\(([^)]*)\)", layout)
    _require(
        calls
        == [
            ("row_one_matches", "rows, active, stride, pitch"),
            ("row_offset", "1, 0, active, stride"),
            ("wide_product", "1, stride"),
            ("packed_gap", "rows, 0, active, stride"),
            ("wide_product", "rows - 1, pitch"),
            ("product_fits", "last, bits"),
        ]
        and 'println!("{agrees} {fits} {last} {start} {gap}");' in layout,
        "incomplete composite layout driver",
    )
    return found


def _layout_checks(compare, views):
    functions = {
        fn.name: fn for fn in ast.parse(compare).body if isinstance(fn, ast.FunctionDef)
    }
    _require(
        {"compare", "compare_models", "main"} <= functions.keys(),
        "missing compare.py entry point",
    )

    def calls(key):
        return {
            ast.unparse(n) for n in ast.walk(functions[key]) if isinstance(n, ast.Call)
        }

    _require(
        "requests.append(((rows, active, stride, pitch, bits), expected))"
        in calls("compare")
        and "compare_batch(binary, label, requests)" in calls("compare"),
        "compare.py missing composite layout requests",
    )
    _require(
        "compare_models(binary)" in calls("main")
        and "_cases()" in calls("main")
        and any(
            call.startswith("compare(binary,") and "case[stage]" in call
            for call in calls("main")
        )
        and {"model", "layout", "-cases.json"}
        <= {
            node.value
            for node in ast.walk(functions["compare_models"])
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        and "compare_batch(binary, label, requests)" in calls("compare_models"),
        "compare.py missing replay corpus",
    )
    cases = json.loads(views)
    rows = [
        item[stage]
        for item in cases
        for stage in ("before", "after")
        if item[stage]["rows"] > 1
    ]
    _require(
        {row["stride"] == row["kernel_stride"] for row in rows} == {False, True}
        and {
            (row["rows"] - 1) * row["kernel_stride"] < 1 << (row["bits"] - 1)
            for row in rows
        }
        == {False, True}
        and any(row["cols"] < row["stride"] < 2**31 for row in rows),
        "missing layout views for agreement, product limits, row offset or packed gap",
    )
    return len(rows)


def _fits(value, kind):
    if kind == "bool":
        return type(value) is bool
    return type(value) is int and 0 <= value < 2 ** int(kind[1:])


def inventory(sources):
    lib, rejects, driver, compare, model, layout, views = (
        sources[name] for name in INPUTS
    )
    signatures = _library(lib, rejects)
    commands = _driver(driver, signatures)
    layouts = _layout_checks(compare, views)
    outcomes = defaultdict(dict)
    for suite, corpus in (("model", model), ("layout", layout)):
        for cmd, args, want in json.loads(corpus):
            _require(cmd in commands, f"unknown control: {cmd}")
            name = commands[cmd]
            _require(
                (suite == "layout") == (name in GROUPS["layout"]),
                f"{cmd}: wrong control suite",
            )
            params, result = signatures[name]
            _require(
                isinstance(args, list)
                and len(args) == len(params)
                and all(_fits(v, t) for v, t in zip(args, params, strict=True))
                and _fits(want, result),
                f"{cmd}: invalid control arity, type or width",
            )
            _require(
                tuple(args) not in outcomes[name], f"{cmd}: duplicate control inputs"
            )
            outcomes[name][tuple(args)] = want
    entries = []
    for group, members in GROUPS.items():
        for fn, minimum in members.items():
            cases = outcomes[fn]
            if minimum:
                _require(
                    len(cases) >= minimum and len(set(cases.values())) >= 2,
                    f"{fn}: expected at least {minimum} fixed controls and two distinct outcomes",
                )
            entries.append(
                dict(
                    group=group,
                    function=fn,
                    command=ALIASES.get(fn, fn) if minimum else None,
                    controls=len(cases),
                    result=signatures[fn][1],
                )
            )
    return dict(
        functions=len(entries),
        direct=len(commands),
        composite=len(entries) - len(commands),
        fixed_controls=sum(len(cases) for cases in outcomes.values()),
        layout_views=layouts,
        groups=dict(Counter(row["group"] for row in entries)),
        entries=entries,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Include individual contract names and driver mappings",
    )
    args = parser.parse_args()
    try:
        result = inventory({name: (ROOT / name).read_text("utf-8") for name in INPUTS})
    except (ValueError, OSError, SyntaxError, KeyError, TypeError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        print(
            f"Static inventory: {result['functions']} total contracts and named mutations, "
            f"{result['direct']} direct commands with {result['fixed_controls']} controls, "
            f"{result['composite']} composite layout functions with {result['layout_views']} fixture views"
        )


if __name__ == "__main__":
    main()
