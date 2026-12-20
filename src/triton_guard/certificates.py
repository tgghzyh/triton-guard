"""Translate regular layouts and their first witnesses into AnTT obligations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .layout import check_layout

_HEADER = """from Prim.Native.Nat use ℕ, ◌<◌, ◌+◌, ◌*◌

abbrev pub Equal : ℕ → ℕ → Type 0
Equal a b = (i : 𝕀) → ℕ [ i = 0 ↦ a | i = 1 ↦ b ]
"""


def _obligations(prefix: str, view: dict[str, int]) -> tuple[str, dict[str, Any]]:
    report = check_layout(**view)
    rows, cols = view["rows"], view["cols"]
    stride, pitch = view["stride"], view["kernel_stride"]
    first = rows if report.ok else report.row
    limit = 1 << (report.bits - 1)
    storage = report.storage
    lines = [f"-- {prefix}  {rows} rows, {cols} columns, {report.kind}"]

    def goal(name: str, claim: str, binders: str = "") -> None:
        label = f"{prefix}_{name}"
        lines.extend([f"pub {label} : {claim}", f"{label}{binders} = omega", ""])

    # In a failing case the witness always has column 0. For a passing case
    # these quantifiers cover every live column of every row.
    earlier = f"(r c : ℕ) → r < {first} → c < {cols} → "
    whole = f"(r c : ℕ) → r < {rows} → c < {cols} → "
    goal("reference", whole + f"r * {stride} + c < {storage}", " r c hr hc")
    goal(
        "agreement",
        earlier + f"Equal (r * {pitch} + c) (r * {stride} + c)",
        " r c hr hc",
    )
    goal("fits", f"(r : ℕ) → r < {first} → r * {pitch} < {limit}", " r hr")
    safe = report.max_safe_rows
    goal("last_safe", f"{safe - 1} * {pitch} < {limit}")
    goal("first_wide", f"{limit - 1} < {safe} * {pitch}")
    if report.product_fits:
        goal("width", f"(r : ℕ) → r < {rows} → r * {pitch} < {limit}", " r hr")
    else:
        goal("width", f"{safe} < {rows}")
    if report.all_in_bounds:
        goal("storage", whole + f"r * {pitch} + c < {storage}", " r c hr hc")
    else:
        goal("storage", f"{storage - 1} < {rows - 1} * {pitch} + {cols - 1}")
    if not report.ok:
        goal("live", f"{first} < {rows}")
        goal("column", f"0 < {cols}")
        goal("expected", f"Equal ({first} * {stride}) {report.expected}")
        goal("actual", f"Equal ({first} * {pitch}) {report.actual}")
        if report.kind == "overflow":
            goal("overflow", f"{limit - 1} < {first} * {pitch}")
        else:
            goal("representable", f"{first} * {pitch} < {limit}")
            if report.kind == "bounds":
                goal("outside", f"{storage - 1} < {first} * {pitch}")
            else:
                goal("inside", f"{first} * {pitch} < {storage}")
                left, right = sorted((pitch, stride))
                goal("different", f"{first} * {left} < {first} * {right}")
    return "\n".join(lines), report.as_dict()


def export_certificates(records: list[dict[str, Any]], out: Path) -> int:
    """Emit a fresh, self-contained AnTT project. Only numbers enter proofs."""
    if not records:
        raise ValueError("no checks supplied")
    blocks = [_HEADER]
    manifest = []
    for i, record in enumerate(records):
        view = record.copy()
        name = view.pop("name", str(i + 1))
        if not isinstance(name, str):
            raise ValueError("name must be a string")
        prefix = f"v{i}"
        block, report = _obligations(prefix, view)
        blocks.append(block)
        manifest.append(dict(prefix=prefix, name=name, view=view, result=report))
    out.mkdir(parents=True, exist_ok=False)
    (out / "src").mkdir()
    (out / "src/Lib.antt").write_text("\n".join(blocks), encoding="utf-8", newline="\n")
    for file, data in (
        ("antt-project.json", {"name": "rowchecks", "native-extensions": ["nat"]}),
        ("views.json", manifest),
    ):
        (out / file).write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    return len(manifest)
