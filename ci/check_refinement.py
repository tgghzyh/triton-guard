"""Generate and check the executable Python image of the Rattle decision library.

This is deliberately a small, closed subset. The Rattle checker proves totality
and range safety under each requires clause. We lower the same straight-line
arithmetic and control flow to Python integers, preserving explicit casts.
CI compares whole Python ASTs and replays the independent golden vectors.
"""

import argparse
import ast
import json
import re
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "src/triton_guard/_decisions.py"
INVENTORY = runpy.run_path(str(ROOT / "ci/check_contract_inventory.py"))
PREAMBLE = '''"""Integer decision image. Rebuild with python ci/check_refinement.py --write."""

from collections.abc import Callable


def _u32(x: int) -> int:
    return x % 4294967296


def _u64(x: int) -> int:
    return x % 18446744073709551616
'''


def _expr(text, scope, defined):
    # In this subset a cast applies to an identifier or to a parenthesized
    # difference. In particular it never changes the precedence of a product.
    if (
        not re.fullmatch(r"[a-z0-9_ ()+*,/!=<>-]+", text)
        or "**" in text
        or "//" in text
    ):
        raise ValueError(f"unsupported expression {text}")
    text = re.sub(
        r"(\([a-z0-9_]+ - [a-z0-9_]+\)|\b[a-z0-9_]+) as (u32|u64)\b", r"_\2(\1)", text
    )
    text = text.replace("/", "//")
    if text.startswith("!"):
        text = "not " + text[1:]
    if text == "true" or text == "false":
        text = text.title()
    tree = ast.parse(text, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(
            node,
            (
                ast.Expression,
                ast.Name,
                ast.Load,
                ast.Constant,
                ast.Compare,
                ast.Lt,
                ast.Gt,
                ast.LtE,
                ast.GtE,
                ast.Eq,
                ast.NotEq,
                ast.BinOp,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.FloorDiv,
                ast.UnaryOp,
                ast.Not,
                ast.Call,
            ),
        ):
            raise ValueError(f"unsupported arithmetic {text}")
        if isinstance(node, ast.Constant) and type(node.value) not in (bool, int):
            raise ValueError(f"bad constant {text}")
        if isinstance(node, ast.Name) and node.id not in scope | defined:
            raise ValueError(f"unknown variable or forward reference {node.id}")
        if isinstance(node, ast.Compare) and len(node.ops) != 1:
            raise ValueError("chained comparison")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name)
            or node.func.id not in defined
            or node.keywords
        ):
            raise ValueError(f"unsupported call {text}")
        if isinstance(node, ast.UnaryOp) and not isinstance(node.operand, ast.Call):
            raise ValueError(f"ambiguous negation {text}")
    return text


def _body(lines, params, defined):
    scopes = [set(params)]
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("}"):
            if len(scopes) == 1:
                raise ValueError("unmatched closing brace")
            scopes.pop()
            s = s[1:].strip()
            if not s:
                continue
            if not s.startswith("else "):
                raise ValueError("expected else")
        pad = "    " * len(scopes)
        scope = set.union(*scopes)
        branch = re.fullmatch(r"(if|else if) (.+) \{", s)
        let = re.fullmatch(r"let (\w+) = (.+);", s)
        if branch or s == "else {":
            head = "else"
            if branch:
                head = ("if " if branch[1] == "if" else "elif ") + _expr(
                    branch[2], scope, defined
                )
            yield pad + head + ":"
            scopes.append(set())
        elif let:
            if let[1] in scope | defined:
                raise ValueError("shadowing is outside the decision subset")
            yield pad + let[1] + " = " + _expr(let[2], scope, defined)
            scopes[-1].add(let[1])
        else:
            if s.startswith("return ") and s.endswith(";"):
                s = s[7:-1]
            yield pad + "return " + _expr(s, scope, defined)
    if len(scopes) != 1:
        raise ValueError("unclosed branch")


def _guard(header, params):
    clauses = re.findall(r"\brequires\s*\{([^{}]+)\}", header)
    if len(clauses) != len(re.findall(r"\brequires\b", header)) or len(clauses) > 1:
        raise ValueError("unsupported requires clause")
    if not clauses:
        return None
    raw = " ".join(clauses[0].split())
    if not re.fullmatch(r"[a-z0-9_ ()+*<≤≡×⊎]+", raw):
        raise ValueError(f"unsupported domain {raw}")
    expr = (
        raw.replace("≤", "<=").replace("≡", "==").replace("×", "and").replace("⊎", "or")
    )
    tree = ast.parse(expr, mode="eval")

    def validate(node):
        if isinstance(node, ast.BoolOp):
            for sub in node.values:
                validate(sub)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            _expr(ast.unparse(node), set(params), set())
        else:
            raise ValueError(f"unsupported domain {raw}")

    validate(tree.body)
    return expr


def _driver_domains(driver):
    """Accept only parse, preconditions, one call, one response and continue."""
    direct, suffix = INVENTORY["_code"](driver).split(
        "let rows: u32 = first.parse().unwrap();"
    )
    branches = re.split(r'if first\.as_str\(\) == "(\w+)" \{', direct)
    prelude = "#[unconfined] fn main() { let mut args = std::env::args().skip(1); while let Some(first) = args.next() {"
    if " ".join(branches[0].split()) != prelude:
        raise ValueError("unexpected driver prelude")
    # The five-field legacy request is one fixed program with two branches.
    # Freeze its thresholds, fallback values, expressions and response order.
    layout = """let active: u32 = args.next().unwrap().parse().unwrap();
        let stride: u32 = args.next().unwrap().parse().unwrap();
        let pitch: u32 = args.next().unwrap().parse().unwrap();
        let bits: u32 = args.next().unwrap().parse().unwrap();
        assert!(rows > 1);
        assert!(active > 0);
        assert!(active <= stride);
        assert!(pitch > 0);
        assert!(bits == 32 || bits == 64);
        let agrees = rowguard::row_one_matches(rows, active, stride, pitch);
        let start = if stride < 2147483648 {
            rowguard::row_offset(1, 0, active, stride) as u64
        } else {
            rowguard::wide_product(1, stride)
        };
        let gap = if active < stride {
            rowguard::packed_gap(rows, 0, active, stride)
        } else {
            0
        };
        let last = rowguard::wide_product(rows - 1, pitch);
        let fits = rowguard::product_fits(last, bits);
        println!("{agrees} {fits} {last} {start} {gap}");
    } }"""
    if " ".join(suffix.split()) != " ".join(layout.split()):
        raise ValueError("unexpected legacy layout dispatch")
    domains = {}
    for name, branch in zip(branches[1::2], branches[2::2], strict=True):
        match = re.fullmatch(
            r"((?:let \w+: u(?:32|64) = args\.next\(\)\.unwrap\(\)\.parse\(\)\.unwrap\(\); )+)"
            r"((?:assert!\([a-z0-9_ <>=&|]+\); )*)"
            r'let (\w+) = rowguard::(\w+)\([a-z0-9_, ]+\); println!\("\{\3\}"\); continue; \}',
            " ".join(branch.split()),
        )
        if not match:
            raise ValueError(f"{name}: unexpected driver branch")
        variables = re.findall(r"let (\w+):", match[1])
        guards = re.findall(r"assert!\((.*?)\);", match[2])
        domains[match[4]] = variables, guards
    return domains


def _conjuncts(expr):
    if not expr:
        return set()

    def terms(node):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            for part in node.values:
                yield from terms(part)
        elif (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Gt, ast.GtE))
        ):
            op = "<" if isinstance(node.ops[0], ast.Gt) else "<="
            yield f"{ast.unparse(node.comparators[0])} {op} {ast.unparse(node.left)}"
        else:
            yield ast.unparse(node)

    return set(terms(ast.parse(expr, mode="eval").body))


def _check_domain(name, params, guard, variables, conditions):
    if len(set(variables)) != len(params):
        raise ValueError(f"{name}: shadowed driver argument")
    mapping = dict(zip(variables, params, strict=True))
    actual = set()
    for condition in conditions:
        expr = re.sub(r"\b\w+\b", lambda m: mapping.get(m[0], m[0]), condition)
        actual.update(_conjuncts(expr.replace("&&", "and").replace("||", "or")))
    expected = _conjuncts(guard)
    # No u64 expression can hold 2**64. The four u30 bounds entail
    # the mathematical sum bound because 3 * (2**30 - 1)**2 < 2**64.
    if (
        name == "quant_bound"
        and {f"{v} < 1073741824" for v in ("a", "b", "da", "db")} <= actual
    ):
        expected.discard("a * db + b * da + da * db < 18446744073709551616")
    if expected != actual:
        raise ValueError(f"{name}: driver domain differs by {actual ^ expected}")


def render(sources):
    lib = INVENTORY["_code"](sources[INVENTORY["INPUTS"][0]])
    inventory = INVENTORY["inventory"](sources)
    commands = {
        row["command"]: row["function"]
        for row in inventory["entries"]
        if row["command"]
    }
    domains = _driver_domains(sources[INVENTORY["INPUTS"][2]])
    defined = {"_u32", "_u64"}
    lines = [PREAMBLE]
    for match in re.finditer(
        r"^pub fn (\w+)\(([^)]*)\)\s*-> (\w+)(.*?)^\{\n(.*?)^\}", lib, re.S | re.M
    ):
        name, args, result, header, body = match.groups()
        params = [p.split(":")[0].strip() for p in args.split(",") if p.strip()]
        result = "bool" if result == "bool" else "int"
        lines.extend(
            [
                "",
                f"def {name}("
                + ", ".join(p + ": int" for p in params)
                + f") -> {result}:",
            ]
        )
        guard = _guard(header, params)
        if name in domains:
            _check_domain(name, params, guard, *domains[name])
        if guard:
            lines.append("    if not (" + guard + "):")
            lines.append(
                f'        raise ValueError("{name} outside Rattle preconditions")'
            )
        lines.extend(_body(body.splitlines(), params, defined))
        defined.add(name)
        lines.append("")
    if defined - {"_u32", "_u64"} != {row["function"] for row in inventory["entries"]}:
        raise ValueError("missing function in decision image")
    lines.extend(["", "DECISIONS: dict[str, Callable[..., int | bool]] = {"])
    lines.extend(f'    "{cmd}": {fn},' for cmd, fn in sorted(commands.items()))
    lines.append("}")
    signatures = INVENTORY["_library"](
        sources[INVENTORY["INPUTS"][0]], sources[INVENTORY["INPUTS"][1]]
    )
    lines.extend(["", "WIDE_RESULTS = {"])
    lines.extend(
        f'    "{cmd}",'
        for cmd, fn in sorted(commands.items())
        if signatures[fn][1] == "u64"
    )
    lines.extend(["}", "WIDE_ARGS: dict[str,tuple[int,...]] = {"])
    for cmd, fn in sorted(commands.items()):
        wide = tuple(i for i, ty in enumerate(signatures[fn][0]) if ty == "u64")
        if wide:
            lines.append(f'    "{cmd}": {wide},')
    lines.append("}")
    return "\n".join(lines) + "\n"


def check(image, expected):
    if ast.dump(ast.parse(image)) != ast.dump(ast.parse(expected)):
        raise ValueError("Python decisions differ from the Rattle translation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Regenerate before checking"
    )
    args = parser.parse_args()
    sources = {name: (ROOT / name).read_text("utf-8") for name in INVENTORY["INPUTS"]}
    expected = render(sources)
    if args.write:
        TARGET.write_bytes(expected.encode())
    check(TARGET.read_text("utf-8"), expected)
    image = runpy.run_path(str(TARGET))
    decisions = image["DECISIONS"]
    count = 0
    for path in INVENTORY["INPUTS"][4:6]:
        for name, values, answer in json.loads(sources[path]):
            actual = decisions[name](*values)
            if type(actual) is not type(answer) or actual != answer:
                raise ValueError(f"reference disagreement on {name}{values}")
            count += 1
    print(
        f"Decision image matched {len(INVENTORY['inventory'](sources)['entries'])} functions, {len(decisions)} commands and {count} independent answers"
    )


if __name__ == "__main__":
    main()
