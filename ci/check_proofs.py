"""Check trusted examples on Linux with AnTT and an optional Rattle driver."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
# A concrete wrong claim for each witness. Keep changes independent so a
# rejection in one project cannot hide an accepted error in another.
CASES = (
    ("prefix-overwrite", "prefix_overwrite", "kv_overlap", "0 < 2", "2 < 2"),
    (
        "page-changed",
        "page_changed",
        "kv_old",
        "Equal (2 * 4 + 0) 8",
        "Equal (2 * 4 + 0) 20",
    ),
    ("lifetime", "stale_write", "state_stale", "1 < 2", "2 < 2"),
    ("rollback", "stale_source", "state_stale", "7 < 8", "8 < 8"),
)


def tool(variable):
    value = os.environ.get(variable)
    if not value:
        raise SystemExit(f"set {variable} to the absolute path of a trusted executable")
    path = Path(value)
    if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
        raise SystemExit(f"expected an absolute executable path for {variable}")
    return path


def guard(*args):
    run = subprocess.run(
        [sys.executable, "-B", "-m", "triton_guard", *args],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        stdout=subprocess.PIPE,
        text=True,
        timeout=180,
    )
    if run.returncode:
        raise RuntimeError(f"{args[0]} exited {run.returncode}\n{run.stdout}")
    return run.stdout


def reject(antt, project, label, original, mutant):
    # Only edit a temporary project generated here from trusted fixtures.
    # Invoking AnTT directly distinguishes a rejected proof from a file
    # mismatch detected by the package before any proof has run.
    source = project / "src/Lib.antt"
    text = source.read_text(encoding="utf-8")
    line = f"pub {label} : {original}\n"
    if text.count(line) != 1:
        raise RuntimeError(f"expected exactly one goal {line.strip()}")
    source.write_text(
        text.replace(line, f"pub {label} : {mutant}\n"), encoding="utf-8", newline="\n"
    )
    run = subprocess.run(
        [antt, "check", "--no-cache", source],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    output = " ".join(run.stdout.split())
    if (
        run.returncode != 1
        or label not in output
        or "the goal does not follow" not in output
    ):
        raise RuntimeError(
            f"expected a failed proof for {label}, got {run.returncode}\n{output}"
        )
    print(f"{project.name} rejected the incorrect {label} goal")


def check(antt, rattle, tmp):
    subprocess.run(
        ["bash", ROOT / "rattle/theory/check.sh", antt], check=True, timeout=300
    )
    layouts = tmp / "layouts"
    guard("certify", "--out", layouts)
    subprocess.run(
        [antt, "check", "--no-cache", layouts / "src"], check=True, timeout=120
    )
    reject(antt, layouts, "v0_expected", "Equal (1 * 128) 128", "Equal (1 * 128) 64")

    for name, kind, label, original, mutant in CASES:
        bundle = tmp / f"{name}-bundle"
        proof = tmp / name
        flags = ["--continuity"] if kind in ("prefix_overwrite", "page_changed") else []
        guard("minimize", f"examples/{name}.jsonl", *flags, "--out", bundle)
        report = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
        if report["reduced"]["kind"] != kind:
            raise RuntimeError(f"{name} did not reproduce {kind}")
        guard("certify", "--bundle", bundle, "--out", proof)
        extra = ["--rattle", rattle, "--require-formal"] if rattle else []
        result = json.loads(
            guard(
                "verify-proof",
                proof,
                "--against",
                f"examples/{name}.jsonl",
                "--antt",
                antt,
                *extra,
                "--json",
            )
        )
        if (
            result["ok"] is not True
            or result["full_check"] is not bool(rattle)
            or result["original"] != "matched"
            or result["antt"] != "passed"
            or result["rattle"] != ("passed" if rattle else "not_run")
        ):
            raise RuntimeError(f"unexpected verification status for {name}: {result}")
        print(f"{name} AnTT proofs passed, Rattle replay {result['rattle']}")
        reject(antt, proof, label, original, mutant)


if __name__ == "__main__":
    antt = tool("ANTT_BIN")
    rattle = tool("RATTLE_BIN") if "RATTLE_BIN" in os.environ else None
    with TemporaryDirectory() as directory:
        check(antt, rattle, Path(directory))
