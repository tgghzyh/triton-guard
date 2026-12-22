"""Prepare pinned Linux executables and third-party notices offline (Python 3.11+)."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triton_guard.tools import _VERSION, _assets, _publish, _stable  # noqa: E402

PIN = "3237c1496bb7566637d2bacf51c67d8c984d4e56"
STD = "d4a2894d7a6b8728c504edbbb3d55e5fa04cb3f2a9984940cf0185d61104166d"
NOTICE = "triton-guard-THIRD-PARTY-NOTICES.txt"
LABEL = re.compile(
    r"(?i)(^|[._-])(unlicen[cs]e|licen[cs]es?|copying|copyright|notices?|authors|patents)([._-]|$)"
)


def checked(path: Path, sha: str) -> bytes:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha:
        raise ValueError(f"Unexpected SHA256 for {path}")
    return content


def upstream(repo: Path) -> dict[str, bytes]:
    """Read exact git blobs, ignoring uncommitted source and working-tree filters."""
    git = ["git", "-C", str(repo)]
    tree = subprocess.check_output([*git, "ls-tree", "-rz", PIN])
    selected = {}
    for line in tree.rstrip(b"\0").split(b"\0"):
        meta, name = line.split(b"\t", 1)
        path = name.decode("utf-8")
        if path == "antt/Cargo.lock" or LABEL.search(Path(path).name):
            selected[path] = meta.split()[-1]
    data = subprocess.check_output(
        [*git, "cat-file", "--batch"],
        input=b"".join(oid + b"\n" for oid in selected.values()),
    )
    stream = io.BytesIO(data)
    sources = {}
    for path, oid in selected.items():
        actual, kind, length = stream.readline().split()
        if (actual, kind) != (oid, b"blob"):
            raise ValueError(f"Missing git blob {path}")
        sources[path] = stream.read(int(length))
        if stream.read(1) != b"\n":
            raise ValueError(f"Truncated git blob {path}")
    required = {
        "LICENSE",
        "NOTICE",
        "antt/LICENSE",
        "antt/NOTICE.md",
        "rattle/LICENSE",
        "rattle/NOTICE",
    }
    if not required.issubset(sources):
        raise ValueError("Missing upstream licensing files")
    return sources


def archive_notices(path: Path, sha: str) -> dict[str, bytes]:
    # Never unpack an archive onto the filesystem.
    files = {}
    with tarfile.open(fileobj=io.BytesIO(checked(path, sha)), mode="r:*") as tar:
        for item in tar:
            if item.isfile() and LABEL.search(Path(item.name).name):
                stream = tar.extractfile(item)
                if stream is None:
                    raise ValueError(f"Unreadable notice {item.name}")
                files[item.name] = stream.read()
    if not files:
        raise ValueError(f"No license files in {path}")
    return files


def notices(repo: Path, crates: Path, rust_std: Path) -> bytes:
    src = upstream(repo)
    lock = tomllib.loads(src.pop("antt/Cargo.lock").decode())
    sections = {"triton-guard/LICENSE": (ROOT / "LICENSE").read_bytes()}
    sections.update({f"anthropics/rattle/{n}": text for n, text in src.items()})
    sections.update(archive_notices(rust_std, STD))
    for package in lock["package"]:
        if "source" not in package:
            continue
        archive = crates / f"{package['name']}-{package['version']}.crate"
        sections.update(archive_notices(archive, package["checksum"]))
    source = f"tree/v{_VERSION}" if _stable() else ""
    header = (
        f"Triton Guard v{_VERSION} Linux x86_64 verification tools\n"
        f"https://github.com/tgghzyh/triton-guard/{source}\n"
        f"https://github.com/anthropics/rattle/tree/{PIN}\n"
        "AnTT and the Rattle standard library come from this upstream revision.\n"
        "The replay executable also contains Triton Guard's contracts and driver.\n"
        "The inventory includes the full upstream tree, locked Cargo dependencies\n"
        "and Rust nightly 2026-08-15 x86_64-unknown-linux-gnu standard library.\n"
        "Some listed components are used only during builds or tests.\n"
        "System glibc and libgcc_s are supplied by the host.\n"
    ).encode()
    return header + b"".join(
        f"\n===== {name} =====\n".encode() + text + b"\n"
        for name, text in sorted(sections.items())
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "crates", "rust-std", "antt", "replay", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if os.path.lexists(args.out):
        raise ValueError("Use a new release directory")
    with TemporaryDirectory(dir=args.out.parent) as folder:
        stage = Path(folder) / "release"
        stage.mkdir(mode=0o700)
        for name, (asset, sha) in _assets().items():
            data = checked(getattr(args, name), sha)
            if data[:6] != b"\x7fELF\x02\x01" or data[18:20] != b"\x3e\x00":
                raise ValueError(f"{name} must be a little-endian x86_64 ELF")
            (stage / asset).write_bytes(data)
            (stage / asset).chmod(0o755)
        (stage / NOTICE).write_bytes(notices(args.upstream, args.crates, args.rust_std))
        sums = "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
            for p in sorted(stage.iterdir())
        )
        (stage / "SHA256SUMS").write_bytes(sums.encode())
        if sys.platform == "linux":
            _publish(stage, args.out)
        else:
            stage.rename(args.out)
        print(sums, end="")


if __name__ == "__main__":
    main()
