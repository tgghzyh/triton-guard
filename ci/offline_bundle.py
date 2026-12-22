"""Create a deterministic offline install kit from already checked release inputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triton_guard.tools import _VERSION as VERSION  # noqa: E402
from triton_guard.tools import _assets  # noqa: E402

DIRECTORY = f"triton-guard-{VERSION}-linux-x86_64"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    wheel = f"triton_guard-{VERSION}-py3-none-any.whl"
    files = {
        "install.sh": (ROOT / "ci/install_bundle.sh").read_bytes(),
        "wsl.sh": (ROOT / "ci/wsl.sh").read_bytes(),
        "triton-guard.ps1": (ROOT / "ci/triton-guard.ps1").read_bytes(),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "VERSION": f"{VERSION}\n".encode("ascii"),
        wheel: (args.dist / wheel).read_bytes(),
    }
    # A stale wheel or tool set can have a valid checksum manifest of its own.
    with zipfile.ZipFile(io.BytesIO(files[wheel])) as archive:
        for module in ("triton_guard/__init__.py", "triton_guard/tools.py"):
            if archive.read(module) != (ROOT / "src" / module).read_bytes():
                raise ValueError(f"wheel does not match this checkout: {module}")
    manifest = (args.tools / "SHA256SUMS").read_text("utf-8").splitlines()
    pins = dict(_assets().values())
    notice = "triton-guard-THIRD-PARTY-NOTICES.txt"
    for name in (*pins, notice):
        files[name] = (args.tools / name).read_bytes()
        digest = hashlib.sha256(files[name]).hexdigest()
        if name in pins and digest != pins[name]:
            raise ValueError(f"wrong tool for {VERSION}: {name}")
        if f"{digest}  {name}" not in manifest:
            raise ValueError(f"input digest mismatch for {name}")
    header = f"Triton Guard v{VERSION} Linux x86_64 verification tools\n"
    if not files[notice].startswith(header.encode()):
        raise ValueError(f"wrong third-party notices for {VERSION}")
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())
    ).encode()
    with (
        args.out.open("xb") as target,
        gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as stream,
        tarfile.open(fileobj=stream, mode="w|") as archive,
    ):
        for name, data in sorted(files.items()):
            entry = tarfile.TarInfo(f"{DIRECTORY}/{name}")
            entry.size = len(data)
            entry.mode = 0o644
            archive.addfile(entry, io.BytesIO(data))
    print(hashlib.sha256(args.out.read_bytes()).hexdigest(), args.out.name)


if __name__ == "__main__":
    main()
