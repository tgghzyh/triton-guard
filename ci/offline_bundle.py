"""Create a deterministic offline install kit from already checked release inputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "3.0.0"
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
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        wheel: (args.dist / wheel).read_bytes(),
    }
    manifest = (args.tools / "SHA256SUMS").read_text("utf-8").splitlines()
    for name in (
        "triton-guard-antt-linux-x86_64",
        "triton-guard-replay-linux-x86_64",
        "triton-guard-THIRD-PARTY-NOTICES.txt",
    ):
        files[name] = (args.tools / name).read_bytes()
        if f"{hashlib.sha256(files[name]).hexdigest()}  {name}" not in manifest:
            raise ValueError(f"input digest mismatch for {name}")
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
