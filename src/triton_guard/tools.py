"""Install and check the two release-pinned Linux verifier executables."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import http.client
import json
import os
import platform
import re
import stat
import sys
import urllib.request
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

from . import __version__
from .proof import _check_antt, _invoke
from .proof_suite import _CONTROLS, _NUMERIC, _batches, _decision, _source

_VERSION = __version__
_TARGET = "linux-x86_64"
_ANTT_SHA256 = "e744ef00f5e4636d4618052cde94434d1ac89df1df5c78fa754c0e29a6ef7176"
_REPLAY_SHA256 = "b08501707bf4de97b69987c7507f1d127c91b2e30e1b6006c1dd905e2ecf7575"
_BASE = "https://github.com/tgghzyh/triton-guard/releases/download"
_MAX_BYTES = 128 * 1024 * 1024


def _stable() -> bool:
    return re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", _VERSION) is not None


def _install_command() -> str:
    return "triton-guard tools install" + ("" if _stable() else " --from-dir DIR")


def _missing() -> str:
    return f"Run '{_install_command()}' first."


@dataclass(frozen=True)
class Toolchain:
    """Absolute paths to the AnTT checker and the Rattle replay driver."""

    antt: Path
    rattle: Path


def _assets() -> dict[str, tuple[str, str]]:
    result = {
        "antt": (f"triton-guard-antt-{_TARGET}", _ANTT_SHA256),
        "replay": (f"triton-guard-replay-{_TARGET}", _REPLAY_SHA256),
    }
    if not all(re.fullmatch("[0-9a-f]{64}", sha) for _, sha in result.values()):
        raise ValueError(
            f"Verifier hashes for v{_VERSION} are not available in this build"
        )
    return result


def _platform() -> None:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise ValueError(
            "Prebuilt tools require Linux x86_64 with AVX2. Use a Linux host or WSL2."
        )
    try:
        flags = [
            line.partition(":")[2].split()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.partition(":")[0].strip() == "flags"
        ]
    except OSError as error:
        raise ValueError(
            "Cannot check AVX2 support. Linux procfs must be available."
        ) from error
    if not flags or not all("avx2" in cpu for cpu in flags):
        raise ValueError("The prebuilt tools need AVX2 on every CPU")
    libc, version = platform.libc_ver()
    if libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 34):
        raise ValueError(
            "The AnTT executable requires glibc 2.34 or newer and libgcc_s.so.1"
        )


def _private(info: os.stat_result) -> None:
    if (
        sys.platform != "linux"
        or not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
    ):
        raise ValueError(
            "Verifier cache must be a private directory owned by the current user"
        )


@contextmanager
def _cache(create: bool) -> Iterator[Path]:
    if sys.platform != "linux":
        raise ValueError(
            "Prebuilt checkers require Linux x86_64 with AVX2. Try a Linux host or WSL2."
        )
    _platform()
    import fcntl

    root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "triton-guard"
    try:
        canonical = root.resolve()
    except RuntimeError as error:
        raise ValueError("Invalid link in the verifier cache path") from error
    if not root.is_absolute() or canonical != root:
        raise ValueError(
            "Set XDG_CACHE_HOME to an absolute directory without symbolic links"
        )
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        lock = os.open(root, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    except FileNotFoundError as error:
        raise ValueError(_missing()) from error
    try:
        _private(os.fstat(lock))
        try:
            mode = fcntl.LOCK_EX if create else fcntl.LOCK_SH
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(
                "Another verifier check or installation is running. Retry shortly."
            ) from error
        # Keep independently pinned builds apart even when testing two
        # release candidates under the same package version.
        pair = hashlib.sha256((_ANTT_SHA256 + _REPLAY_SHA256).encode()).hexdigest()
        yield root / f"tools-v{_VERSION}-{_TARGET}-{pair[:16]}"
        if not os.path.samestat(os.fstat(lock), root.lstat()):
            raise ValueError("Verifier cache changed during validation")
    finally:
        os.close(lock)


@contextmanager
def _local(path: Path, *, installed: bool) -> Iterator[BinaryIO]:
    # Reject links and do not wait on a named pipe masquerading as an asset.
    if sys.platform != "linux":
        raise ValueError("Linux verifier files required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES:
            raise ValueError(f"Expected a regular verifier file at {path}")
        if installed and (
            info.st_uid != os.geteuid()
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o500
        ):
            raise ValueError(
                f"Unexpected ownership, link count or permissions for {path}"
            )
        yield source


@contextmanager
def _source_file(asset: str, from_dir: str | Path | None) -> Iterator[BinaryIO]:
    if from_dir is not None:
        path = Path(from_dir) / asset
        try:
            with _local(path, installed=False) as source:
                yield source
        except FileNotFoundError as error:
            raise ValueError(f"Missing offline asset {path}") from error
        return
    if not _stable():
        raise ValueError(
            f"Downloads are disabled for development build {_VERSION}. "
            f"Use '{_install_command()}' with the matching offline tools."
        )
    url = f"{_BASE}/v{_VERSION}/{asset}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            if not response.geturl().startswith("https://") or response.status != 200:
                raise ValueError(f"Unexpected download response for {asset}")
            yield response
    except (OSError, http.client.HTTPException) as error:
        raise ValueError(
            f"Cannot fetch {asset} for v{_VERSION}. Try 'tools install --from-dir DIR'."
        ) from error


def _copy(source: BinaryIO, out: BinaryIO, sha: str, label: str) -> None:
    digest = hashlib.sha256()
    total = 0
    while block := source.read(1024 * 1024):
        total += len(block)
        if total > _MAX_BYTES:
            raise ValueError(f"Verifier too large: {label}")
        digest.update(block)
        out.write(block)
    if digest.hexdigest() != sha:
        raise ValueError(
            f"SHA256 mismatch for {label}. Check the v{_VERSION} tool files."
        )
    out.flush()
    if sys.platform == "linux":
        os.fchmod(out.fileno(), 0o500)


@contextmanager
def _snapshot(directory: Path) -> Iterator[Toolchain]:
    """Only execute sealed copies of the exact bytes we verified."""
    if sys.platform != "linux":
        raise ValueError("Cannot create sealed Linux snapshots")
    import fcntl

    try:
        info = directory.lstat()
    except FileNotFoundError as error:
        raise ValueError(_missing()) from error
    _private(info)
    assets = _assets()
    if {p.name for p in directory.iterdir()} != set(assets):
        raise ValueError(f"Incomplete or unexpected verifier cache at {directory}")
    paths = []
    with ExitStack() as stack:
        for name, (_, sha) in assets.items():
            try:
                fd = os.memfd_create(name, os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
            except (AttributeError, OSError) as error:
                raise ValueError(
                    "Linux memfd support is required for verified execution"
                ) from error
            out = stack.enter_context(os.fdopen(fd, "w+b"))
            with _local(directory / name, installed=True) as source:
                _copy(source, out, sha, name)
            fcntl.fcntl(
                fd,
                fcntl.F_ADD_SEALS,
                fcntl.F_SEAL_WRITE
                | fcntl.F_SEAL_GROW
                | fcntl.F_SEAL_SHRINK
                | fcntl.F_SEAL_SEAL,
            )
            # Re-read only after sealing. A change during the copy must
            # never be observed as executable bytes by a verifier child.
            out.seek(0)
            snapshot = hashlib.sha256()
            while block := out.read(1024 * 1024):
                snapshot.update(block)
            if snapshot.hexdigest() != sha:
                raise ValueError(f"Sealed verifier SHA256 mismatch for {name}")
            paths.append(Path(f"/proc/{os.getpid()}/fd/{fd}"))
        yield Toolchain(*paths)


@contextmanager
def verified_tools() -> Iterator[Toolchain]:
    """Yield checked, replacement-resistant executables while the context is open."""
    with ExitStack() as stack:
        with _cache(False) as target:
            tools = stack.enter_context(_snapshot(target))
        yield tools


def _probe(tools: Toolchain) -> None:
    with TemporaryDirectory() as folder:
        work = Path(folder)
        (work / "src").mkdir()
        (work / "antt-project.json").write_text(
            '{"name":"doctor","native-extensions":["nat"]}', encoding="utf-8"
        )
        source = work / "src/Lib.antt"
        source.write_bytes(_source(["Equal (2 + 2) 4"]))
        if not _check_antt(tools.antt, work)[0]:
            raise ValueError(
                "AnTT failed the positive proof. Check glibc 2.34+ and libgcc_s.so.1."
            )
        source.write_bytes(_source(["Equal (2 + 2) 5"]))
        code, output = _invoke(
            tools.antt, ["check", "--no-cache", "src/Lib.antt"], work
        )
        if (
            code != 1
            or "src/Lib.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes"
            not in output
        ):
            raise ValueError("AnTT failed the rejection control")
        # Exercise every command used by this package. The shared protocol
        # prepends two distinct controls for each operation, then repeats
        # one observation to check that the driver consumes every argument.
        calls = [
            _decision(name, list(positive), True)
            for name, (positive, _) in _CONTROLS.items()
        ]
        calls.extend(
            _decision(name, list(values), answer)
            for name, ((values, answer), _) in _NUMERIC.items()
        )
        for index, (args, answers) in enumerate(_batches(calls)):
            if _invoke(tools.rattle, args, work) != (0, "\n".join(answers)):
                raise ValueError(f"Rattle failed replay control batch {index}")


def _identity(target: Path) -> list[tuple[int, int, int]]:
    return [
        (s.st_dev, s.st_ino, s.st_ctime_ns)
        for s in [target.lstat(), *(p.lstat() for p in sorted(target.iterdir()))]
    ]


def _check(target: Path) -> Toolchain:
    if not os.path.lexists(target):
        raise ValueError(_missing())
    _private(target.lstat())
    before = _identity(target)
    with _snapshot(target) as tools:
        _probe(tools)
    if before != _identity(target):
        raise ValueError("Verifier cache changed during the self-test")
    return Toolchain(target / "antt", target / "replay")


def doctor_tools() -> Toolchain:
    """Verify the cached release and run both checkers, without network access."""
    with _cache(False) as target:
        return _check(target)


def _publish(stage: Path, target: Path) -> None:
    # Linux renameat2 refuses even an empty directory created by a concurrent writer.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    at_fdcwd, no_replace = -100, 1
    if rename(at_fdcwd, os.fsencode(stage), at_fdcwd, os.fsencode(target), no_replace):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), target)


def install_tools(*, from_dir: str | Path | None = None) -> Toolchain:
    """Install both pinned tools together, leaving existing installations intact."""
    with _cache(True) as target:
        if os.path.lexists(target):
            return _check(target)
        with TemporaryDirectory(dir=target.parent) as folder:
            stage = Path(folder) / "tools"
            stage.mkdir(mode=0o700)
            for name, (asset, sha) in _assets().items():
                with (
                    _source_file(asset, from_dir) as source,
                    (stage / name).open("xb") as out,
                ):
                    _copy(source, out, sha, asset)
                    os.fsync(out.fileno())
            _check(stage)
            _publish(stage, target)
        return Toolchain(target / "antt", target / "replay")


def register_tools(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    tools = commands.add_parser(
        "tools", help="Install or test the pinned Linux verification tools"
    )
    actions = tools.add_subparsers(dest="tool_action", required=True)
    install = actions.add_parser(
        "install", help="Install and self-test both release executables"
    )
    install.add_argument(
        "--from-dir",
        type=Path,
        help="Read both pinned tools from DIR offline (required for new development installs)",
        metavar="DIR",
    )
    doctor = actions.add_parser(
        "doctor", help="Recheck hashes and run offline proof controls"
    )
    for action in (install, doctor):
        action.add_argument("--json", action="store_true")


def run_tools(args: argparse.Namespace) -> int:
    action = args.tool_action
    try:
        tools = (
            install_tools(from_dir=args.from_dir)
            if action == "install"
            else doctor_tools()
        )
    except (OSError, ValueError) as error:
        if args.json:
            print(json.dumps({"ok": False, "version": _VERSION, "error": str(error)}))
        else:
            print(f"Verifier check failed. {error}", file=sys.stderr)
        return 2
    data = {
        "ok": True,
        "version": _VERSION,
        "platform": _TARGET,
        "antt": str(tools.antt),
        "rattle": str(tools.rattle),
    }
    if args.json:
        print(json.dumps(data))
    else:
        print(f"Verified v{_VERSION}  AnTT and Rattle self-tests passed")
        print(f"AnTT    {tools.antt}\nRattle  {tools.rattle}")
    return 0
