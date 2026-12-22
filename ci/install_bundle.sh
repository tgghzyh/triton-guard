#!/usr/bin/env bash
# Distributed inside the Linux x86-64 offline kit as install.sh.
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
version=$(<"$root/VERSION")
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(\.dev[0-9]+)?$ ]] || { echo "Invalid kit version" >&2; exit 2; }
prefix=${1:-"$PWD/.triton-guard-$version"}
if [[ $# -gt 1 || -z "$prefix" || -e "$prefix" || -L "$prefix" ]]; then
    echo 'usage: bash install.sh [NEW_VIRTUAL_ENV_DIRECTORY]' >&2
    exit 2
fi
(
    cd "$root"
    sha256sum --check --strict SHA256SUMS
)
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
wheel="$root/triton_guard-$version-py3-none-any.whl"
test -f "$wheel"
python3 -c 'import sys; sys.exit("Python 3.10 or newer is required") if sys.version_info < (3,10) else None'
mkdir -- "$prefix"
prefix=$(cd -- "$prefix" && pwd -P)
python3 -m venv --without-pip "$prefix"
if python3 -m pip help 2>/dev/null | grep -q -- '--python'; then
    python3 -m pip --python "$prefix/bin/python" install --no-index --no-deps "$wheel"
elif "$prefix/bin/python" -c 'import ensurepip' 2>/dev/null; then
    "$prefix/bin/python" -m ensurepip
    "$prefix/bin/python" -m pip install --no-index --no-deps "$wheel"
else
    # Minimal WSL distributions can have venv without pip or ensurepip.
    # Only the checked, dependency-free, pure Python wheel is supported here.
    "$prefix/bin/python" -I - "$wheel" "$version" <<'PY'
import sys
import sysconfig
import zipfile
from pathlib import Path, PurePosixPath

lib = Path(sysconfig.get_path("purelib")).resolve()
lib.relative_to(Path(sys.prefix).resolve())
if sys.prefix == sys.base_prefix:
    raise SystemExit("Expected a private virtual environment")
with zipfile.ZipFile(sys.argv[1]) as archive:
    for name in archive.namelist():
        entry = PurePosixPath(name)
        if (not entry.parts or ".." in entry.parts or
            entry.parts[0] not in {"triton_guard", f"triton_guard-{sys.argv[2]}.dist-info"}):
            raise SystemExit("Unexpected offline wheel layout")
    archive.extractall(lib)
PY
    cat > "$prefix/bin/triton-guard" <<'SH'
#!/bin/sh
exec "$(dirname -- "$0")/python" -I -m triton_guard "$@"
SH
    chmod 700 "$prefix/bin/triton-guard"
fi
tg="$prefix/bin/triton-guard"
test "$("$tg" --version)" = "triton-guard $version"
"$tg" tools install --from-dir "$root"
"$tg" tools doctor
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
"$tg" sample tickets --out "$work/input.jsonl"
"$tg" verify-trace "$work/input.jsonl" --model tickets --json
printf 'Ready. Run %q --help\n' "$tg"
