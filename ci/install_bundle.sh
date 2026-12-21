#!/usr/bin/env bash
# Distributed inside the Linux x86-64 offline kit as install.sh.
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
prefix=${1:-"$PWD/.triton-guard-3"}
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
wheel="$root/triton_guard-3.0.0-py3-none-any.whl"
test -f "$wheel"
python3 -c 'import sys; sys.exit("Python 3.10 or newer is required") if sys.version_info < (3,10) else None'
mkdir -- "$prefix"
prefix=$(cd -- "$prefix" && pwd -P)
if python3 -m pip help 2>/dev/null | grep -q -- '--python'; then
    python3 -m venv --without-pip "$prefix"
    python3 -m pip --python "$prefix/bin/python" install --no-index --no-deps "$wheel"
else
    python3 -m venv "$prefix"
    "$prefix/bin/python" -m pip install --no-index --no-deps "$wheel"
fi
tg="$prefix/bin/triton-guard"
"$tg" tools install --from-dir "$root"
"$tg" tools doctor
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
"$tg" sample tickets --out "$work/input.jsonl"
"$tg" verify-trace "$work/input.jsonl" --model tickets --json
printf 'Ready. Run %q --help\n' "$tg"
