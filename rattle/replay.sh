#!/usr/bin/env bash
# Build the optional fixture driver independently of the proof controls.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: bash rattle/replay.sh /path/to/anthropics-rattle [views.jsonl]" >&2
    exit 2
fi
pin=3237c1496bb7566637d2bacf51c67d8c984d4e56
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$1" && pwd -P)
views=()
out=${TRITON_GUARD_REPLAY_OUT:-}
if [[ -n $out && ( $out != /* || -e $out || -L $out || ! -d $(dirname -- "$out") ) ]]; then
    echo "TRITON_GUARD_REPLAY_OUT must be a new absolute file path" >&2
    exit 2
fi
if [[ $# == 2 ]]; then
    views=("$(realpath -e -- "$2")")
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$pin" || ! -x "$repo/rattle/build/rattle" ]]; then
    echo "expected bootstrapped anthropics/rattle at $pin" >&2
    exit 2
fi
cd "$repo/rattle"
pkg=$(mktemp -d tg_replay_XXXXXXXX)
tmp=
cleanup() {
    rm -rf -- "$pkg"
    if [[ -n $tmp ]]; then rm -f -- "$tmp"; fi
}
trap cleanup EXIT
cp -R "$here"/{BUILD.bazel,src,proofs,replay} "$pkg/"
bazel build --jobs="${RATTLE_JOBS:-2}" --define checked=off "//$pkg/replay:replay"
binary="bazel-bin/$pkg/replay/replay"
PYTHONPATH="$here/../src" python3 "$here/replay/compare.py" \
    "$binary" "${views[@]}"
if [[ -n $out ]]; then
    # Publish a complete executable without replacing a concurrent export.
    tmp=$(mktemp -- "$out.XXXXXXXX")
    cat -- "$binary" >"$tmp"
    chmod 700 "$tmp"
    ln -T -- "$tmp" "$out"
    printf 'Saved Rattle driver at %s\n' "$out"
fi
