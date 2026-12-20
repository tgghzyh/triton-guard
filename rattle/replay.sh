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
if [[ $# == 2 ]]; then
    views=("$(realpath -e -- "$2")")
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$pin" || ! -x "$repo/rattle/build/rattle" ]]; then
    echo "expected bootstrapped anthropics/rattle at $pin" >&2
    exit 2
fi
cd "$repo/rattle"
pkg=$(mktemp -d tg_replay_XXXXXXXX)
trap 'rm -rf -- "$pkg"' EXIT
cp -R "$here"/{BUILD.bazel,src,proofs,replay} "$pkg/"
bazel build --define checked=off "//$pkg/replay:replay"
PYTHONPATH="$here/../src" python3 "$here/replay/compare.py" \
    "bazel-bin/$pkg/replay/replay" "${views[@]}"
