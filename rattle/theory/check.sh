#!/usr/bin/env bash
# The first row alone cannot distinguish two pitches.
set -euo pipefail
if [[ $# -gt 1 ]]; then
    echo "usage: bash rattle/theory/check.sh [path/to/antt]" >&2
    exit 2
fi
antt=${1:-antt}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
"$antt" check --no-cache "$here/src"

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -R "$here"/{antt-project.json,src} "$tmp/"
cat >>"$tmp/src/Lib.antt" <<'ANTT'

bad_row_zero : (pitch stride : ℕ) →
    Equal (0 * pitch + 0) (0 * stride + 0) → Equal pitch stride
bad_row_zero pitch stride witness = omega
ANTT

status=0
"$antt" check --no-cache "$tmp/src/Lib.antt" >"$tmp/log" 2>&1 || status=$?
cat "$tmp/log"
message=$(tr -s '[:space:]' ' ' <"$tmp/log")
if [[ $status != 1 || $message != *'bad_row_zero'* ||
      $message != *'the goal does not follow'* ]]; then
    echo "FAIL: expected a rejected proof for the row-zero claim" >&2
    exit 1
fi
echo "Negative check passed: matching row 0 alone cannot establish stride equality"
