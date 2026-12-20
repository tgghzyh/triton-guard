#!/usr/bin/env bash
# Run the positive theorems and require a precise rejection for each mutant.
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
reject() {
    local name=$1 status=0 message
    cat "$here/src/Lib.antt" - >"$tmp/src/Lib.antt"
    "$antt" check --no-cache "$tmp/src/Lib.antt" >"$tmp/log" 2>&1 || status=$?
    cat "$tmp/log"
    message=$(tr -s '[:space:]' ' ' <"$tmp/log")
    if [[ $status != 1 || $message != *"$name"* ||
          $message != *'the goal does not follow'* ]]; then
        echo "FAIL: expected a rejected proof for $name" >&2
        exit 1
    fi
    echo "Negative check passed for $name"
}

reject bad_row_zero <<'ANTT'

bad_row_zero : (pitch stride : ℕ) →
    Equal (0 * pitch + 0) (0 * stride + 0) → Equal pitch stride
bad_row_zero pitch stride witness = omega
ANTT

reject bad_touching <<'ANTT'

bad_touching : (a b k : ℕ) → a < b → a < k + 1 → a < k
bad_touching a b k live touching = omega
ANTT

reject bad_remap <<'ANTT'

bad_remap : Equal (2 * 4 + 0) (5 * 4 + 0)
bad_remap = omega
ANTT

reject bad_reuse <<'ANTT'

bad_reuse : (producer current : ℕ) → producer < current → Equal producer current
bad_reuse producer current earlier = omega
ANTT

reject bad_endpoint <<'ANTT'

bad_endpoint : Equal (3 * 16 + 15) (4 * 16 + 15)
bad_endpoint = omega
ANTT

reject bad_increment <<'ANTT'

bad_increment : (tag : ℕ) → Equal (tag + 2) (tag + 1)
bad_increment tag = omega
ANTT

reject bad_path <<'ANTT'

bad_path : (child : ℕ) → child < child
bad_path child = omega
ANTT

reject bad_reopen <<'ANTT'

bad_reopen : (first prior next old new : ℕ) → first < prior + 1 →
    prior < next + 1 → Equal old 1 → Equal first next → Equal new 1
bad_reopen first prior next old new chain link frozen same = omega
ANTT

reject bad_epoch <<'ANTT'

bad_epoch : (prior next : ℕ) → prior < next + 1 → prior < next
bad_epoch prior next weak = omega
ANTT

reject bad_parent <<'ANTT'

bad_parent : (parent prior child : ℕ) → prior < child →
    parent < child → Equal parent prior
bad_parent parent prior child increasing earlier = omega
ANTT

reject bad_skip <<'ANTT'

bad_skip : (cursor : ℕ) → Equal (cursor + 2) (cursor + 1)
bad_skip cursor = omega
ANTT
