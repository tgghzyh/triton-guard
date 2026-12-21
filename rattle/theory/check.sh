#!/usr/bin/env bash
# Run the positive theorems and require a precise rejection for each mutant.
set -euo pipefail
if [[ $# -gt 1 ]]; then
    echo "usage: bash rattle/theory/check.sh [path/to/antt]" >&2
    exit 2
fi
antt=${1:-antt}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
"$antt" check --no-cache "$here/src" 2>&1 | tee "$tmp/positive.log"
count=$(grep -Ec '^(abbrev )?(pub )?[a-zA-Z_][a-zA-Z_0-9]* : ' "$here/src/Lib.antt")
if [[ $count -lt 43 ]] ||
   ! grep -Fq "Lib.antt: $count declaration(s) admitted, 0 rejected, 0 with holes" "$tmp/positive.log"; then
    echo "FAIL: expected a complete, hole-free check of the theory" >&2
    exit 1
fi
cp -R "$here"/{antt-project.json,src} "$tmp/"
reject() {
    local name=$1 status=0 message expected
    cat "$here/src/Lib.antt" - >"$tmp/src/Lib.antt"
    "$antt" check --no-cache "$tmp/src/Lib.antt" >"$tmp/log" 2>&1 || status=$?
    cat "$tmp/log"
    message=$(tr -s '[:space:]' ' ' <"$tmp/log")
    expected="TacticRefused: in \`$name\`: \`omega\`: the goal does not follow"
    if [[ $status != 1 || $message != *"$expected"* ||
          $message != *"Lib.antt: $count declaration(s) admitted, 1 rejected, 0 with holes"* ]]; then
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

# One cancellation consumes a plan even when there was no completion.
reject bad_omit_cancel <<'ANTT'

bad_omit_cancel : (pending done stops plans : ℕ) →
    Equal (pending + done + stops) plans → Equal (pending + done) plans
bad_omit_cancel pending done stops plans ledger = omega
ANTT

# An unmatched issuance cannot authorize a final fence.
reject bad_drain <<'ANTT'

bad_drain : (pending done stops plans : ℕ) →
    Equal (pending + done + stops) plans → done + stops < plans + 1 →
    Equal pending zero
bad_drain pending done stops plans ledger bounded = omega
ANTT

# Omitting the stutter rule would permit an unrelated event to reset a ticket.
reject bad_idle_reset <<'ANTT'

bad_idle_reset : (first next action : ℕ) → 1 < first → Equal action zero →
    Equal first next
bad_idle_reset first next action closed idle = omega
ANTT

# Changing the successful predecessor bound to phase <= 2 admits a second close.
reject bad_second_finish <<'ANTT'

bad_second_finish : (phase action : ℕ) → 1 < phase → phase < 3 →
    1 < action → Equal action zero
bad_second_finish phase action closed weakened finish = omega
ANTT

# Using absolute end as the width overcounts rows with a nonempty prefix.
reject bad_width <<'ANTT'

bad_width : (prior next start finish : ℕ) → start < finish + 1 →
    Equal (next + start) (prior + finish) → Equal next (prior + finish)
bad_width prior next start finish live step = omega
ANTT

# A closed right endpoint can belong to both adjacent slices.
reject bad_slice_endpoint <<'ANTT'

bad_slice_endpoint : (left right x y : ℕ) → left < right + 1 →
    x < left + 1 → right < y + 1 → x < y
bad_slice_endpoint left right x y ordered touching after = omega
ANTT

# If a low word reaches the radix, the high field need not be unique.
reject bad_state_carry <<'ANTT'

bad_state_carry : (left high : ℕ) → left < 4294967297 →
    Equal left (high * 4294967296) → Equal high zero
bad_state_carry left high loose same = omega
ANTT

reject bad_early_retire <<'ANTT'

bad_early_retire : (pending issued done cancelled : ℕ) →
    Equal (pending + done + cancelled) issued → pending < 2 →
    Equal (done + cancelled) issued
bad_early_retire pending issued done cancelled ledger almost = omega
ANTT

reject bad_pinned_reuse <<'ANTT'

bad_pinned_reuse : (prior next pending : ℕ) → 0 < pending →
    Equal next (prior + 1) → Equal next prior
bad_pinned_reuse prior next pending unfinished reuse = omega
ANTT

reject bad_prefix_gap <<'ANTT'

bad_prefix_gap : (prior next width : ℕ) →
    Equal next (prior + width + 1) → Equal next (prior + width)
bad_prefix_gap prior next width missing = omega
ANTT

reject bad_closed_reopen <<'ANTT'

bad_closed_reopen : (first last code : ℕ) → code < 4294967296 →
    first * 4294967296 + 4294967294 < last * 4294967296 + code →
    first < last
bad_closed_reopen first last code loose later = omega
ANTT

reject bad_flight_epoch <<'ANTT'

bad_flight_epoch : (idle next epoch current : ℕ) →
    Equal idle (epoch * 4294967296) →
    Equal next ((current + 1) * 4294967296) →
    Equal next (idle + 4294967296)
bad_flight_epoch idle next epoch current start finish = omega
ANTT
