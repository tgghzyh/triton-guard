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

reject bad_scatter_bound <<'ANTT'

bad_scatter_bound : (slot : ℕ) → slot < 5 → slot * 8 + 7 < 4 * 8
bad_scatter_bound slot inclusive = omega
ANTT

reject bad_scatter_overlap <<'ANTT'

bad_scatter_overlap : (first second word : ℕ) →
    Equal first word → Equal second word → Equal first second → 0 < 0
bad_scatter_overlap first second word prior next same = omega
ANTT

reject bad_scatter_store <<'ANTT'

bad_scatter_store : (source previous observed : ℕ) →
    Equal previous observed → Equal source observed
bad_scatter_store source previous observed skipped = omega
ANTT

reject bad_scatter_frame <<'ANTT'

bad_scatter_frame : (address target before after : ℕ) →
    address < target → Equal before after
bad_scatter_frame address target before after earlier = omega
ANTT

reject bad_sealed_length <<'ANTT'

bad_sealed_length : (n seal : ℕ) → n < seal → Equal n seal
bad_sealed_length n seal short = omega
ANTT

reject bad_projection_refinement <<'ANTT'

bad_projection_refinement : (a b c : ℕ) → Equal a b → Equal b c
bad_projection_refinement a b c prior = omega
ANTT

reject bad_paused_lease <<'ANTT'

bad_paused_lease : (present next : ℕ) → Equal present 1 → Equal next 1
bad_paused_lease present next held = omega
ANTT

reject bad_pending_no_recycle <<'ANTT'

bad_pending_no_recycle : (pending current next : ℕ) → Equal pending 1 → Equal current next
bad_pending_no_recycle pending current next live = omega
ANTT

reject bad_epoch_aba <<'ANTT'

bad_epoch_aba : (start finish : ℕ) → Equal finish (start + 1) → Equal start finish
bad_epoch_aba start finish step = omega
ANTT

reject bad_interval_drop <<'ANTT'

bad_interval_drop : (before after gain drop : ℕ) →
    Equal (before + gain) (after + drop) → after < 2 → Equal before 1 → Equal after 1
bad_interval_drop before after gain drop balance bit live = omega
ANTT

reject bad_distinct_alias <<'ANTT'

bad_distinct_alias : (pin refs : ℕ) → Equal pin 1 →
    pin < refs + 1 → Equal refs 1 → 0 < 0
bad_distinct_alias pin refs live member exclusive = omega
ANTT

reject bad_first_publication_zero <<'ANTT'

bad_first_publication_zero : Equal (publication_step 1 0 0) zero
unfolding publication_step
bad_first_publication_zero = omega
ANTT

reject bad_neutral_invents_visibility <<'ANTT'

bad_neutral_invents_visibility : (seq : ℕ) → 0 < publication_step 0 0 seq
unfolding publication_step
bad_neutral_invents_visibility seq = omega
ANTT

reject bad_clear_retains_publication <<'ANTT'

bad_clear_retains_publication : (old seq : ℕ) → old < seq →
    Equal (publication_step 2 (suc old) seq) (suc old)
unfolding publication_step
bad_clear_retains_publication old seq earlier = omega
ANTT

reject bad_clear_blocks_republish <<'ANTT'

bad_clear_blocks_republish : (prior seq : ℕ) →
    Equal (publication_step 1 (publication_step 2 prior seq) (suc seq)) zero
unfolding publication_step
bad_clear_blocks_republish prior seq = omega
ANTT

reject bad_older_publication_wins <<'ANTT'

bad_older_publication_wins : (old seq : ℕ) → old < seq →
    Equal (publication_step 1 (suc old) seq) (suc old)
unfolding publication_step
bad_older_publication_wins old seq earlier = omega
ANTT

reject bad_epoch_stability_omitted <<'ANTT'

bad_epoch_stability_omitted : (old current stamp seq : ℕ) →
    0 < stamp → Equal (publication_step 0 stamp seq) stamp → Equal old current
unfolding publication_step
bad_epoch_stability_omitted old current stamp seq live unchanged = omega
ANTT

reject bad_new_write_retags_old_epoch <<'ANTT'

bad_new_write_retags_old_epoch : (old current : ℕ) → old < current →
    Equal (publication_tag 1 old current) old
unfolding publication_tag
bad_new_write_retags_old_epoch old current stale = omega
ANTT

reject bad_unlinked_publication <<'ANTT'

bad_unlinked_publication : (current published stamp : ℕ) →
    0 < current → Equal published current → 0 < stamp
bad_unlinked_publication current published stamp live matched = omega
ANTT


reject bad_quant_cross_term <<'ANTT'

bad_quant_cross_term : (2 + 1) * (3 + 1) < 2 * 3 + (2 * 1 + 3 * 1) + 1
bad_quant_cross_term = omega
ANTT

reject bad_quant_lower_omits_second_error <<'ANTT'

bad_quant_lower_omits_second_error : 5 * 7 < 5 * 6 + 7 * 0 + 1
bad_quant_lower_omits_second_error = omega
ANTT

reject bad_quant_zero_initial_error <<'ANTT'

bad_quant_zero_initial_error : (l r : ℕ) → l < r + 1
bad_quant_zero_initial_error l r = omega
ANTT

reject bad_quant_unsigned_orientation <<'ANTT'

bad_quant_unsigned_orientation : Equal (q_choose 1 (2 * 4) (3 * 4)) (2 * 4)
unfolding q_choose
bad_quant_unsigned_orientation = omega
ANTT

reject bad_quant_missing_accumulation <<'ANTT'

bad_quant_missing_accumulation : (l r prior delta : ℕ) →
    l < r + prior + 1 → l + delta < r + prior + 1
bad_quant_missing_accumulation l r prior delta before = omega
ANTT

reject bad_quant_upper_strict <<'ANTT'

bad_quant_upper_strict : (2 + 1) * (3 + 1) < 2 * 3 + (2 * 1 + 3 * 1 + 1 * 1)
bad_quant_upper_strict = omega
ANTT


reject bad_attention_padding <<'ANTT'

bad_attention_padding : (q k : ℕ) → k < q + 1 → Equal 0 1
bad_attention_padding q k causal = omega
ANTT

reject bad_attention_window_endpoint <<'ANTT'

bad_attention_window_endpoint : (q k w : ℕ) → 0 < w → Equal q (k + w) → q < k + w
bad_attention_window_endpoint q k w positive endpoint = omega
ANTT

reject bad_attention_single_offset <<'ANTT'

bad_attention_single_offset : (q k d : ℕ) → k < q + d + 1 → k < q + 1
bad_attention_single_offset q k d shifted_query = omega
ANTT

reject bad_rope_odd_lane <<'ANTT'

bad_rope_odd_lane : (h i : ℕ) → i < h → Equal (i + i + 1) (h + i)
bad_rope_odd_lane h i inside = omega
ANTT

reject bad_rope_relative_sign <<'ANTT'

bad_rope_relative_sign : rope_eq
    (rope_dot (rope_cross (1, 0) (0, 0) (1, 0) (0, 0))
              (rope_dot (1, 0) (0, 0) (1, 0) (0, 0)) (0, 0) (1, 0))
    (0, 1)
bad_rope_relative_sign = omega
ANTT

reject bad_rope_unit_radius <<'ANTT'

bad_rope_unit_radius : rope_eq
    (rope_mul (rope_dot (2, 0) (0, 0) (2, 0) (0, 0)) (1, 0)) (1, 0)
bad_rope_unit_radius = omega
ANTT

reject bad_softmax_empty_normalization <<'ANTT'

bad_softmax_empty_normalization : (p d : ℕ) →
    0 < d → Equal (p * 0) (0 * d) → Equal p d
bad_softmax_empty_normalization p d positive cross = omega
ANTT

reject bad_softmax_unequal_shift <<'ANTT'

bad_softmax_unequal_shift : Equal (2 * (1 + 2)) (2 * (2 + 2))
bad_softmax_unequal_shift = omega
ANTT

reject bad_softmax_raw_moment <<'ANTT'

bad_softmax_raw_moment : Equal (1 * 1 + 2 * 3) (2 * 1 + 4 * 3)
bad_softmax_raw_moment = omega
ANTT

reject bad_softmax_includes_padding <<'ANTT'

bad_softmax_includes_padding : Equal (1 * 4 + 0 * 9) (1 * 4 + 1 * 9)
bad_softmax_includes_padding = omega
ANTT


reject bad_memory_missing_wait <<'ANTT'

bad_memory_missing_wait : (tick left right : ℕ) → tick < left → tick < right
bad_memory_missing_wait tick left right seen = omega
ANTT

reject bad_memory_inclusive_end <<'ANTT'

bad_memory_inclusive_end : (x : ℕ) → x < x + 1 → x < x
bad_memory_inclusive_end x edge = omega
ANTT

reject bad_memory_older_tag <<'ANTT'

bad_memory_older_tag : (old latest : ℕ) → old < latest → Equal old latest
bad_memory_older_tag old latest earlier = omega
ANTT

reject bad_half_voters <<'ANTT'

bad_half_voters : (n l r common : ℕ) → n < l + l + 1 → n < r + r + 1 → l + r < n + common + 1 → 0 < common
bad_half_voters n l r common left right subset = omega
ANTT

reject bad_refence <<'ANTT'

bad_refence : (t u : ℕ) → t < u + 1 → t < u
bad_refence t u weak = omega
ANTT

reject bad_tail_equal <<'ANTT'

bad_tail_equal : (a b tip size : ℕ) → Equal tip size → Equal a b
bad_tail_equal a b tip size length = omega
ANTT

reject bad_wait_reset <<'ANTT'

bad_wait_reset : (age limit x y : ℕ) → Equal (x + age) limit → Equal y limit → y < x
bad_wait_reset age limit x y old reset = omega
ANTT

reject bad_wait_stall <<'ANTT'

bad_wait_stall : (n x y : ℕ) → y < x + 1 → 0 < y → n < x
bad_wait_stall n x y weak live = omega
ANTT

reject bad_wait_strict <<'ANTT'

bad_wait_strict : (n x : ℕ) → n < x + 1 → n < x
bad_wait_strict n x done = omega
ANTT
