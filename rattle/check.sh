#!/usr/bin/env bash
# Run against a writable, bootstrapped checkout of anthropics/rattle.
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "usage: bash rattle/check.sh /path/to/anthropics-rattle" >&2
    exit 2
fi
pin=3237c1496bb7566637d2bacf51c67d8c984d4e56
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$1" && pwd -P)
if [[ $(git -C "$repo" rev-parse HEAD) != "$pin" ]]; then
    echo "expected anthropics/rattle at $pin" >&2
    exit 2
fi
cd "$repo/rattle"
if [[ ! -x build/rattle ]]; then
    echo "bootstrap the compiler in $PWD first" >&2
    exit 2
fi

# Reuse the upstream workspace and its Bazel toolchains. Mutate only a copy.
pkg=$(mktemp -d tg_rowguard_XXXXXXXX)
trap 'rm -rf -- "$pkg"' EXIT
cp -R "$here"/{BUILD.bazel,src,proofs} "$pkg/"
target="//$pkg:rowguard"
build=(bazel build --jobs="${RATTLE_JOBS:-2}" --define checked=off --color=no --curses=no "$target")

echo "Checking rowguard with Rattle $pin"
"${build[@]}"
echo "Positive check passed"

reject() {
    local function_name=$1 original=$2 mutant=$3
    # Match a literal line inside just one function. Multiple functions
    # can share a guard, and multiplication is not a regex wildcard.
    awk -v name="$function_name" -v old="$original" -v replacement="$mutant" '
        /^pub fn / { active = index($0, "pub fn " name "(") == 1 }
        active && $0 == old { $0 = replacement; changes++ }
        { print }
        END { if (changes != 1) exit 1 }
    ' "$here/src/lib.rt" >"$pkg/src/lib.rt"
    if "${build[@]}" >"$pkg/negative.log" 2>&1; then
        echo "FAIL: the mutant passed verification" >&2
        exit 1
    fi
    cat "$pkg/negative.log"
    if ! grep -Fq "\`$function_name\` has goals" "$pkg/negative.log" ||
       ! grep -Fq 'goal returns' "$pkg/negative.log"; then
        echo "FAIL: expected an unsatisfied return goal for $function_name" >&2
        exit 1
    fi
    echo "Negative check passed for $function_name"
}

reject row_one_matches '    pitch == stride' '    pitch == active'
reject packed_gap '    stride - active' '    stride'
reject row_offset '    row * stride + step' '    row * stride'
reject wide_product '    (row as u64) * (pitch as u64)' '    (row as u64) + (pitch as u64)'
reject product_fits '        product < 2147483648' '        product <= 2147483648'
reject physical_slot '    wide_product(block, capacity) + (offset as u64)' '    wide_product(block, capacity)'
reject prefix_overlap '    start < cached' '    start <= cached'
reject prefix_conflict '    if previous >= write_step {' '    if previous > write_step {'
reject same_slot '    before == physical_slot(current, capacity, offset)' '    before == physical_slot(prior, capacity, offset)'
reject generation_matches '    producer == current' '    producer <= current'
reject copy_matches '    if source != current {' '    if source > current {'
reject prefix_transition '    if old_length != prefix_length {' '    if old_length > prefix_length {'
reject write_permitted '    frozen == 0' '    frozen <= 1'
reject cow_cell '    before == copied' '    before == retained'
reject page_reusable '    if refs != 0 {' '    if refs > 1 {'
reject reference_valid '    if refs == 0 {' '    if refs == 1 {'
reject accepted_edge '    parent_code == previous_code' '    parent_code <= previous_code'
reject resolution_complete '    copies == 1' '    copies <= 1'
reject round_action '    phase == action' '    phase >= action'
reject owner_stamp '            return (previous as u64) + 1;' '            return previous as u64;'
reject owner_refs '        return (refs as u64) - 1;' '        return refs as u64;'
reject owner_frozen '        return action;' '        return 0;'
reject owner_member '    prior' '    0'
reject strictly_newer '    previous < proposed' '    previous <= proposed'
reject extend_path '        return child + 1;' '        return child;'
reject advance_round '    if phase != action {' '    if phase < action {'
reject selected_slot '    physical_slot(row, capacity, code - 1)' '    physical_slot(row, capacity, 0)'
reject slot_in_draft '    slot - base < (live as u64)' '    slot - base <= (live as u64)'
reject commit_copy '    advance_round(phase, 1, code)' '    3'
reject prefix_extent '    if remaining < size {' '    if remaining > size {'
reject prefix_remap_total '    if old_page != new_page {' '    if old_page == new_page {'
reject prefix_hit_total '    (prior_count as u64) + ((cached - start) as u64)' '    (prior_count as u64) + ((stop - start) as u64)'
reject prefix_earlier '    candidate_index < prior_index' '    candidate_index <= prior_index'
reject consume_record '    if planned_width != actual_width {' '    if planned_width < actual_width {'
reject owner_issue '            return 3;' '            return 2;'
reject cow_issue '        return 2;' '        return 1;'
reject owner_post '    frozen == old_frozen' '    frozen >= old_frozen'
reject detach_commit '    verified == words' '    verified <= words'
reject open_round '    if phase != 2 {' '    if phase > 2 {'
reject draft_parent '    parent_code <= child' '    parent_code < child'
reject finish_round '    if accepted > code {' '    if accepted >= code {'
reject draft_location '    if offset >= (live as u64) {' '    if offset > (live as u64) {'
reject path_seen '    code == observed' '    code <= observed'
reject round_issue '    if base != wide_product(row, width) {' '    if base > wide_product(row, width) {'
reject edge_issue '    if child >= live {' '    if child > live {'
reject copy_issue '    if source < current {' '    if source <= current {'
reject prefix_protected '    if current <= prior {' '    if current >= prior {'
reject prefix_mapped '    if offset < protected {' '    if offset <= protected {'
reject prefix_ordered '    prior < next' '    prior <= next'
reject prefix_diagnosis '    if remaps > 0 {' '    if remaps > 1 {'
reject planned_row '    if start != observed_start {' '    if start < observed_start {'
reject event_order '    previous <= current' '    previous < current'
reject snapshot_extent '    planned == copied' '    planned == retained'
reject layout_inside '    start + (active as u64) <= storage' '    start + (active as u64) < storage'
reject layout_last_safe '        return 2147483647 / divisor;' '        return 2147483648 / divisor;'
reject layout_first '        return 1;' '        return 0;'
reject layout_kind '        if (pitch as u64) >= storage {' '        if (pitch as u64) > storage {'
reject layout_boundary '    !product_fits(wide_product(first, pitch), bits)' '    product_fits(wide_product(first, pitch), bits)'
reject ticket_step '    if phase == 2 {' '    if phase == 1 {'
reject ticket_count '    (pending as u64) - 1' '    pending as u64'
reject ticket_fence '    if target_pending != 0 {' '    if target_pending > 1 {'
reject ticket_link '    if ticket != issued_ticket {' '    if ticket < issued_ticket {'
reject lease_guard '        if ticket_fence(pending, after) != 0 {' '        if ticket_fence(0, after) != 0 {'
reject page_chain '    if previous >= position {' '    if previous > position {'
reject ticket_span '    if receipt != stamp {' '    if receipt > stamp {'
reject collective '    if key != planned {' '    if key > planned {'
reject flight '        if state != live {' '        if state < live {'
reject joined '    expected == observed' '    expected <= observed'
reject prefix_entry '    (step as u64) * 4294967296 + (length as u64)' '    (step as u64) * 4294967296'
reject prefix_chain '    if length != covered {' '    if length < covered {'
reject round_chain '    if prior != base + (code as u64) {' '    if prior > base + (code as u64) {'
reject scatter_route '    if slot >= slots {' '    if slot > slots {'
reject scatter_claim '    if prior != 0 {' '    if prior > 1 {'
reject scatter_word '        return before as u64;' '        return value as u64;'
reject scatter_effect '        return 2;' '        return 1;'
reject sched_phase '        if phase == 2 {' '        if phase == 1 {'
reject sched_fence '    op < 3' '    op <= 3'
reject capture_position '    if observed != cursor {' '    if observed < cursor {'
reject capture_field '    observed == recorded' '    observed <= recorded'
reject kv_epoch '    if (previous as u64) + (fresh as u64) != tag as u64 {' '    if (previous as u64) + (fresh as u64) < tag as u64 {'
reject kv_refs '    if refs != 1 {' '    if refs > 2 {'
reject kv_pending '    if op == 8 {' '    if op == 7 {'
reject sched_commit '    if next == 4 {' '    if next == 2 {'
reject kv_commit '    if remaining == 2 {' '    if remaining == 1 {'
reject kv_visible '    if op == 8 {' '    if op == 5 {'
reject kv_consume '    if pending != 0 {' '    if pending > 1 {'
reject kv_origin '    if prior > seq {' '    if prior >= seq {'
reject kv_completion '        return tag == issued_tag;' '        return tag <= issued_tag;'
reject attention_visible '    q - k < window' '    q - k <= window'
reject memory_race '    if a_start >= b_end {' '    if a_start > b_end {'
reject quant_bound '    wide_product(a, db) + wide_product(b, da) + wide_product(da, db)' '    wide_product(a, db) + wide_product(b, da)'
reject quorum '    members - votes < votes' '    members - votes <= votes'
reject replica_ack '    if incoming != term {' '    if incoming > term {'
reject recover_tip '    common == tip' '    common <= tip'
reject queue_budget '    wide_product(ahead + 1, period) - (age as u64)' '    wide_product(ahead + 1, period)'
reject queue_head '        return age + 1 < period;' '        return age < period;'
