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
