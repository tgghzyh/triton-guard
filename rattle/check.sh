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
    sed "s/^$original$/$mutant/" "$here/src/lib.rt" >"$pkg/src/lib.rt"
    grep -Fxq "$mutant" "$pkg/src/lib.rt"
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
