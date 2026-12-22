#!/usr/bin/env bash
# The source mode needs a dedicated, pre-provisioned, trusted Linux worker.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export XDG_CACHE_HOME="$work/cache"
unset ANTT_BIN RATTLE_BIN TRITON_GUARD_REPLAY_OUT
case "${1:-}" in
    source)
        : "${TG_UPSTREAM:?set the pinned, bootstrapped Rattle checkout}"
        : "${TG_ASSETS:?set the offline release directory}"
        : "${TG_COMPILER_SHA256:?set the reviewed bootstrap compiler SHA256}"
        [[ "$TG_UPSTREAM" == /* && "$TG_ASSETS" == /* ]]
        [[ "$TG_COMPILER_SHA256" =~ ^[0-9a-f]{64}$ ]]
        pin=3237c1496bb7566637d2bacf51c67d8c984d4e56
        test "$(git -C "$TG_UPSTREAM" rev-parse HEAD)" = "$pin"
        git -C "$TG_UPSTREAM" diff --exit-code HEAD --
        build="$TG_UPSTREAM/rattle/build"
        diff -qr "$build/stage4" "$build/stage5"
        cmp "$build/stage5/rattle" "$build/rattle"
        test "$(sha256sum < "$build/rattle" | cut -d ' ' -f 1)" = "$TG_COMPILER_SHA256"
        python3 -m triton_guard tools install --from-dir "$TG_ASSETS" --json
        ;;
    release)
        python3 -B ci/check_contract_inventory.py
        python3 -B ci/check_refinement.py
        python3 -m triton_guard tools install --json
        ;;
    *)
        echo 'usage: bash ci/formal_ci.sh source|release' >&2
        exit 2
        ;;
esac

python3 -m triton_guard tools doctor --json | tee "$work/tools.json"
python3 -m triton_guard check --rows 1 --cols 2 --stride 2 --kernel-stride 4 --installed-rattle --json
python3 -m triton_guard verify-trace examples/prefix-model.jsonl --model prefix --out "$work/proof" --json
python3 -m triton_guard check-proof "$work/proof" --against examples/prefix-model.jsonl --model prefix --require-formal --json

ANTT_BIN=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["antt"])' < "$work/tools.json")
RATTLE_BIN=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["rattle"])' < "$work/tools.json")
export ANTT_BIN RATTLE_BIN
if [[ "$1" == source ]]; then
    # check_formal builds and proves this checkout, mutates each contract,
    # compiles its own replay, then runs the AnTT and trace checks below.
    export TRITON_GUARD_REPLAY_OUT="$work/current-replay"
    bash ci/check_formal.sh "$TG_UPSTREAM"
    export RATTLE_BIN="$TRITON_GUARD_REPLAY_OUT"
else
    python3 rattle/replay/compare.py "$RATTLE_BIN"
    python3 -Bu ci/check_scheduler.py "$RATTLE_BIN"
    python3 -Bu ci/check_schedule_graph.py "$RATTLE_BIN"
    python3 -u ci/check_proofs.py
    python3 -u ci/check_models.py --require-formal --all-captures
fi
python3 -m triton_guard sample spec-decode --out "$work/draft-check.jsonl"
python3 -m triton_guard spec-decode "$work/draft-check.jsonl" --require-formal \
    --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
python3 -B ci/check_inference.py "$RATTLE_BIN"
python3 -B ci/check_decisions.py "$RATTLE_BIN"
for model in attention memory quantization recovery progress; do
    python3 -m triton_guard "$model" --example --require-formal --json \
        --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
done
python3 -m triton_guard verify-trace examples/scatter.jsonl --model scatter \
    --coverage examples/plans/scatter.jsonl --require-coverage --json \
    --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
for case in short boundary; do
    d="docs/results/vllm-3/$case"
    python3 -m triton_guard verify-trace "$d/trace.jsonl" --model prefix \
        --coverage "$d/scheduler.jsonl" --require-coverage --json \
        --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
done
for n in 2 4 6; do
    python3 -m triton_guard collectives "docs/results/gloo/real$n" --world-size "$n" \
        --require-formal --json --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
done
d=docs/results/vllm-3/boundary
for action in out check; do
    python3 -m triton_guard counterexample "$d/trace.jsonl" --model prefix \
        --coverage "$d/scheduler.jsonl" --require-coverage --kind page_changed \
        "--$action" "$work/changed" --require-formal --json \
        --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
    python3 -m triton_guard counterexample examples/scatter.jsonl \
        --model scatter --coverage examples/plans/scatter.jsonl --kind untouched_changed \
        "--$action" "$work/stray" --require-formal --json \
        --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
    python3 -m triton_guard counterexample examples/speculation-model.jsonl \
        --model speculation --coverage examples/plans/sglang.jsonl --kind stale_source \
        "--$action" "$work/counterexample" --require-formal --json \
        --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
done
python3 -m unittest discover -s tests -v
