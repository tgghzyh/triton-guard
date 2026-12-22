#!/usr/bin/env bash
# Use a trusted bootstrap. Discard the driver unless an export was requested.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo 'usage: bash ci/check_formal.sh /path/to/anthropics-rattle' >&2
    exit 2
fi
upstream=$(cd -- "$1" && pwd -P)
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$root"
python3 -B ci/check_contract_inventory.py
python3 -B ci/check_refinement.py
export ANTT_BIN=${ANTT_BIN:-"$upstream/antt/target/release/antt"}
if [[ $ANTT_BIN != /* || ! -x $ANTT_BIN ]]; then
    echo 'set ANTT_BIN to an absolute path to the trusted AnTT checker' >&2
    exit 2
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export RATTLE_BIN="${TRITON_GUARD_REPLAY_OUT:-$work/replay}"
bash rattle/check.sh "$upstream"
TRITON_GUARD_REPLAY_OUT="$RATTLE_BIN" bash rattle/replay.sh "$upstream"
python3 -Bu ci/check_scheduler.py "$RATTLE_BIN"
python3 -Bu ci/check_schedule_graph.py "$RATTLE_BIN"
sha256sum rattle/src/lib.rt rattle/proofs/Lib.antt rattle/theory/src/Lib.antt \
    rattle/replay/src/main.rt "$upstream/rattle/build/rattle" "$ANTT_BIN" "$RATTLE_BIN"
PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_layout_proof.py' -v
python3 -Bu ci/check_proofs.py
python3 -Bu ci/check_models.py --require-formal --all-captures
