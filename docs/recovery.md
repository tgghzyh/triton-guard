# Checking KV metadata recovery

Use `triton-guard recovery` to check a recorded sequence of elections,
writes, failures, catch-up and reads against a fixed-membership majority log.
A value is a positive integer representing a KV metadata update, such as a
generation ID. The check asks whether the observed commits and repairs keep
the same prefix and whether a reader could have seen the returned value.

## Try a failover

```sh
triton-guard recovery --example --json
triton-guard recovery --example --require-formal \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --json
```

The built-in 14-event example drops a message, repairs a lagging replica,
then loses the first leader during an open proposal. A second leader
commits a different value at the still-uncommitted index. Both repairs
must install every certified entry. The passing report has two commits,
one lost message, one crash, two repairs and final term 2.

For a real **local CPU process** exercise, run the following from a source
checkout. Capture requires only the Python standard library and a fresh
output filename.

```sh
python examples/capture_recovery.py --out failover.json
triton-guard recovery failover.json --require-formal \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --json
```

Use absolute paths to the matching trusted proof tools or omit both
paths with a matching local bundle installed. Without `--require-formal`
or explicit tool paths the command performs a Python replay.

The capture starts three independent child processes with per-replica
files in a temporary directory. All three commit 11. Replica 1 proposes
22 and exits abruptly with code 23 before commit. Replicas 2 and 3 elect
a new leader and commit 33 at index 2. A fourth process restarts replica 1
from its file containing only `[11]`, installs `[11, 33]` from replica 2
and reads back 33. The coordinator checks the exit status and replies,
records 13 events and cleans up its workers and files. The local capture
and built-in example exercise different histories.

With strict replay the 13-event recording produced 17 distinct AnTT claims
and 11 Rattle decisions. Its SHA-256 is
`e29d48b08e781e2cf378b89ef7f95ed3b749c9071d99637d073aece7955052e1`.
A digest supplied independently with `--expected-sha256` binds replay to
the exact file bytes. The checker also rereads the file before returning.

## Make a failure reproducible

Change the repair to install the lost proposal while keeping the correct
log length.

```sh
python - <<'PY'
import json
from pathlib import Path

trace = json.loads(Path("failover.json").read_bytes())
repair = next(e for e in trace["events"] if e["op"] == "repair")
repair["log"][-1] = 22
with open("stale.json", "x", encoding="utf-8") as out:
    json.dump(trace, out)
PY
triton-guard recovery stale.json  # expected exit 2 at event 12 (repair)
```

Successful replay exits 0. Inspect `full_check`, `antt` and `rattle` in
the JSON report to see which checks ran. Invalid input, a model violation
or checker disagreement exits 2 with a diagnostic on stderr. Event numbers
in errors start at 1. The Python state machine can reject a history before
either external tool is invoked.

## Recording a history

Use a UTF-8 JSON object with exactly `members` and `events`. Provide
1–4096 fixed members and 1–4096 events within a 1 MiB regular file.
Each event has an `op` field and exactly the fields in the table.
Node IDs range from 1 through `members`. Terms, indices and values are
positive unsigned 32-bit integers. Lists contain integer IDs or values.
The certified log starts empty, all members start live and there is no
initial leader. A current replica is live and has the whole committed log.

| Operation | Fields besides `op` | Rule |
| --- | --- | --- |
| `elect` | `term leader voters` | Enter a strictly larger term. The distinct current voters include the leader and exceed half the membership. The new term discards any open proposal and votes. |
| `propose` | `term node index value` | Only the leader may propose. There is one open slot at a time, immediately after the committed prefix. The proposal counts as the leader's vote. |
| `ack` | `term node index value` | A current eligible follower acknowledges the open term, slot and value. Identical retransmissions contribute one vote in total. |
| `drop` | `term node index value` | Record loss of a message for that proposal to a follower that has yet to vote. Delivery can be retried. A drop contributes no vote. |
| `commit` | `term index value` | Append the exact proposal once a live strict majority has acknowledged it. Only the voters advance their durable tips. |
| `crash` | `node` | Mark a live member down and withdraw its pending vote. A leader failure also discards the proposal and requires a new election. |
| `repair` | `term node source log` | Bring a down or lagging replica current using a distinct current source. The ordered list must equal the complete certified log, including the empty list before the first commit. |
| `read` | `term node index value` | A current replica returns the committed value at that one-based index. |

All term-bearing operations except elections require the active term
and an elected leader. If a follower crashes while a proposal is open,
its ACK for that proposal stays ineligible even after repair. This also
blocks a delayed first ACK that reaches the observer after restart.
The replica can participate again on a fresh proposal once current.

End with at least one commit, no open proposal and all members current.
The checker deliberately requires catch-up even for a replica left
behind by an otherwise valid majority commit.

## Proof scope and assumptions

- The Python state machine interprets the supplied total order, validates
  identities and payloads, counts distinct votes, maintains the certified
  log and compares every repaired entry. It computes the live and matching
  flags used by the driver.
- Rattle checks `quorum` for a strict majority, `replica_ack` for term,
  next index and eligibility, and `recover_tip` for term, length and common
  prefix length. AnTT checks concrete arithmetic facts including membership
  counts, consecutive certificate overlap, term increases and value
  equalities. The separately checked theory proves `voting_overlap`,
  `fenced_epoch`, `fixed_slot` and `repair_projection` under their stated
  set-size, monotonicity, preservation and prefix hypotheses.
- The model assumes a complete, trustworthy serialization of events,
  stable identities and atomic metadata commits. A read checks a committed
  slot on a current replica. It does not run a fresh quorum or lease
  protocol. Progress can stall if no current majority can elect a leader.
- The local exercise uses process exits, pipes and ordinary files on one
  machine. It does not establish network partition behavior, power-loss
  durability, arbitrary consensus safety or liveness, Byzantine tolerance,
  membership changes, GPU KV tensor contents or production engine recovery.
  Those require their own instrumentation and evidence.
