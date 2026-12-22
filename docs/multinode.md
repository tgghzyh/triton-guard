# Verify an asynchronous SUM across two hosts

Use this experiment to check a distributed PyTorch installation and retain
the observations behind each result. Each host runs 1, 3 or 6 workers.
Every worker submits two asynchronous SUMs on distinct buffers, waits for
both and safely reuses one buffer for a third SUM. Even and odd ranks wait
in opposite orders.

The experiment checks 384, 1,152 or 2,304 output elements across the group.
The [general recorder](collective-capture.md) supports application tensors.
This example exports every value from its small synthetic vectors.

## Capture on two Linux hosts

Use the same checkout and PyTorch environment on each host. Install the
checkout with `python -m pip install .`. Choose a reachable address on
node 0, an available rendezvous port and a fresh run label. Each host
needs a distinct hostname and Linux boot ID, readable through procfs.
Local workers share their node's output directory. The two hosts do not
need shared storage.

Start this command on both hosts with the same settings except for
`NODE`. Set it to 0 on the first host and 1 on the second. The first
example uses CPU Gloo.

```sh
NODE=0
MASTER=host0.example
PORT=29400
RUN=sum-gloo-001
BACKEND=gloo
N=1
python -m torch.distributed.run --nnodes=2 --node-rank="$NODE" \
  --nproc-per-node="$N" --master-addr="$MASTER" --master-port="$PORT" \
  --max-restarts=0 examples/capture_multinode.py --backend "$BACKEND" \
  --run-id "$RUN" --out "$RUN-node$NODE"
```

To use NCCL, set `BACKEND=nccl`, choose a fresh `RUN` and select
`N=1`, `3` or `6` on both nodes. Use a CUDA build with NCCL and restrict
`CUDA_VISIBLE_DEVICES` to the assigned idle GPUs on each host. Each worker
uses the CUDA index corresponding to its local rank. The process group
timeout defaults to 120 seconds. The capture option `--timeout-seconds`
accepts 1 through 1,800 and applies after torchrun rendezvous.

Wait for both launchers to exit successfully. Keep their matching
`session_sha256` strings with the run log. A failed launch can leave
partial evidence. Always restart with a new label and empty destination
paths that do not yet exist.

## Verify on one machine

Copy both complete directories to the verification machine. Preserve their
contents byte for byte. The checker runs without PyTorch or GPUs. Set the
same `RUN`, `BACKEND` and `N` as above and use the digest printed during
capture. With the [installed tools](tools.md), run

```sh
SESSION=replace_with_the_64_hex_digits_from_capture
triton-guard multinode "$RUN-node0" "$RUN-node1" \
  --run-id "$RUN" --session-sha256 "$SESSION" \
  --backend "$BACKEND" --nproc-per-node "$N" \
  --out "$RUN-merged" --require-formal --json
```

The installed command works from the wheel. From a checkout,
`python examples/check_multinode.py` takes the same arguments.
To use a source build, append `--antt "$ANTT_BIN" --rattle "$RATTLE_BIN"`
with absolute paths. A successful strict check reports `ok: true`,
`kind: ok`, `full_check: true`, `numeric_antt: "passed"` and the checked
element count in `output_words_checked`. Omitting all formal flags runs
the Python checks with `full_check: false`, `numeric_antt: "not_run"`
and zero numeric proof counts. Omitting `--session-sha256` still checks the
two manifests against one another but cannot distinguish two complete
experiments under the same label. Keep the independent digest when
reproducing a specific launch.

The optional `--out` exports only the verified rank traces to a fresh
directory. Keep both originals to repeat the numerical and topology
checks. You can replay just the collective contracts later.

```sh
triton-guard collectives "$RUN-merged" --world-size "$((2*N))" --require-formal --json
```

## What the evidence covers

* Each `node.json` holds an ordered list of all rank receipt digests,
  exchanged through the process group. Each `rank-N.json` binds its own
  `rank-N.jsonl` trace to the worker identity, three initial vectors, three
  result vectors and six host timing spans. Missing, edited, extra and
  mixed-run files fail verification. Distinct process nonces bind each
  fresh roster to a session. The rank headers and operation keys use its
  first 32 bits. The manifests use the complete digest.
* The collector compares per-run fingerprints of hostnames, boot IDs and
  processes. CUDA workers report a fingerprint of their GPU UUID or,
  when unavailable, the corresponding visible device identifier. These
  checks assume a trusted collector and a consistent device mapping on
  each host. They do not attest hardware identity or authenticate files.
* Python recomputes every input and checks every output against an exact
  closed-form sum. For rank `r`, lane `i` and a session constant `t` in
  1 through 65,536, the inputs are `i + 2**r`, `(i+3)*(r+1) + t` and
  `2**r - i*(r+1) - t`. All integers and intermediate sums fit exactly
  in float32 for all supported world sizes.
* Timing spans use a process-local monotonic clock. A completion ends
  after the host has observed the wait, including CUDA event
  synchronization for NCCL. The checker enforces local call order
  without comparing clocks across hosts. Two outstanding handles do
  not establish network overlap or measure throughput.
* The existing collective verifier checks the SUM schedule, buffer
  epochs, completions and terminal idle state. Strict mode runs AnTT
  and the compiled Rattle replay driver on these decisions.

## What AnTT proves about the measured numbers

Strict mode builds an additional arithmetic proof from the recorded
inputs and outputs. For each of the 3 operations and each of the 64
lanes, AnTT checks that the actual result on rank 0 equals the sum of
all ranks' actual inputs. A separate equality checks each other rank's
result against rank 0 for that lane. Repeated values still produce
separate obligations. The report keeps the collective `claims` count
separate from these numerical obligations.

| Ranks | `sum_claims` | `broadcast_claims` | Numerical obligations |
| ---: | ---: | ---: | ---: |
| 2 | 192 | 192 | 384 |
| 6 | 192 | 960 | 1,152 |
| 12 | 192 | 2,112 | 2,304 |

The third operation has signed values. To express it with natural
numbers, the checker adds 131,072 to each measured input and
`world_size * 131072` to every measured output. The constant cancels
from both sides. The checker requires exact integer values in the
supported range and never rounds measurements. AnTT must accept every
generated declaration without holes before a strict check can pass or
export traces.

These equalities establish a property of the supplied vectors.
They do not certify the recording process, host identities, timings,
NCCL or Gloo transport, or arbitrary floating-point reductions.
