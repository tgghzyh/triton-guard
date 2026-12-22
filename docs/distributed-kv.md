# Check a sharded KV cache across two hosts

Run this small, controlled workload before debugging a tensor-parallel
scheduler. Each rank owns one head. Every token has two K lanes and two
V lanes in a four-page cache. Ranks should contain **different** values
for their respective heads. The check asks which shard wrote each
physical word, whether a page changed hands correctly, and whether all
ranks received the same sum of the observed shards.

## Capture

Use the checkout's `examples` directory on both hosts. If you stage only
the two-node probes, copy `capture_multinode.py` alongside
`capture_distributed_kv.py`. The scripts share process identity and
rendezvous checks.

Use two Linux hosts with distinct hostnames and boot IDs, the same
checkout, Python 3.10+ and PyTorch with distributed support. Install
the checkout on each host or set `PYTHONPATH="$PWD/src"` from its root.
Choose a reachable rendezvous address and port. Set `NODE=0` on the
first host and `NODE=1` on the second. Choose a fresh run label and new
node-local directories for each attempt.

```sh
NODE=0
MASTER=host0.example
PORT=29400
RUN=kv-gloo-001
BACKEND=gloo
N=1
python -m torch.distributed.run --nnodes=2 --node-rank="$NODE" \
  --nproc-per-node="$N" --master-addr="$MASTER" --master-port="$PORT" \
  --max-restarts=0 examples/capture_distributed_kv.py \
  --backend "$BACKEND" --run-id "$RUN" --out "$RUN-node$NODE"
```

Use `BACKEND=nccl` with CUDA-enabled PyTorch to make the writes, reads,
and SUMs run on GPUs. Each host needs one visible and available GPU per
worker, selected through `CUDA_VISIBLE_DEVICES`. Both backends support
`N=1`, `3` or `6` on each host, for 2, 6 or 12 ranks. The optional
`--timeout-seconds` argument on the capture script controls the process
group timeout after rendezvous and defaults to 120 seconds.

Both launchers must finish successfully. Save their independently printed
`session_sha256` strings and check for an exact match. Keep each complete
directory unchanged. The files contain per-run fingerprints of hosts,
processes and devices. Keep the raw records and launcher logs private.

## Verify offline

Copy the two directories to one machine and keep the same `RUN`,
`BACKEND` and `N`. With [the matching tools](tools.md) installed, run

```sh
SESSION=replace_with_the_64_hex_digits_from_both_launchers
triton-guard distributed-kv "$RUN-node0" "$RUN-node1" \
  --backend "$BACKEND" --run-id "$RUN" --nproc-per-node "$N" \
  --session-sha256 "$SESSION" --require-formal --json
```

Verification needs neither PyTorch nor a GPU. For a trusted local build,
pass both `--antt "$ANTT_BIN"` and `--rattle "$RATTLE_BIN"` as absolute
paths. Omitting the tool paths and `--require-formal` runs Python checks
only, with `full_check: false` and `numeric_antt: "not_run"`.

On success, inspect `rank_proofs` in rank order, `collectives`,
`sum_claims` and `broadcast_claims`. A strict two-rank run checks 96
written words, 192 individual SUMs and 192 equalities for the second
rank. At 12 ranks the same three steps cover 576 writes and 2,304
measured output words.

A failure such as `rank 1 step 2 scatter.addresses[1]` points to the
second address of the last write. Inspect `rank-1.json` in the second
node's directory for a two-rank launch. A manifest disagreement means
a file is missing, has changed or belongs to another capture. Recover
the original directory or repeat the experiment with a fresh label.

## What is verified

| Step | Written slots | Ownership |
| --- | --- | --- |
| 0 | 3, 0, 4, 7 | Allocate pages 0 and 1 to request 11 at generation 1 |
| 1 | 1, 2, 5, 6 | Continue the same two pages |
| 2 | 2, 1, 3, 0 | Release page 0, allocate generation 2 to request 29 and rewrite all four slots. Retain page 1 |

Each step writes 16 float32 elements with PyTorch `scatter_`. The
recorder saves the actual index tensor, source bits, 64-word cache
snapshots before and after the write, device owner and generation
arrays, and the values entering and leaving an asynchronous SUM. Each
SUM uses the same scratch buffer and must complete before reuse. A
digest exchange after each wait binds the next step to all ranks'
observations. Each launcher reports a final digest over the complete plan
and all rank receipts.

* Python checks the roster, shard partition, fixed plan, digest chain,
  cache continuity, actual tensor indices and exact values against an
  independent scalar reference. The untouched half of the cache remains
  zero. All inputs and intermediate sums are nonnegative integers below
  the exact float32 bound of 2^24.
* Strict mode runs AnTT and the compiled Rattle replay on the recorded
  scatter and ownership histories against separate schedule projections,
  and on the group SUM order, buffer epochs and completions. The
  ownership adapter maps the checked request labels to `r11` and `r29`.
* AnTT checks each measured rank-zero result against the sum of all
  corresponding input lanes, then checks every other recipient against
  rank zero. The [multinode arithmetic checker](multinode.md) preserves
  a separate obligation for every lane.

The SUM of the shard snapshots is a diagnostic collective. The experiment
does not run attention, prove an arbitrary scheduler correct, certify
network transport or measure inference throughput. The collector and its
reading of device tensors are trusted. Device indices are element offsets,
not hardware memory transactions. The join between the independent proof
models and the rank identities is checked by Python.

## Single-host CPU integration test

On Linux with PyTorch Gloo, run the opt-in test from the checkout.

```sh
PYTHONPATH="$PWD/src:$PWD/tests" TRITON_GUARD_TEST_GLOO=1 \
  python -m unittest -v test_distributed_kv.DistributedKV.test_single_host_gloo
```

Set `TRITON_GUARD_TEST_GLOO_LOCAL_SIZE` to 3 or 6 to run 6 or 12
processes respectively. The default is 1 worker per simulated node.

The default uses two real CPU processes and loopback Gloo on **one physical
host**. Only this test substitutes per-worker host and boot labels. It
cannot establish cross-host or GPU behavior. Set both `ANTT_BIN` and
`RATTLE_BIN` for strict verification. Set `TRITON_GUARD_TEST_GLOO_OUT`
to a new directory to keep the records, launcher logs and
`single-host-gloo.json`.
