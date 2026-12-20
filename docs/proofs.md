# Verify an inference cache counterexample

A KV writer can hit valid memory and still overwrite another request's
prefix. This guide checks one such failure. Start with Python 3.10+ in a
checkout of Triton Guard 1.2 or later. Choose a fresh directory for each export.

```sh
python -m pip install .
triton-guard minimize examples/prefix-overwrite.jsonl --continuity --out paused
triton-guard certify --bundle paused --out proof
triton-guard verify-proof proof --against examples/prefix-overwrite.jsonl --json
```

## Read the claim

At step 0, `r0` uses offsets 0 and 1 of page 2. At step 1, `r1` writes
offset 0. At step 2, `r0` resumes from the same page. With four slots per
page, the conflicting slot is **2 × 4 + 0 = 8**. Each batch on its own
agrees with its block table.

The [Rattle function](../rattle/src/lib.rt) `prefix_conflict` requires a
nonempty write interval inside a page and a cached length at most the
page capacity. Its result is true exactly when the following all hold.

- The original, written and resumed physical pages agree.
- The writer and owner are different requests.
- The write falls strictly between the owner's two observations.
- The start of the write is below the cached length.

An append beginning at offset 2 would be safe for this prefix. The
[compiled comparison](../rattle/replay/compare.py) tests the boundary,
alias, page and ordering conditions. A separate [AnTT theorem](../rattle/theory/src/Lib.antt)
shows why testing the start suffices to detect interval overlap.

| Finding | What the witness establishes | Input to `minimize` |
| --- | --- | --- |
| `prefix_overwrite` | A different alias wrote a live prefix slot between observations. | `examples/prefix-overwrite.jsonl --continuity` |
| `page_changed` | A cached coordinate resolves to distinct slots across two observations. | `examples/page-changed.jsonl --continuity` |
| `stale_write` | The observed producer generation predates the new allocation. | `examples/lifetime.jsonl` |
| `stale_source` | A copy selects the expected slot with an earlier generation. | `examples/rollback.jsonl` |

For generation tags and copy assumptions see [state proofs](state-proof.md).
An incomplete history or unsupported failure can be useful for diagnosis
even when it lacks the evidence required by a certificate.

## Run the formal checks

Use the [pinned toolchain](../rattle/README.md#check-the-rattle-implementation)
on x86-64 Linux. Build AnTT and bootstrap Rattle as described there.
From the Triton Guard root, check the contracts and build a fresh driver.

```sh
export ANTT_BIN="$(realpath ../anthropics-rattle/antt/target/release/antt)"
export RATTLE_BIN="$PWD/kv-replay"
bash rattle/check.sh ../anthropics-rattle
TRITON_GUARD_REPLAY_OUT="$RATTLE_BIN" bash rattle/replay.sh ../anthropics-rattle
```

Then verify the recording and generated goals together.

```sh
triton-guard verify-proof proof --against examples/prefix-overwrite.jsonl \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal --json
```

The command requires all three options and fails if any check fails.
Run `python3 ci/check_proofs.py` with both variables set to repeat the
four examples and the [negative controls](proof-ci.md). Hosted CI checks
AnTT separately. It leaves compiled Rattle replay to the local build.

## What the result means

| Field | Successful value | Checked by |
| --- | --- | --- |
| `binding` | `matched` | Python replays the reduced failure, extracts a witness and regenerates the proof files in a fresh directory. |
| `original` | `matched` | Python compares the complete event digest, repeats the reduction and compares diagnostics and retained events. |
| `antt` | `passed` | AnTT accepts all declarations in the reconstructed project with zero rejections and zero holes. |
| `rattle` | `passed` | A trusted driver returns the expected values for the witness and the opposite Boolean controls. |
| `full_check` | `true` | All four rows above passed for this finding. |

`ok` covers only the requested checks. A tool that was skipped reports
`not_run`. Require `full_check` for a review that needs all the evidence.
A passing verification confirms a counterexample. To test a fix, inspect
a fresh capture for the absence of the failure.

The checks rely on complete observations, stable request aliases, one
pool and the event model for the selected checker. In particular,
[continuity](continuity.md) assumes append-only progress and stable pages.
A legitimate remap requires allocation and copy evidence. The recorder,
Python extraction, mapping to integer aliases, compiler, checker and
driver are trusted. The command does not attest how a binary was built.
The library proof covers its stated contracts. It cannot establish that
a GPU performed the recorded stores or that every model output is correct.

## Review someone else's evidence

Keep your own original recording. The proof directory contains
`trace.jsonl`, `report.json`, `evidence.json`, `antt-project.json` and
`src/Lib.antt`. The evidence index binds the reduced data files to their
witness. The report stores a SHA-256 digest of **all** events, including
those removed by reduction. Each event is serialized with Python's
`json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False)`
and a trailing LF. JSON spacing and object key order can vary. This
digest checks consistency. It cannot authenticate who made the recording.

Use your own installed verifier and trusted executables. The verifier
compares received files with freshly generated ones and runs the tools
on its own reconstruction. Review aliases and metadata before sharing.
Reports made before 1.2 still support `verify`. Rerun `minimize` on
the original events to add the digest required by `--against`.

## Try a controlled mutation

```sh
python examples/prove_remap.py --out remap --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
```

The [experiment](../examples/prove_remap.py) copies two A10 batches from
a [boundary capture](results/vllm-boundary/capture-0.jsonl) and changes the
first page of `r2` from 2 to 7. Token 64 still uses the same new page.
The individual batch checks pass, but the first 64 historical slots now
resolve to a different page. The script requires that the evidence match
the modified recording and fail against the unchanged capture. The fault
is injected in a copy. See the [test record](results/proofs.txt).
