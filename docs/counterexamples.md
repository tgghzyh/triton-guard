# Find and replay a counterexample

Start with a complete JSON Lines history that the selected
[trace model](trace-proofs.md) can certify. If the history is clean,
`counterexample` searches for one scalar change that exposes a violation.
If the history already has a violation, it keeps the original records
unchanged and locates the first error. The command never launches a
model or writes to device memory.

## Try a stale speculative copy

Run from this checkout with a new output directory.

```sh
triton-guard counterexample examples/speculation-model.jsonl \
  --model speculation --coverage examples/plans/sglang.jsonl \
  --kind stale_source --out case
```

Open `case/index.html` offline. The original recording selects slot 10
from generation 8. The generated recording changes the producer tag on
line 5 from 8 to 7 while keeping slot 10 and every planned event fixed.
The first violation is `stale_source` at step 5. The view links the earlier
verify at line 1 to the current verify and resolution at lines 3 and 4.
The edit demonstrates the checker's response to a hypothetical fault.
It does not establish that the original worker used stale data.

Recheck the complete bundle using **your own** original and plan.

```sh
triton-guard counterexample examples/speculation-model.jsonl \
  --model speculation --coverage examples/plans/sglang.jsonl \
  --kind stale_source --check case
```

The recheck regenerates the search, both histories, diagnostic, proof
files and HTML in private temporary storage. It compares the complete
file tree, including formatting and the original input bytes. Choosing
the same model, target, search budget, plan and verification mode is
important. Do not use a bundle's own copy as the independent input.
Verify a received bundle before opening its HTML. Generated pages use
escaped text, embedded styles and local links without JavaScript or
network resources. The bundle still contains both full histories. Review
all metadata and captured words before sharing.

For a real recorded fault, try the [A10 history](results/cuda-history/vllm-negative.jsonl).

```sh
triton-guard counterexample docs/results/cuda-history/vllm-negative.jsonl \
  --model prefix --coverage examples/plans/prefix-negative.jsonl --out overwrite
```

The resume at line 4 exposes the overwrite. Lines 1 and 2 identify
the prior observation and the first intervening conflict. The first
violating prefix is found by replaying prefixes of the event stream.
Line numbers start at 1 and distinguish events that share a step. The
short list of related records helps investigation. The certificate
retains every event, including the tail after the first violation.

## What the search covers

Each trial changes a single scalar in a fresh copy of the original.
The first eligible, replayable violation wins. Use `--kind` to request
a particular **first** diagnosis, such as `rolled_back`, `padding`,
`wrong_ticket_generation` or `copy_mismatch`. The search skips clean
and incomplete trials. A different first violation already present
in the input rejects the requested target.

| Model | Candidate changes | With a fixed schedule |
| --- | --- | --- |
| `prefix` | Redirect a retained table entry with no new writes in that row to the next page modulo pool size. For a request seen at least three times, also try giving one intermediate append a fresh alias. | Only retained table entries may change. Every individual batch still has to pass slot checks. |
| `ownership` | Flip the low bit of the last copied or retained word. Also try older generations and different aliases. | Only detach words may change. |
| `scatter` | Flip one observed bit in a written or untouched word, skip or redirect a store, write on a padding lane or break the next launch’s input snapshot. | All dimensions, steps and slot mappings remain fixed. |
| `tickets` | Change a completion or cancellation's generation, alias, block or ticket ID. Also try the detach and page edits above. | Only detach words may change. A trace without snapshots may have no eligible edits. |
| `speculation` | Change the source generation, select a different slot, change the resolver alias or break a selected edge. | Only the copy's source generation and slot may change. |

A source-generation edit prefers a previously observed tag on that row.
A synthetic tag can demonstrate a mismatch even without a recorded earlier
producer. For evidence about actual production, see the
[stale-source certificate](state-proof.md). A fixed schedule is a separate
trusted input and is never rewritten to force a match. Use
`--require-coverage` to reject a missing schedule.

The deterministic search stops after 64 trials by default. Set
`--budget` from 1 to 128. The method does not enumerate all values,
multi-field edits, reorderings or device executions. An exhausted search
cannot establish the absence of a fault. The existing recording and
proof-size limits apply to originals and witnesses.

## Evidence and status

- `source.jsonl` preserves the input bytes. A supplied schedule is saved
  as `coverage.jsonl`. Clean sources have a `source-proof/` certificate.
- `report.json` records the mode, edit coordinates, trial count, stop
  reason, first finding, related lines and verification status.
- `trace.jsonl` and `proof/` reproduce the counterexample. For
  `observed` mode the same certificate verifies the unmodified source.
  A `no_match` result has no counterexample files.
- `index.html` presents the report and timeline with links to the local
  evidence. The HTML itself is not a proof.

Exit 0 means the requested counterexample was reproduced. Exit 1 means
no matching edit was found. Exit 2 indicates an invalid invocation,
unusable input, changed evidence, or a failed verification. The default
runs Python reconstruction. Add `--require-formal` at export and recheck
to require the installed AnTT and Rattle pair, or supply both absolute
paths with `--antt` and `--rattle`. Formal mode checks the original
and the selected witness. Intermediate search trials use Python only.
The tools verify the [model obligations](trace-proofs.md#what-is-proved).
They do not certify the search algorithm, the HTML or a device execution.
