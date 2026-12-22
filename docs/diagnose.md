# Reduce a recorded failure

`diagnose` looks for a shorter way to replay the **first observed violation**.
It keeps whole events, including their original step numbers. Use it on a
failing [trace model](trace-proofs.md) recording. For hypothetical faults in
a clean recording, use [counterexample](counterexamples.md).

## Try a GPU recording on a CPU

The [CUDA fixture](results/scatter-gpu/README.md) includes a deliberately
redirected write. Run from the repository root with a new output directory.

```sh
case_dir=docs/results/scatter-gpu/triton-6-wrong-address
triton-guard diagnose "$case_dir/trace.jsonl" --model scatter \
  --coverage "$case_dir/plan.jsonl" --require-coverage --out redirect
```

Open `redirect/index.html` offline. At step 1, token 0, lane 0 should
write word 24 (slot 4 × width 6). The recording reports word 60.
Both addresses are in bounds. The single event on source line 2 reproduces
`wrong_address`. The report maps that event to witness line 1. Source
and witness lines start at 1, even when several events share a step.

Select a failure-sequence link to see the original event. Filter the
timeline by role or search the visible text for an operation, actor, page
or ticket. The table and evidence remain available without JavaScript.
Use `--json` for the same report data as `report.json`.

Reconstruct the entire bundle from your independent originals before
opening or relying on a report received from someone else.

```sh
triton-guard diagnose "$case_dir/trace.jsonl" --model scatter \
  --coverage "$case_dir/plan.jsonl" --require-coverage --check redirect
```

Use identical options for export and recheck. Exit 0 means the violation
was reproduced and any requested comparisons succeeded. Clean recordings,
incomplete evidence, changed bundle files and invalid invocations exit 2.

## Read the causal context

The reducer locates the earliest failing prefix and protects its last
event. It also protects related events selected by the model. The
required source positions appear in `search.required_lines`.

| Model | Example of evidence kept |
| --- | --- |
| `prefix` | The previous prefix observation, first intervening overwrite and resume. Consecutive steps keep intervening batches. |
| `ownership` | Page allocation and relevant sharing, reference or snapshot history. Copy differences identify the word index without exposing its value. |
| `scatter` | The failing launch and, for a broken snapshot link, the immediately preceding launch. |
| `tickets` | Original issuance and earlier callback for a duplicate completion, or the plans still pending on a fenced page. |
| `speculation` | Current verification and resolution, previous copy if applicable, and an observed producer matching a stale source tag. |

For example, `triton-guard diagnose examples/rollback.jsonl --model speculation --out stale`
keeps the observed generation 7 producer and its resolution. The copy
in generation 8 refers to generation 7. Removing the first round could
preserve the numeric mismatch while losing the producer evidence.
These relationships explain the model finding. They cannot establish
which unobserved device instruction or scheduler decision caused it.

## Interpret the search result

Each candidate is an ordered subsequence of the failing prefix. It must
retain the same original first failing event, kind, step and diagnostic
detail. The reducer never changes a word, renumbers an event or splits a
batch. All minimality claims are relative to these constraints and the
required source positions.

With up to ten optional lines, candidates are tried in increasing size.
For larger inputs, the reducer tries the required lines alone, then
deletes chunks and finally individual lines. The default `--budget 128`
limits candidate subsequences to evaluate (range 1–512). Locating the
first violation, checking ties and verifying the original and final
recordings are outside this count. Search trials use Python.

| `search.guarantee` | Meaning |
| --- | --- |
| `minimum` | Every shorter eligible subsequence was excluded, or all retained lines are required. |
| `one_minimal` | Removing any single optional event breaks the reproduction. Removing several together might still work. |
| `budget` | The best witness found so far was rechecked. Minimality remains unknown. |

## Verify the evidence

The original trace and independent plan are copied byte-for-byte to
`source.jsonl` and `coverage.jsonl`. The original proof in `source-proof/`
checks the entire plan, including rows after the first finding. The
reducer copies exactly the source positions in `search.lines` into
`trace.jsonl` and the same positions from the original plan into
`projection.jsonl`. The witness proof in `proof/` checks that projection.
Only the original plan covers the complete run. Without `--coverage`,
the two plan files are absent and omitted events cannot be ruled out.

By default both proofs are reconstructed in Python. Add
`--require-formal` on export and recheck to require the installed
[AnTT and Rattle tools](tools.md), or supply both absolute paths
with `--antt` and `--rattle`. Both proofs must pass both tools for
`full_check` to be true. Their scope is the recorded model obligations.
The search, explanatory labels and HTML are outside that proof.

**Keep raw bundles private.** The HTML and report JSON replace request
and ticket identifiers with local labels, omit payloads and hide input
paths. They still expose event order, structural coordinates and file
hashes. Review them before sharing. The raw recordings, plans and proofs
retain the original data.
