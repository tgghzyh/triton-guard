# Follow a KV prefix across batches

A single batch can map every token correctly while reading a prefix
that another request has overwritten. Use `continuity` with a consecutive
[batch recording](vllm.md) from one pool. This check is opt-in because it
assumes requests only append tokens and retain their existing pages.
`replay` and `inspect` still check each batch independently.

## Try it without a GPU

Install from this checkout with `python -m pip install .`. At the repository
root, run both checks on the same [synthetic trace](../examples/prefix-overwrite.jsonl).

```sh
triton-guard replay examples/prefix-overwrite.jsonl
triton-guard continuity examples/prefix-overwrite.jsonl
```

Replay passes. The second command exits 1 with this finding.

```text
PREFIX_OVERWRITE  step 2  request r0  cached slot 8 from step 0 targeted by r1 at step 1
```

| Step | Observed append | What the checker can conclude |
| --- | --- | --- |
| 0 | `r0` writes slots 8 and 9 on page 2 | The next append should start at position 2. |
| 1 | `r1` writes slot 8 while `r0` is absent | Reuse can be legal if `r0` has finished. Record the possible conflict. |
| 2 | `r0` resumes on page 2 and writes slot 10 | Its cached prefix includes the slot targeted by `r1`. |

To model a fix in a **copy** of the example, give `r1` page 3 and slot
12 at step 1. Both checks then pass. For a real fix, collect another trace
from the worker and check it again.

## Read the result

Check a real recording or try a different failure where rows change order.

```sh
triton-guard continuity docs/results/vllm-boundary/capture-0.jsonl --json
triton-guard continuity examples/page-changed.jsonl --json
```

The first recording passes. In the second, `r0` moves from row 0 to row 1.
Its first logical block changes from physical page 2 to page 5. The
finding identifies `previous_step` 4 and `step` 5. Row numbers can change
freely. Keep each alias unique for the lifetime of a recording.

| Finding | Interpretation |
| --- | --- |
| Batch finding | The existing [batch check](vllm.md) found a disagreement within one step. |
| `prefix_length` | The next observed prefix differs from that alias's previous final length. |
| `page_changed` | A previously used logical block maps to a different physical page. |
| `prefix_overwrite` | Another alias targeted a cached slot and the original alias returned expecting it. Look at `other_request`, `write_step` and `slot`. |
| `incomplete` | A step was skipped, or the pool's block size or block count changed. |

The first step can be nonzero. An alias may first appear with a cached
prefix, pause while others advance and return later. Its `previous_step`
is its own last observation. A gap in the entire stream breaks coverage.
A duplicate or decreasing step, malformed record or unreadable file is
an input error. The checker parses the tail even after finding a conflict.

Exit 0 means the observations agree. Exit 1 reports a disagreement.
Exit 2 indicates invalid or incomplete evidence. Use `--json` to read
the first diagnostic and a `summary` over all records. The summary counts
batches (`records`), distinct aliases (`requests`), request appearances
(`rows`) and planned writes (`slots`). It also includes peak batch sizes
and pool geometry. `min_request_batches` is the smallest number of batches
with a nonempty append for any one alias. `first_prefix_lengths` and
`final_lengths` are sorted independently. Their array indices do not
identify requests.

`shared_cached_pages` counts the longest common leading sequence of
physical pages in all aliases' first observed tables. Each table contributes
only full pages of its initial cached prefix. The count is zero for one
alias. Matching page numbers alone cannot establish a cache hit or prove
that the requests used the pages simultaneously.

## Share a regression

```sh
triton-guard minimize examples/prefix-overwrite.jsonl --continuity --out resumed
triton-guard verify resumed
```

Use a fresh output directory. Omitting the input path with `--continuity`
selects this same built-in example from the wheel. The reducer keeps the
observations needed to reproduce the first diagnostic, including intervening
steps. For a bundle from another person, use `verify` to read the data
without running the included Python file. See [reproducer format](reproduce.md).

In Python, pass an iterable of batch dictionaries to
`triton_guard.check_continuity(events)` and inspect `result.as_dict()`.
For a report and all its captures, use [audit-run](vllm-runs.md).

## Scope

Use a complete recording with stable page assignments. Copy-on-write,
relocation, preemption with recomputation, rollback and alias reuse may
legitimately violate this contract. Use [lifetime events](lifetime.md)
when you have allocation and completion evidence, or [rollback events](rollback.md)
for speculative state. These checks observe planned addresses. To establish
what the kernel actually stored, compare buffers or model results separately.
