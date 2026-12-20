# Verify KV page ownership and copy-on-write

A correct allocation sequence can still lose a cached prefix. In the
[passing trace](../examples/ownership-model.jsonl), `r0` and `r1` share
block 5. When `r1` needs to write, it copies two words to a private block.
The [faulty trace](../examples/ownership-model-fault.jsonl) changes just
the second copied word from 42 to 0. All block IDs, reference counts and
generation tags agree in both recordings.

## Check both recordings

From the repository root, install this checkout with `python -m pip install .`.
Use a fresh output directory for each example.

```sh
triton-guard prove examples/ownership-model.jsonl --model ownership --out cow
triton-guard check-proof cow --against examples/ownership-model.jsonl

triton-guard prove examples/ownership-model-fault.jsonl --model ownership --out broken
triton-guard check-proof broken --against examples/ownership-model-fault.jsonl --expect copy_mismatch
```

The first observation sequence yields `ok`. The second yields
`copy_mismatch` at step 2, block 2, word 1. Checking evidence for this
failure confirms the observation. Test the fix with a fresh recording.
The commands above use Python. Formal verification also requires
[AnTT and the compiled Rattle driver](../rattle/README.md).

## Observe a real buffer

With PyTorch installed, read the retained and copied words back from
two tensors in the same physical pool. This controlled test performs a
complete copy and a short copy. It saves the records and certificates
in separate files. For a CUDA run, use `--device cuda` on an idle device.

```sh
python examples/observe_cow.py --device cpu --out observed \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
```

## Record a detach

Start with the [page lifetime events](lifetime.md#event-contract) from one
physical pool. Keep the planned write's original generation until the
write actually completes. Use unsigned 32-bit integers for steps, block
IDs, generations and words. Supply stable pseudonyms such as `r0`.
File order breaks ties between events at the same step.

Add four fields to every `detach`. The [example](../examples/ownership-model.jsonl)
uses the following observations.

| Field | Example | Capture point |
| --- | --- | --- |
| `words` | 2 | Number of words in the protected prefix, known before the copy |
| `before` | [41, 42] | Source immediately before the copy |
| `retained` | [41, 42] | Same source after the copy completes |
| `copied` | [41, 42] | Destination after the copy and before the first private write |

For a small synchronized test, record a known pattern of unsigned 32-bit
words. Observe both pages at the stated points. Preserve the original
bits and order. When starting with `LifetimeTrace`, enrich a copy of the
events in the harness.

```python
from triton_guard import LifetimeTrace

trace = LifetimeTrace()
trace.allocate(0, "owner", 5)
trace.share(1, "reader", 5)
trace.detach(2, "reader", 5, 2)
events = trace.events
events[-1].update(words=2, before=[41, 42], retained=[41, 42], copied=[41, 42])
```

These constants illustrate the format. A real test must obtain the three
vectors independently. Use synthetic markers in public reports. Raw KV
contents may reveal sensitive inputs. The original `lifetime` command
accepts the metadata format without these four additional fields.

## Follow the decisions

| Rattle function | Checked condition |
| --- | --- |
| `reference_valid` | There are live holders, the tag is current and the request is absent for a share or present for a read, release or detach. |
| `write_permitted` | The producer tag is current. The writer holds the sole reference and this generation has never been shared. |
| `page_reusable` | All previous references have been released and the new generation equals the previous one plus one. Widening the addition rules out wraparound. |
| `cow_cell` | The blocks differ. The retained and copied words both equal the original word. |

In the passing trace, block 2 had generation 7 before its last holder
released it. The detach gives `r1` generation 8 of block 2. The source
generation stays read-only for `r0` after `r1` leaves. A later copy from
either block must agree with its previous snapshot until an observed
legal write or reallocation starts a new baseline. A changed source yields
`source_changed`. A write to a frozen page yields `shared_write`.

The first allocation of each block establishes its generation. A trace
with only initial allocations, an explicit gap, missing source history,
a skipped generation or an incomplete snapshot yields `incomplete`.
All three vectors must cover exactly the positive declared word count.
Keep the extent fixed between snapshots until a write or reallocation.
Reusing a live target yields `busy`. A detach to the same block is
malformed. The checker validates the input shape even after a violation.

## Scope

[Rattle](../rattle/src/lib.rt) specifies the individual decisions.
AnTT checks the numeric equalities and inequalities for the supplied
observations. The [Python model](../src/triton_guard/ownership_model.py)
tracks page holders, matches aliases and associates snapshots with events.
These state updates, the completeness of the recording, the declared
copy extent and the order of device operations remain assumptions.
Unobserved writes and bytes outside the recorded prefix are out of scope.
