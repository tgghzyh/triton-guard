# Replay speculative decoding changes

The command and sample ship in Triton Guard 3.2.0. The 3.1.0 wheel has
neither. Use Python 3.10 or later in a fresh virtual environment. The
example runs on a CPU. Run it from any working directory and choose a
new output filename.

```sh
python -m pip install triton-guard==3.2.0
triton-guard sample spec-decode --out draft-check.jsonl
triton-guard spec-decode draft-check.jsonl
```

To test a checkout instead, replace the install command with
`python -m pip install .` from its root.

Expect three records, four request instances, five compared tokens and
`"formal": false`. For formal replay, [install the verification tools](tools.md)
and run the same check with both verifiers required.

```sh
triton-guard spec-decode draft-check.jsonl --require-formal
```

For your own recording, keep sampling policy, inputs, RNG states and request
order fixed. Keep token IDs and scores local if they reveal sensitive input.
Save one JSON object per line. The command returns zero
on success. A bad input or a mismatch stops at the first failing record, counted
from one. Request and candidate indices within a record start at zero. For
example, changing the last allocation in the sample to `[1, 2]` produces
`record 3 request 0 allocation expected 2, observed 1`.

## Record types

**rejection** checks one request in one verification step. Read only the
`num_sampled` valid output slots. Give the verifier draft IDs without the
leading input token. A `-1` ends the usable prefix. Every returned token except
the last must be a proposed token at that position. The last can be a recovery,
a bonus or a deferred decision. A step with no drafts still emits one token.
Keep rows discarded by the scheduler out of the recording.

```python
from triton_guard import check_spec_decode

row = dict(
    kind="rejection", drafts=[5, 0, -1], reference=[5, 0, 11], observed=[5, 0, 11]
)
report = check_spec_decode([row], require_formal=True)
assert report.tokens == 3
```

**candidates** checks the ordered top-k list after merging vocabulary shards.
Supply the unpadded vocabulary size. Each entry is a pair of global token ID
and the signed int32 bit pattern of its FP32 score. Token IDs must be unique.
Use `scores.float().view(torch.int32).tolist()` after generation to preserve the
observed bits. The check distinguishes signed zero, permits negative infinity
and rejects NaN and positive infinity. A difference on tied candidates also
fails. Use this mode for exact implementation parity.

**budget** checks one scheduler allocation for a given total. Per request,
retain only the eligible survival scores as unsigned FP32 bit patterns,
omitting the padded tail. Use positive zero for zero scores. A request
with no capacity has an empty list. Scores must be nonnegative, at most one
and nonincreasing. The independent reference orders slots by score, breaking
ties by request index and then draft position. It checks every admitted count,
the global total and the cutoff. Keep the same request order on both sides.

## What the result establishes

Python reads the records, sorts scores, derives the prefix and builds integer
checks. Formal mode replays the distinct equalities and strict comparisons
with Rattle and AnTT, including the two slots on either side of a binding
budget. The JSON report counts input records, request instances, compared
tokens, and distinct obligations. Its `formal` flag reports whether both
checkers ran. The report does not prove trace completeness, GPU instruction
semantics, floating-point accuracy or distributional equivalence. A change in
adaptive scheduling can result in different input batches. Replay fixed inputs
before attributing a model-level difference to a kernel.
