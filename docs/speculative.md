# Which state survives speculative verification?

After verifying a tree of candidates, a recurrent decoder can resume from
the state of the final **accepted** node. A request may accept a shorter
path than its neighbors or reject all candidates. Test the indices used
for the final copy before reusing that state.

## Check a recorded batch

Suppose the cache has shape `[2, 8, heads, dim, dstate]`. Both requests
verified four candidates in the tree used by the
[SGLang Mamba example](../examples/README.md#run-the-sglang-mamba-kernel).
The example below varies the accepted lengths to exercise the copy step.

```python
from triton_guard import check_speculative

batch = dict(
    capacity=8,
    parents=[[-1, 0, 0, 2], [-1, 0, 0, 2]],
    accepted=[[0, 2, 3], [0, 2]],
)
result = check_speculative(**batch, committed_slots=[3, 6])
print(result)
# WRONG_ROW  row 1, step 1, node 2  expected source slot 10, got 6
check_speculative(**batch, committed_slots=[3, 10]).require_ok()
```

Request 1 accepts two nodes, ending at candidate 2. Its expected slot is
`1 × 8 + 2 = 10`. Using the four live steps as the stride gives slot 6 in
request 0's spare capacity. Selecting the last verified node gives slot 11.
Using the accepted count minus one as the node ID gives slot 9. The check
flags all three mistakes.

## What to capture

Use one entry per request in the same batch order. All indices start at
zero. Record the copy's **actual source slot** independently of the
reference plan. Feeding the expected formula back into both sides can
hide the bug.

| Argument | Meaning |
| --- | --- |
| `parents[r][i]` | Parent of live node `i`. Use `-1` for a root that starts from the pre-draft state. Other parents must be earlier nodes. Multiple roots may share that initial state. |
| `accepted[r]` | Local candidate IDs in acceptance order from a root, with no padding. Use `[]` for full rejection. |
| `committed_slots[r]` | Flat source slot of the one copied candidate state. Use `-1` when the decoder skipped the copy. |
| `capacity` | Physical slots per cache row, including unused capacity. One slot holds a whole state. |
| `cache_rows[r]` | Optional physical row assigned to request `r`. Defaults to `r`. Assign distinct nonnegative rows. |

For a dense cache, divide a captured element offset from the cache origin
by the number of elements per state. Check divisibility first. Trim padded
parent and acceptance arrays to their respective live lengths. A spare
parent entry of `-1` would otherwise declare an extra root. A parent row
may be empty when the request had no candidates. Use CPU integer lists
for offline checks. Extracting a list from GPU tensors can synchronize
the device.

## Read the result

```sh
triton-guard speculative examples/speculative.jsonl
```

The [sample file](../examples/speculative.jsonl) includes two intentional
failures. Expect `ok`, `wrong_row`, `path`, `ok` in order and exit code 1.
The report gives the first failure in batch order. `step` indexes the
accepted path and `node` indexes the candidate list.

| Kind | Interpretation |
| --- | --- |
| `node` | An accepted ID falls outside the live candidates. |
| `path` | The tree expects a different parent from the predecessor in the path. The predecessor of the first step is `-1`. |
| `unexpected_copy` / `missing_copy` | The run copied a state after rejecting every candidate, or skipped a required copy. |
| `wrong_row` | The chosen slot lies outside the assigned physical row. |
| `padding` | The slot lies inside the row but beyond the live candidates. |
| `slot` | The copy chose a different live candidate in the same row. |

Malformed input types, impossible parent links, duplicate physical rows
and inconsistent batch sizes raise exceptions. The checker verifies path
continuity and one final source index per request. It assumes the supplied
row assignments fit the allocation. It cannot tell whether the model
should have accepted another valid path, whether a state is fresh, or
whether the kernel wrote the correct values into the selected slot.
Use `check_writes` with an independent reference to test the cache contents.
