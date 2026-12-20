# Check paged KV writes after scheduling

Two requests can safely reuse a cached prefix. When they begin writing
new tokens, a stale block table can send both writes to the same slot.
`check_paged_kv` checks the planned writes for one batch and one KV pool.
It needs integer metadata only, so you can replay a failing case on a laptop.

## A shared prefix and two appends

Each block holds four token slots. Both requests reuse physical block 2.
Request 0 appends two tokens in block 5. Request 1 has already cached one
more token in block 1 and appends three there.

| Request | Block table | Cached tokens | New positions | Correct slots |
| --- | --- | ---: | --- | --- |
| 0 | 2, 5, unused | 4 | 4, 5 | 20, 21 |
| 1 | 2, 1, unused | 5 | 5, 6, 7 | 5, 6, 7 |

```python
from triton_guard import check_paged_kv

batch = dict(
    block_table=[[2, 5, -1], [2, 1, -1]],
    lengths=[6, 8],
    prefix_lengths=[4, 5],
    block_size=4,
    num_blocks=6,
)
check_paged_kv(**batch, slot_mapping=[20, 21, 5, 6, 7]).require_ok()

# A stale mapping still points to block 3 for the second request.
result = check_paged_kv(**batch, slot_mapping=[20, 21, 13, 14, 15])
print(result)
# SLOT  row 1, token 5, slot_mapping[2]  expected slot 5, got 13
```

Run `triton-guard paged examples/paged.jsonl` from the checkout to try
[four cases](../examples/paged.jsonl). The command emits JSON Lines with
one passing case and three intentional failures. Its exit code is 1.

## Capture a vLLM-style packed batch

Use the block allocation that should be active at the time of the launch.
Capture the slots that the write kernel actually receives. Computing both
from the same stale source can hide a disagreement. The example below takes
one group of tensors ordered by the same request indices. The only padding
in the flattened mapping is at its end.

```python
def check_snapshot(table, seq_lens, query_lens, slots, block_size, num_blocks):
    # Metadata has one row per real request. Lengths include the append.
    ends = seq_lens.tolist()
    counts = query_lens.tolist()
    starts = [n - q for n, q in zip(ends, counts, strict=True)]
    return check_paged_kv(
        block_table=table.tolist(),
        lengths=ends,
        prefix_lengths=starts,
        block_size=block_size,
        num_blocks=num_blocks,
        slot_mapping=slots[: sum(counts)].tolist(),
    )
```

The snapshot converts tensors to host lists. This can synchronize CUDA.
Use it in tests or debugging. Keep every scheduled entry, including an
unexpected negative ID. Filtering by sign would hide bad writes and shift
later request boundaries.

## Input and report details

- `lengths` holds post-append token counts. `prefix_lengths` defaults to
  zeros for a full prefill. A row can have no new tokens. Its prefix still
  protects cached slots. Provide at least one row.
- Each row of `block_table` maps logical blocks to physical IDs starting
  at zero. Only the blocks covering `lengths[row]` are checked. Unused
  columns may contain arbitrary padding. Rows may have different widths.
- `slot_mapping` has one entry per new token, in request order and then
  increasing token position. For zero-based position `t`, the expected
  slot is `block_table[row][t // block_size] * block_size + t % block_size`.
- Dimensions must be positive integers for `block_size` and `num_blocks`.
  Bad types, inconsistent lengths and a wrong entry count raise exceptions.
  The CLI reports malformed input with exit code 2.

The checker validates the active block table in row order first. It then
checks each planned write in order. At one write the first matching
condition in the table below wins.

| Kind | Meaning |
| --- | --- |
| `missing_block` | The request needs a column absent from the table. |
| `invalid_block` | The physical ID is outside `[0, num_blocks)`. |
| `bounds` | The observed slot is outside `[0, block_size * num_blocks)`. |
| `prefix` | A cached token already occupies this slot, possibly in a later row. |
| `duplicate` | An earlier append targets the same slot. |
| `slot` | A different slot is required by the table. |
| `ok` | Every active block and planned write passed. |

`row`, `token` and `logical_block` identify the failing request, absolute
token position and table column. For bad blocks, `token` is the first
position in the block and `actual` gives its physical ID when available.
For write failures, `slot_index` indexes the flattened mapping and
`expected` and `actual` are slot numbers. A conflict also identifies
`other_row` and `other_token`. Use `result.as_dict()` for JSON or
`result.require_ok()` to fail a regression test.

## Scope

Each prefix occupies consecutive slots from offset zero in each block.
Keeping the longest such interval per physical block protects all prefixes
without expanding every cached token. Work and storage scale with the
number of rows, active table entries and newly scheduled tokens.

The check assumes a single append range per request and a common physical
slot numbering scheme. Reserve separate checks for independent KV pools.
Layouts that skip writes for sliding windows, distribute one sequence across
ranks or interleave requests require a different mapping. The checker
cannot verify token contents, block ownership by absent requests, scheduler
copy-on-write policy, or what a GPU kernel ultimately wrote.
