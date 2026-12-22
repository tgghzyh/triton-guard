# Check the final cache contents after a vLLM write

[This example](../examples/capture_vllm_scatter.py) calls
`vllm._custom_ops.reshape_and_cache_flash` directly on synthetic tensors.
It reads both cache arrays in full and locates each input word by its
unique bit pattern. Use this to check routing, padding, overwrites and
unchanged neighboring slots without patching vLLM.

## Run on an isolated GPU

Use a compatible CUDA build of PyTorch and vLLM with the compiled cache
operator. Run from a checkout with the [scatter model](scatter-model.md).
Expose only your allocated device via `CUDA_VISIBLE_DEVICES` before
running Python. The script uses logical device zero. It does not load
model weights or start an inference server.

```sh
triton-guard capture-vllm-scatter --dtype fp16 --out flash-fp16
triton-guard capture-vllm-scatter --dtype bf16 --out flash-bf16
```

Use fresh directories. Run BF16 only on supported devices. For each
completed capture keep all three files together.

| File | Contents |
| --- | --- |
| `plan.jsonl` | Fixed two-launch schedule written before the first GPU call |
| `trace.jsonl` | Input words, synchronized snapshots and inferred final locations |
| `capture.json` | Method, layout, precision, operator and software versions |

Replay on a CPU host with the [formal tools](../rattle/README.md). Set
`ANTT_BIN` and `RATTLE_BIN` to absolute paths. Repeat with
`run=flash-bf16` for that recording.

```sh
run=flash-fp16
triton-guard verify-trace "$run/trace.jsonl" --model scatter \
  --coverage "$run/plan.jsonl" --require-coverage --out "$run/proof" \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN"
```

Require `ok`, matching evidence and coverage, and passing AnTT and
Rattle checks. A completed capture alone says nothing about the verdict.
The proof binds the trace and plan. The sidecar records provenance and
is outside the formal checks.

## What the addresses mean

K and V each have contiguous shape `[2, 4, 1, 64]` in block, slot, head
and channel order. The operator receives `auto` cache precision and
separate unit scales. Within each logical slot, words 0–31 hold K and
32–63 hold V. Each unsigned word packs consecutive channels, with the
first channel in the low 16 bits. Logical addresses index this merged
view of the two arrays.

The first launch targets slots `[7, 0, -1]`. The third token is padding.
The second launch targets `[4, 7]`, so it overwrites slot 7 while keeping
slot 0. The initial pool and every input token, including padding, have
distinct finite markers. FP16 and BF16 use disjoint ranges. A clean run
checks 1,024 cache words across two readbacks and 320 source words. The
small pool keeps the complete history within the replay budget.

The observer searches the final pool without using the expected slots.
A marker seen once gives its observed address. A missing marker gives
`-1`. A duplicate final word, repeated source marker or current marker
already in the initial snapshot makes inference ambiguous. The script
stops, keeps the observations in `rejected.json` and emits no
`trace.jsonl`.

| Observation | Interpretation for this capture |
| --- | --- |
| `wrong_address` | The intact marker ended up at a different word, possibly in the other cache array |
| `missing_write` | The marker did not survive intact. It could have been skipped, corrupted or overwritten |
| `unexpected_write` | A padding marker survived in the final pool |
| `untouched_changed` | A word outside the expected destinations changed |
| `state_mismatch` | Consecutive snapshots disagree between calls |

The evidence describes final effects. It cannot count individual stores
or detect transient writes, restored values, writes beyond the captured
pool or races that leave the same bits. It assumes faithful readback
and isolated execution. A passing replay does not establish kernel
correctness for other inputs, layouts or executions. For a diagnostic
kernel that reports store addresses directly, use the
[instrumented Triton example](scatter-model.md#capture-an-instrumented-kernel).
