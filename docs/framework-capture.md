# Capture a framework history and verify it on exit

Both adapters are opt-in, single-caller debugging aids. They copy metadata
to the host and may synchronize the device. Use a fresh output directory
on a trusted worker. No model weights, prompts, token IDs or raw request
names go into the recordings. The files still disclose pool structure,
sequence lengths, timing order and draft selections.

A normal exit writes `trace.jsonl`, exports `proof/`, then checks it
against the recording. Use `session.report.ok` for the requested outcome
and `session.report.full_check` for the two external tools. By default
the adapters run Python reconstruction only. Add `require_formal=True`
to select the installed tool pair or pass both absolute paths as
`antt=...` and `rattle=...`. A missing tool, an unexpected finding, or
an incomplete capture raises an exception. A failed callback invalidates
the session even if the surrounding framework catches that error. Discard
partial output after an exception, even when files were already written.

## vLLM v1 in-process generation

Use the same setup as [the vLLM recorder](vllm.md). Disable engine
multiprocessing before importing vLLM, select one visible GPU, and use
eager single-device full attention. Capture at least two scheduled
appends to the same request. A single batch cannot establish continuity.

```python
from triton_guard.capture import capture_vllm_history

with capture_vllm_history(llm, "generation") as session:
    outputs = llm.generate(prompts, params)
print(session.report)
```

The instance hooks take request starts from
`SchedulerOutput.scheduled_new_reqs` and `scheduled_cached_reqs`,
then add `num_scheduled_tokens`. They use the CPU `BatchReqState.req_ids`
order before `prepare_inputs`. The resulting `scheduler.jsonl` is
independent of the gathered GPU table and slots. Each nonempty
`execute_model` must produce exactly one matching `prepare_attn`
observation using the same batch object returned by `prepare_inputs`.
Zero-token maintenance steps contribute no append.
The existing worker recorder checks active state indices, positions,
page tables and slots. An explicit `coverage=path` selects a separate
plan for replay while retaining the online CPU comparison.

An omitted execution before the worker callback also disappears from
its CPU plan. Supply a trusted external schedule to check for that
case. Use ordinary autoregressive decoding. Draft budgets, legitimate
page relocation, preemption, dummy batches, graph replay and distributed
workers are outside this adapter's assumptions. The trace describes
prepared slots. It cannot confirm which bytes the device stored.

Run a greedy baseline and compare its 32 output token IDs against an
instrumented run. The optional boundary case uses longer token prompts.

```sh
python examples/capture_vllm_history.py "$MODEL_DIR" --out generation --case short
triton-guard check-proof generation/proof --against generation/trace.jsonl \
  --model prefix --coverage generation/scheduler.jsonl --require-coverage
```

## SGLang Mamba verification and EAGLE completion

The [pinned Mamba fixture](../examples/README.md#run-the-sglang-mamba-kernel)
uses `selective_state_update` from revision
`c0bdbb306b2c60557e2516b0d419eb293544a494`. This adapter forwards calls
at the worker sites you instrument. It does not patch SGLang modules.
Use one context per layer and per state/cache pair on one stream.

```python
from triton_guard.capture import capture_sglang

with capture_sglang(selective_state_update, "draft", coverage=plan) as session:
    session.verify(
        *args, **kwargs, step=step, request_ids=request_ids, generations=tags
    )
    session.resolve_eagle(accept_lens, accept_index)
    session.scatter(
        fused_mamba_state_scatter_with_mask,
        dst,
        src,
        dst_indices_raw,
        step_indices_raw,
        src_indices_raw,
        layer=layer,
    )
print(session.report)
```

- Use the same positional and keyword arguments as the verify kernel.
  Pass `disable_state_update=True`, explicit contiguous
  `state_batch_indices`, a contiguous 4D `state` and a contiguous 5D
  `intermediate_states_buffer`. Keep both pools on one device, with
  stable, disjoint byte ranges. Expanded or strided views and storage
  of unknown extent are rejected. The same checks apply to stacked
  layers passed to scatter.
  The 4D input's time dimension gives the live count. The cache's second
  dimension gives capacity. The kernel's `pad_slot_id` is honored.
  Keep aligned request IDs and producer tags for the original batch
  including padded rows. Use unique IDs for active rows, distinct live
  state destinations and strictly increasing tags on physical row reuse.
- Pass EAGLE lengths **including** the bonus and a matrix of flattened
  positions with −1 padding. For input row i the base is i times the
  live count. For another sampler, call `session.resolve(i, path)`
  once per active input row with unpadded local candidate indices.
  Empty acceptance closes that row.
- Use the five-argument scatter interface with destination and source
  tensors that contain the same verified layer views. Omitting source
  indices selects physical batch rows in order. For simple copies use
  `session.copy_(i, node)` in place of the actual copy. To keep a source
  across rounds call `saved = session.snapshot(i, node)` at production
  and later `session.copy_(i, saved)`. Both copy methods execute the
  operation, so do not repeat it outside the adapter. The source slot
  and producer generation follow the selected source.
- Complete every active row before the next verify. ReplaySSM,
  speculative graph capture, additional tracking copies, shifted
  pipeline batches and changes outside the observed callbacks are
  unsupported. The producer tags are supplied by the scheduler.
  An independent plan helps detect omitted calls and unexpected paths.

Try the [two-source experiment](../examples/capture_sglang_history.py)
with the [pinned source and Python dependencies](../examples/README.md#run-the-sglang-mamba-kernel),
including `packaging`. The script uses real verify and decode
kernels with controlled acceptance. It checks that the continuation
is 20 for the deliberately stale snapshot and 52 for the fresh one.
Use `--device cuda` on an available device. Add `--fused-scatter`
only with an installed SGLang package exposing the five-argument CUDA
scatter. The default uses PyTorch copies.

```sh
python examples/capture_sglang_history.py "$sources" --device cpu --out rounds
triton-guard check-proof rounds/source-7/proof --against rounds/source-7/trace.jsonl \
  --model speculation --coverage examples/plans/sglang.jsonl --require-coverage \
  --expect stale_source
triton-guard check-proof rounds/source-8/proof --against rounds/source-8/trace.jsonl \
  --model speculation --coverage examples/plans/sglang.jsonl --require-coverage
```

Both experiments also accept `--require-formal` or the explicit pair
`--antt "$ANTT_BIN" --rattle "$RATTLE_BIN"`. See the
[proof scope](trace-proofs.md#what-is-proved) for what the external
checkers establish about the captured history.
