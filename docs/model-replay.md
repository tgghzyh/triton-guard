# Does a wrong slot change the next token?

A cache address can be valid and still point at somebody else's data.
This experiment compares three observations of the same event. Was the
planned write legal? Did the retrieved KV vectors change? Did the next
greedy token change?

## Try the recorded case

```sh
triton-guard inspect examples/model-middle.jsonl
```

The [trace](../examples/model-middle.jsonl) contains two requests with 17
tokens each. In the first request, token 8 should go to slot 40 but
the test scatters it to slot 88. Both are within a 96-slot pool.
Inspection returns 1 for the injected error. To send someone just the
relevant row, run

```sh
triton-guard minimize examples/model-middle.jsonl --out middle
triton-guard verify middle
```

## Method

The [driver](../examples/model_replay.py) loads local pretrained weights,
uses FP32 eager attention and runs one prefill. It takes the last-position
argmax as a fixed next input. It then performs these steps for each plan.

1. Interleave 16-token pages across requests. Keep block zero reserved
   and one free page. The reference uses tensor indexing. In the second
   run the [vLLM path](../examples/vllm_slots.py) reverses the stored
   request order, gathers it back, checks padding and computes slots.
   Both tables and every slot must agree with the reference before any
   fault is injected.
2. Use the correct plan, redirect one token of request 0 to the free
   page, or rotate all rows. A single error is either at position
   `length // 2` (middle) or `length - 1` (last). All addresses remain
   in bounds. Every write still has a distinct destination.
3. Check the plan with `TraceWriter`, then deliberately execute it in
   an isolated zeroed tensor. For each layer, scatter keys and values
   separately by slot. Gather complete pages in table order and crop
   their final padding. Compare the resulting vectors against the
   original cache with `check_writes`. A mismatch counts once per layer,
   K or V tensor, request and token.
4. Rebuild a Transformers dynamic cache and feed the fixed next input.
   Compare logits and argmax against a continuation using the original
   untouched cache. Require exact logits for the clean case and for all
   other requests in both single-write tests.

Batch sizes 2 and 4 cross lengths 15, 16, 17 and 33. Each model and
planner sees eight batches and 24 request rows **per condition**. The
same prompts recur across lengths. These are controlled comparisons,
not independent samples from a production workload.

## Observations

| Model | Plan | Batches flagged / 8 | Greedy tokens changed / 24 | Range of maximum absolute logit changes |
| --- | --- | ---: | ---: | ---: |
| SmolLM2 | Clean | 0 | 0 | 0 |
| SmolLM2 | Middle | 8 | 0 | 0.31–1.05 |
| SmolLM2 | Last | 8 | 8 | 8.98–10.31 |
| SmolLM2 | Rotated | 8 | 24 | 25.93–31.49 |
| Pythia | Clean | 0 | 0 | 0 |
| Pythia | Middle | 8 | 8 | 36.11–41.26 |
| Pythia | Last | 8 | 8 | 21.55–51.82 |
| Pythia | Rotated | 8 | 24 | 14.42–17.12 |

All 64 pairs of JSONL traces matched byte for byte across planners.
The raw per-case outputs also matched. See [SmolLM2 reference](results/smollm2-cpu.json),
[SmolLM2 vLLM kernels](results/smollm2-vllm-cpu.json),
[Pythia reference](results/pythia-cpu.json) and
[Pythia vLLM kernels](results/pythia-vllm-cpu.json).

The test harness controls the block assignment, scatter and fault.
Transformers runs model inference. The two unmodified vLLM kernels run
in Triton's CPU interpreter. No upstream defect, full serving run,
accuracy rate or GPU throughput measurement follows from this experiment.

## Reproduce with pretrained weights

Recorded on Windows, Python 3.12.10, CPU PyTorch 2.9.1, Transformers 5.22.2
and, for the kernel path, triton-windows 3.9.0.post30. The reference needs
only PyTorch and Transformers in addition to this checkout. Use a fresh
output directory for each model and planner.

- [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) has 30 layers. Weights SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`.
- [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42) has six layers. Weights SHA-256 `ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15`.

The following Bash example uses the Hugging Face CLI for the download.
The model driver itself loads local files only.

```sh
python -m pip install .
python -m pip install torch==2.9.1 transformers==5.22.2
hf download HuggingFaceTB/SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --include '*.json' 'model.safetensors' --local-dir models/smol
hf download EleutherAI/pythia-70m --revision a39f36b100fe8a5377810d56c3f4789b9c53ac42 --include '*.json' 'model.safetensors' --local-dir models/pythia
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python examples/model_replay.py models/smol --out smol-reference
python examples/model_replay.py models/pythia --out pythia-reference
```

For the second run install a compatible Triton interpreter. Inspect the
[pinned block kernels](https://github.com/vllm-project/vllm/blob/96ffb1458167c439633d63d7b8b1f4cb39029997/vllm/v1/worker/gpu/block_table.py)
and [pointer helper](https://github.com/vllm-project/vllm/blob/96ffb1458167c439633d63d7b8b1f4cb39029997/vllm/v1/worker/gpu/buffer_utils.py).
The driver checks file digests and compiles just these three definitions.

```sh
work=$(mktemp -d)
rev=96ffb1458167c439633d63d7b8b1f4cb39029997
for f in block_table.py buffer_utils.py; do
  curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/$rev/vllm/v1/worker/gpu/$f" -o "$work/$f"
done
TRITON_INTERPRET=1 python examples/model_replay.py models/smol --vllm-source "$work" --out smol-kernels
TRITON_INTERPRET=1 python examples/model_replay.py models/pythia --vllm-source "$work" --out pythia-kernels
```

FP32 scores can vary with a different backend or library version. Inspect
the control first. The saved reports contain scores and counts, never the
KV values, generated text or prompt tokens. For a separate end-to-end
worker test, use the [vLLM generation driver](vllm.md#measure-a-local-engine).
