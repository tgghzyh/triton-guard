# Audit a vLLM generation run

Did the recorder follow a request when its batch row changed? Did the
request keep its old KV page when it needed another one? The two
archives below contain enough metadata to check both questions on a CPU.

## Audit the archives

Install Triton Guard 1.1 or later on Python 3.10+. The wheel includes
both archives. From any directory, try

```sh
triton-guard audit-run --example boundary
triton-guard audit-run --example short --json
```

To inspect the files themselves, run these commands at the repository root.

```sh
python -m pip install .
triton-guard audit-run docs/results/vllm-boundary
triton-guard audit-run docs/results/vllm-short --json
```

Each directory contains a `results.json` report and ten numbered
`capture-*.jsonl` files. Keep the files together and preserve line
endings. The audit checks every batch and its continuity across steps,
compares request, batch, slot and byte counts with the report, and
recomputes the median paired overhead. The paired driver uses ordinary
autoregressive decoding. With a fixed output length, each request must
have at least one nonempty append per generated token. This catches
missing decode steps even if every alias appeared during prefill.
Exit code 0 means the checks
passed, 1 indicates a disagreement and 2 indicates incomplete or invalid
input. The [CI action](ci.md) accepts the same directory as `audit-run`.

### Follow one request

```sh
triton-guard continuity docs/results/vllm-boundary/capture-0.jsonl --json
```

In the [first capture](results/vllm-boundary/capture-0.jsonl), request
`r0` moves from the first row at step 0 to the fourth row at step 1.
Its first token occupies slot 256 on page 4. The next batch resumes at
position 1, retains page 4 and adds page 3. Position 63 uses slot
`4 × 64 + 63 = 319`. Position 64 uses slot `3 × 64 + 0 = 192`.
The slot number decreases even though the request advanced correctly.

The complete trace covers 14 batches, four requests and 316 planned
writes. Inputs contribute `63 + 64 + 65 + 80 = 272` writes. Each request
generates 12 tokens, of which 11 become inputs to a later step. That
adds 44 writes. Across the ten captures, all 40 requests used a second
page and 20 had their prompt processed over multiple steps.

## What ran on the GPU

The measurements used **Triton Guard 1.0.0** with Qwen3-0.6B on one
NVIDIA A10. The [original driver](https://github.com/tgghzyh/triton-guard/blob/v1.0.0/examples/vllm_generate.py)
used four short text prompts. A second run replaced only the prompts
with fixed token IDs. For zero-based request `i` and position `t`, the
input ID was `1000 + 100 × i + t`.

| Workload and report | Input lengths | Baseline median | Capture median | Median paired overhead | Captured batches | Planned writes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Short](results/vllm-short/results.json) | 8, 9, 12, 16 | 230.26 ms | 235.32 ms | 2.27% | 120 | 890 |
| [Boundary](results/vllm-boundary/results.json) | 63, 64, 65, 80 | 259.92 ms | 264.91 ms | 2.00% | 140 | 3,160 |

Each workload used one untimed reference call followed by ten pairs of
calls, alternating which mode ran first. All 20 timed calls per workload
matched their reference across all 48 output tokens. The driver compared
token IDs in memory. The archives retain its verdict and omit the tokens,
so offline auditing cannot independently repeat that comparison.

For each pair, compute `100 × (capture_ms / baseline_ms − 1)`, then take
the median of those ten percentages. The times cover a whole generation
call and CUDA synchronization. Capture also includes copying metadata,
checking slots and writing JSONL. Loading the weights, initial compilation
and offline replay are outside the timed calls. The peak reported by
PyTorch was 1,232.32 MiB for each workload, including model allocations.
This measurement cannot isolate the recorder's memory cost. Server
throughput and per-token delivery times require separate experiments.
See the [latency profiler](vllm-profile.md) for local engine measurements.

The recorded environment used Python 3.13.13, vLLM
`0.35.0rc1.dev861+gcf8d44537`, PyTorch `2.14.0+cu130`, Triton 3.8.0,
Transformers 5.27.1 and NVIDIA driver 580.178.04. The engine converted
BF16 weights to FP16 and ran eagerly in one process. It used a 64 MiB
KV pool with 64-token pages, a 128-token context limit, at most four
active sequences, a 128-token batch budget and no prefix caching.
Sampling used temperature 0, seed 7 and 12 output tokens with EOS ignored.

## Run the current driver

The [current driver](../examples/vllm_generate.py) exposes the two input
sets as `short` and `boundary`. Use a compatible [vLLM environment](vllm.md#supported-inputs)
with Triton Guard installed from this checkout. Set `MODEL_DIR` to the
local Qwen3-0.6B directory, select one idle GPU and choose new output
directories. These commands run fresh experiments with the 1.1 driver.
The table above remains a 1.0.0 baseline.

```sh
export CUDA_VISIBLE_DEVICES=0
python examples/vllm_generate.py "$MODEL_DIR" --case short --pairs 10 --block-size 64 --out run-short
python examples/vllm_generate.py "$MODEL_DIR" --case boundary --pairs 10 --block-size 64 --out run-boundary
triton-guard audit-run run-short
triton-guard audit-run run-boundary
```

The new report includes engine and sampling options, a SHA-256 digest
for each capture, initial prefix lengths, shared cached page counts and
peak active rows. The audit checks the recorded digests, coverage and
engine limits when available. Both archives predate per-file digests, so their
`hashes_checked` value is zero. A successful audit cannot prove that
the scheduler assigned the right pages or that kernels wrote the
expected values. See [capture limits](vllm.md#supported-inputs).

### Additional experiments

The development branch ran each variant below with Qwen3-0.6B on
an A10 and an RTX 3080. Each device recorded five alternating
baseline/capture pairs per variant. The table gives totals **per device**.

| Variant | Pairs | Captured requests | Batch records | Slot updates |
| --- | ---: | ---: | ---: | ---: |
| Mixed lengths | 5 | 40 | 130 | 2,650 |
| Primed shared prefix, block size 64 | 5 | 20 | 60 | 410 |
| Short inputs in BF16 | 5 | 20 | 60 | 445 |
| Boundary inputs, block size 32 | 5 | 20 | 70 | 1,580 |

All 40 pairs matched their corresponding uninstrumented token sequences,
covering 2,400 generated token positions across 200 requests. The eight
archives passed `audit-run`. All 40 traces passed Rattle and AnTT prefix
replay. These runs validate capture continuity without an independent
scheduler plan. They cannot rule out an event missed by both views.
Use the [worker capture](results/verification-3.md#check-the-worker-against-the-scheduler)
when scheduler coverage matters.

To repeat the measurements, run the variants separately on compatible
hardware and attention backends.

```sh
python examples/vllm_generate.py "$MODEL_DIR" --case mixed --out run-mixed
python examples/vllm_generate.py "$MODEL_DIR" --case prefix --block-size 64 --out run-prefix
python examples/vllm_generate.py "$MODEL_DIR" --case short --dtype bfloat16 --out run-bf16
python examples/vllm_generate.py "$MODEL_DIR" --case boundary --block-size 32 --out run-page32
for run in run-mixed run-prefix run-bf16 run-page32; do
    triton-guard audit-run "$run" || exit 1
done
```

- `mixed` submits eight requests of lengths 8, 31, 64, 111, 7, 63, 65 and
  93 to an engine capped at four active sequences. Check that all eight
  aliases appear across the capture.
- `prefix` primes the cache before warm-up. The four requests share the
  first 64 input tokens. Their first observed page tables must agree on
  enough fully cached pages to cover at least 64 tokens.
- `--dtype` selects `float16` or `bfloat16`. Omitting `--block-size`
  lets vLLM select its default. Explicit choices are 16, 32 and 64.
  The boundary input lengths stay fixed across page sizes.
