# Replay GPU cache writes on a CPU

The [manifest](manifest.json) lists four CUDA recordings with synthetic
inputs. Each directory contains the original trace and a separate schedule
written before launch. Paths are relative to the manifest. The SHA-256
digests cover the raw files, including their line endings.

| Recording | GPU | Launches | First finding |
| --- | --- | ---: | --- |
| `triton-6-ok` | GeForce RTX 3080 | 3 | `ok` |
| `triton-6-wrong-address` | GeForce RTX 3080 | 3 | `wrong_address` at step 1 |
| `vllm-fp16` | A10 | 2 | `ok` |
| `vllm-bf16` | GeForce RTX 3080 | 2 | `ok` |

From the repository root, use Python 3.10+ and set `ANTT_BIN` and
`RATTLE_BIN` to absolute paths to the [formal tools](../../../rattle/README.md)
built for this checkout. Replay needs neither CUDA nor the capture frameworks.

```sh
(
  set -eu
  export PYTHONPATH="$PWD/src"
  replay() {
    d="docs/results/scatter-gpu/$1"
    python3 -m triton_guard verify-trace "$d/trace.jsonl" --model scatter \
      --coverage "$d/plan.jsonl" --require-coverage --expect "$2" \
      --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --json
  }
  replay triton-6-ok ok
  replay triton-6-wrong-address wrong_address
  replay vllm-fp16 ok
  replay vllm-bf16 ok
)
```

All four commands should exit zero with `full_check` true. The second
succeeds when the checker detects the planted fault. At step 1, token 0,
lane 0 should write word 24 (slot 4 × width 6). It writes word 60 instead.
Both addresses are in bounds.

The [Triton kernel](../../../examples/capture_scatter.py) recorded store
addresses directly using Triton 3.8.0. The [vLLM captures](../../vllm-scatter-capture.md)
used `reshape_and_cache_flash` with one 64-channel head in NHD layout.
They locate unique markers in final snapshots, so transient writes that
leave the same bits are invisible. See each `capture.json` for the exact
vLLM build. All four runs used PyTorch `2.14.0+cu130`.
