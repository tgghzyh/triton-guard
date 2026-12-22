# Compare a local environment with recorded runs

Use this read-only check before scheduling a capture. It reads Python
distribution metadata, the OS and the syntax of `CUDA_VISIBLE_DEVICES`.
It does not import the engines, enumerate GPUs, inspect GPU processes,
test drivers or connect to a service.

```sh
triton-guard compatibility
triton-guard compatibility --json
triton-guard compatibility --require vllm --json
```

The first two commands return 0 when they can produce a report, even on
a CPU-only laptop. The last command is a conservative filter for
reproducing a particular GPU experiment. It returns 0 only when all
recorded package versions match the selected profile, the host is Linux,
and the selection names the expected number of devices. A mismatch
returns 1. Check `profiles.vllm.blockers` in the JSON. A passing filter
does not establish GPU availability, correctness or runtime compatibility.

## Recorded workloads

The [3.1 verification record](results/extended.md) covers NVIDIA
A10 and GeForce RTX 3080 GPUs on Linux. CUDA 13.0 here describes the
recorded PyTorch build. The command does not infer the installed driver
or local CUDA toolkit from that string.

| Profile for `--require` | Recorded versions | Scope |
| --- | --- | --- |
| `triton` | PyTorch `2.14.0+cu130`, Triton `3.8.0` | [Cache scatter](scatter-model.md) with widths 2, 6, 8 and 16 |
| `vllm` | Same pair plus vLLM `0.35.0rc1.dev861+gcf8d44537` | [FP16 and BF16 readback](vllm-scatter-capture.md) and Qwen3-0.6B worker histories |
| `sglang` | Same PyTorch and Triton pair. Exact installed SGLang revision unconfirmed | [HTTP probe](sglang-service.md) with 1,024 and 64 usable slots |
| `multinode` | PyTorch `2.14.0+cu130` | [Two-host NCCL SUM](multinode.md) over sockets with 1, 3 or 6 ranks per host |
| `numerics` | Separate environments | [Replay the three GPU captures](numerics.md) on a CPU. The combined profile always directs you to individual checks. |
| `numerics-hf` | PyTorch `2.14.0+cu130`, Transformers `5.27.1` | FP32 full-prefix Qwen3 recomputation on A10 and RTX 3080 |
| `numerics-vllm` | Same as the reference plus vLLM `0.35.0rc1.dev861+gcf8d44537` | Selected-token FP16 log probabilities on A10 and RTX 3080 |
| `numerics-sglang` | PyTorch `2.14.0+cu130`, Transformers `5.22.2`, SGLang `0.5.23` | Selected-token FP16 log probabilities on A10 and RTX 3080. Verify the source revision separately. |
| `distributed-kv` | PyTorch `2.14.0+cu130` | [Two-host KV readback](distributed-kv.md) with NCCL on GPU and Gloo on CPU |

For the vLLM build, compare the full version including the source suffix
in [the capture metadata](results/scatter-gpu/vllm-bf16/capture.json).
An editable checkout can change after installation. A source directory
on `PYTHONPATH` can shadow package metadata. A matching version therefore
does not prove that a particular source tree, extension or operator
will load. The SGLang adapter's source target does not uniquely identify
an installed service build. The `sglang` and `numerics-sglang` profiles keep the
source check open even if distribution versions match. The `numerics`
profile gives separate commands because the two engines used different
Transformers versions.

## Read a result

- `recorded_versions_match` means the exact distribution labels match.
  Check the remaining blockers, then run a small fresh capture on a
  device assigned to you.
- `missing_metadata` lists the distributions that could not be
  identified. Check the active Python environment. An importable source
  checkout may have no corresponding distribution. The per-package
  record distinguishes absent and unreadable metadata.
- `unrecorded_combination` lists differing packages in `different`.
  Retain the new capture and versions separately for comparison.
- `source_unverified` means a source revision was not established or a
  selected distribution is editable.
- `separate_environments` means that checking all packages in one
  interpreter cannot reproduce the recorded setup. Use the individual
  per-engine profiles.

An unset device mask leaves the count unknown. An empty mask or `-1`
hides all GPUs. Invalid or repeated selectors are ambiguous. The filter
expects one selected device for single-worker probes and 1, 3 or 6 per
host for the two-host profiles. Device numbers and UUIDs are never
printed. The gate does not reserve a device or establish that it is idle.

To inspect saved observations without GPU dependencies, start with
`triton-guard replay-gpu triton-6-ok`. Use
`triton-guard tools doctor` to check [formal tools](tools.md)
separately.
