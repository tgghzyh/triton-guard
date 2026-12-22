# Triton Guard

**Triton Guard — A Rattle-based formal verification toolkit for AI inference correctness.**

A request pauses with two KV cache slots. A second request targets one of
them. Both writes are in bounds, yet the first request resumes with a
damaged prefix. Triton Guard checks the recorded history and identifies
the requests, slot and steps involved.

[Source and documentation](https://github.com/tgghzyh/triton-guard) · [中文指南](https://github.com/tgghzyh/triton-guard/blob/main/README.zh-CN.md) · [Verification record](https://github.com/tgghzyh/triton-guard/blob/main/docs/results/verification-3.md)

## Reproduce the conflict on a CPU

Use Python 3.10+ in a virtual environment. The examples ship in the wheel
and require no model, GPU or third-party runtime dependencies. Use a new
output directory for every export.

```sh
python -m pip install triton-guard==3.2.0
triton-guard minimize --continuity --out resumed
triton-guard verify resumed
```

```text
REPRODUCED  continuity  prefix_overwrite  step 2  request r0
```

Request `r1` targeted slot 8 at step 1. The conflict becomes visible when
`r0` expects its old prefix at step 2. The command succeeds when it
reproduces that failure.

## Replay speculative decoding on a CPU

Export the included example to a new file and check it without a framework.

```sh
triton-guard sample spec-decode --out draft-check.jsonl
triton-guard spec-decode draft-check.jsonl
```

Expect three records, four request instances and five compared tokens.
The [recording guide](https://github.com/tgghzyh/triton-guard/blob/v3.2.0/docs/spec-decode.md)
covers accepted draft prefixes, candidate IDs, FP32 score bits and the
allocation of a fixed draft budget. After installing both verification
tools, add `--require-formal` to the second command to replay the integer
comparisons with Rattle and AnTT.

## Check a different inference invariant

Each example runs on the CPU. The [verification guide](https://github.com/tgghzyh/triton-guard/blob/main/docs/assurance.md)
explains which inputs are trusted and which statements are formally checked.

```sh
triton-guard memory --example
triton-guard attention --example
triton-guard quantization --example
triton-guard recovery --example
triton-guard progress --example
```

## Verify the same recording with both tools

Use the same version of the package and both verification tools. For
offline installation, replace `tools install` with `tools install --from-dir DIR`.

Use a [supported Linux x86-64 system](https://github.com/tgghzyh/triton-guard/blob/main/docs/tools.md) with AVX2 and glibc 2.34+.

```sh
triton-guard tools install
triton-guard verify-trace resumed/trace.jsonl --model prefix --expect prefix_overwrite --json
```

Look for `"kind": "prefix_overwrite"`, `"full_check": true` and `"ok": true`.
The compiled Rattle driver replayed the decisions and AnTT checked the
arithmetic obligations. The expected finding matched. Omit `--expect` when
a regression test should require a clean recording.

## Choose a workload

- [Check cache writes](https://github.com/tgghzyh/triton-guard/blob/main/docs/scatter-model.md) or [replay SGLang slot reuse](https://github.com/tgghzyh/triton-guard/blob/main/docs/sglang-service.md) against a recorded schedule.
- [Verify a two-host SUM](https://github.com/tgghzyh/triton-guard/blob/main/docs/multinode.md) from both sets of rank records.

- [Audit 140 real vLLM batches](https://github.com/tgghzyh/triton-guard/blob/main/docs/vllm-runs.md) with `triton-guard audit-run --example boundary`.
- [Capture a vLLM worker or supported SGLang callbacks](https://github.com/tgghzyh/triton-guard/blob/main/docs/framework-capture.md) in a short test.
- [Check asynchronous SUMs](https://github.com/tgghzyh/triton-guard/blob/main/docs/collective-capture.md) for mismatched rank schedules and premature buffer reuse.
- [Generate a counterexample](https://github.com/tgghzyh/triton-guard/blob/main/docs/counterexamples.md) and inspect the first failing step offline.
- [Use the strict CI checks](https://github.com/tgghzyh/triton-guard/blob/main/docs/formal-ci.md) with original traces and independent plans.

The [Rattle contracts](https://github.com/tgghzyh/triton-guard/blob/main/rattle/README.md)
cover specified properties. A replay depends on trustworthy observations
and extraction. Model quality, unobserved operations and arbitrary GPU
programs need separate tests.
