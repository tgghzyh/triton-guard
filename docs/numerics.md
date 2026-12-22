# Check selected-token log probabilities

Use this probe after changing a decoding kernel, an engine build or a GPU.
It checks whether vLLM and SGLang choose the same greedy tokens as an
independent Transformers reference, and whether their log probabilities for
those tokens stay within a chosen error budget.

The experiment fixes two token-ID prompts, `[11, 24, 37, 88]` and
`[12, 25, 38, 89, 45, 63, 77]`. Each backend generates four tokens per
prompt, ignoring EOS. Step 0 uses the prompt, then steps 1 through 3 use the
growing prefix. A complete matching run compares 16 tokens and 16 log
probabilities across the two engines.

## Replay the A10 example

The 3.2 wheel includes [three GPU recordings](results/numeric-gpu).
Recompute the decision on a CPU with the [matching tools](tools.md#development-builds).

```sh
triton-guard numerics example --require-formal --json
triton-guard numerics example --require-formal --atol 0 --rtol 0 --json
```

The first command passes. The second exits 1 at request 0, step 0.
vLLM and the reference chose token 11. Their log probabilities differ by
9297 / 2097152 nats. `full_check` reports whether both checkers
validated the verdict. Use `ok` or the exit code to gate an upgrade.

The example uses vLLM FP16, SGLang FP16 and Transformers FP32 on
A10 GPUs. Each ran one model on a single device. Across eight steps per
engine, the maximum absolute log probability differences were
0.007214 nats for vLLM and 0.003253 nats for SGLang, rounded up.
A separate [RTX 3080 comparison](results/extended.md#additional-workloads)
used the same prompts and weights. The prompts are fixed synthetic token
sequences. Each file records
software versions, weight and implementation digests, and observations.

## Capture three independent recordings

Use local Qwen3-0.6B safetensors. Install Triton Guard in each environment,
or point `PYTHONPATH` at the same checkout's `src` directory. Set `MODEL`
to the checkpoint directory and set the three Python variables below to
interpreters with their respective dependencies. Run in a new directory.

Use a dedicated Linux GPU and explicitly select it with
`CUDA_VISIBLE_DEVICES`. The probe checks visibility. It does not reserve the
GPU or check for other users. Run these commands sequentially, waiting for
each process to exit. No shared service, live user prompts or framework
patches are needed.

```sh
"$HF_PYTHON" -m triton_guard numerics capture hf --model "$MODEL" --out hf.json
"$VLLM_PYTHON" -m triton_guard numerics capture vllm --model "$MODEL" --out vllm.json
"$SGLANG_PYTHON" -m triton_guard numerics capture sglang --model "$MODEL" --out sglang.json
```

* **HF** loads the model in FP32 with eager attention, disables KV caching
  and recomputes the full prefix on every step. The reference uses the
  highest FP32 matmul precision on CUDA. Add `--cpu` to the HF command to
  run the reference on a CPU. Use Transformers with Qwen3 and `dtype`
  support.
* **vLLM** uses an eager FP16 engine, raw log probabilities and the selected
  token's entry in each returned logprob dictionary.
* **SGLang** uses an offline FP16 engine with Triton attention and the
  PyTorch sampler. It checks each token ID against the matching
  `output_token_logprobs` entry.

Each file records the runtime versions, device, precision, a digest of the
loaded model or engine implementation file, the two prompts and all sampled
tokens and log probabilities. A separate model digest covers the filenames
and contents of `config.json`, all top-level safetensors files and the
optional safetensors index. It must match across the three captures.

## Replay without a GPU

```sh
triton-guard numerics check --hf hf.json --vllm vllm.json --sglang sglang.json \
  --atol 0.05 --rtol 0.02 --require-formal --json
```

Use installed verification tools or pass both `--antt` and `--rattle` as
absolute paths. Omitting all three tool options runs Python checks only.
For a single-engine comparison, select it explicitly. Supplying only
one candidate without `--only` fails. A single-engine digest cannot
stand in for a two-engine digest.

```sh
triton-guard numerics check --only vllm --hf hf.json --vllm vllm.json --require-formal
triton-guard numerics check --only sglang --hf hf.json --sglang sglang.json --require-formal
```

Save the report's `sha256` separately and pass it as `--expected-sha256`
on later runs to bind the same captures and tolerances. The digest checks
consistency. It cannot authenticate an untrusted capture process.

For the reference log probability `r` and engine observation `x`, both in
natural-log units, the inclusive criterion is

```text
abs(x - r) <= atol + rtol * abs(r)
```

The defaults are example budgets of 0.05 nats and 2%. Choose tolerances
before comparing a candidate. Each must be a decimal from 0 to 1 with at
most six fractional digits. At zero only the absolute allowance remains.
The calculation never divides by the reference. NaN, infinity, positive
log probabilities and malformed or incomplete recordings are invalid.

The first failure is ordered by prompt, then step, then engine (vLLM before
SGLang). A `token_mismatch` ends comparisons for that engine on that prompt.
The two histories would condition subsequent probabilities on different
tokens. An `out_of_bounds` result keeps later comparisons as long as token
IDs agree. The JSON report includes the observations, exact error and
limit numerators over one common denominator, and display values.

Exit code 0 indicates a matching run. Code 1 indicates a measured
disagreement, and code 2 indicates invalid input or a failed checker.
`full_check` records completion of both formal checks. A formally verified
counterexample has `full_check=true` and `ok=false`.

## What the formal checks establish

Python extracts the records, validates the schedule, and converts the decoded
binary floating-point values to exact integer ratios. Both log probabilities
are nonpositive. Let `R` and `X` be their magnitudes over a common denominator
`S`, and express the tolerances as `A/M` and `B/M`. The comparison becomes

```text
M * abs(X - R) <= A * S + B * R
```

AnTT checks token equality or inequality, the natural-number difference,
both scaled terms and the resulting inequality for each comparable pair.
Rattle's `joined` predicate checks token IDs shifted by one to include ID 0.
Its `ordered` predicate checks the strict comparison with the right-hand side
incremented by one. For values wider than 64 bits the driver checks both
orders of each equal leading limb and the first unequal limb, most
significant first. The Python driver supplies the integer operands and
assembles the comparison. Controls include a zero-reference boundary at
1/8, the next representable number outside the boundary, and unequal IDs.

These checks concern the recorded selected-token values. They do not prove
model semantics, all vocabulary logits, GPU arithmetic, the capture code,
or behavior on unseen inputs. FP32 is a comparison reference with its own
rounding error. The probe does not measure performance.

## Reproduce the tests

From the repository root, run the tests with
`python -m unittest discover -s tests -p test_numerics.py -v`.
Set `ANTT_BIN` and `RATTLE_BIN` to exercise real
formal replay on a synthetic success and an injected failure. Set
`TRITON_GUARD_TEST_HF=1` in an environment with PyTorch, Transformers and
safetensors to test a tiny randomly initialized local Qwen3 model on CPU.
