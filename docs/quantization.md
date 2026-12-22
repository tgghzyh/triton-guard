# FP8 and INT4 dot-product checks

Use this check after changing a quantizer, packing order or saturation rule.
It replays the stored bytes for **both operands** and compares every measured
dot-product prefix to the exact value implied by those bytes. A separate
absolute accuracy limit lets you reject a correctly implemented quantizer
whose error exceeds your application's budget.

## Replay with no PyTorch dependency

```sh
triton-guard quantization --example
triton-guard quantization --example --json
triton-guard quantization --example --max-error 0  # expected exit 1
```

The included recording comes from PyTorch 2.9.1+cpu on CPU. Each format
has 16 terms, including saturating inputs, rounding ties and cancellation.
The SHA-256 of the exact recording is
`b2d5ba6bc3fd075711f6403b6a8bcee55cc3f47d27a2132760887bef0711cebd`.

With a zero accuracy budget the first errors are reproducible.

| Format | Index, starting at zero | Original prefix | Measured prefix | Absolute error |
| --- | ---: | ---: | ---: | ---: |
| FP8 E4M3FN | 2 | 0.001953125 | 0 | 0.001953125 |
| Signed INT4 | 0 | -2.25 | -0.5 | 1.75 |

The FP8 input `1/1024` is halfway between zero and the smallest subnormal.
It rounds to zero. The INT4 input `-9` saturates to `-2`. These stress
cases produce a deliberately loose final bound, especially after terms
of opposite sign cancel. Set `--max-error` to a **per-prefix absolute**
limit in original dot-product units to enforce an accuracy requirement.
The limit is inclusive. Use a nonnegative decimal with at most nine
integer digits and 24 fractional digits.

## Capture and check your environment

From a source checkout with this version installed, run the following in
a PyTorch environment that supports `torch.float8_e4m3fn`. Choose a new
output path on each run. The script prints the recording digest.

```sh
python examples/capture_quantization.py --device cpu --out cpu.json
triton-guard quantization cpu.json --json
```

For CUDA, first select one idle GPU assigned to you. Set `CUDA_VISIBLE_DEVICES`
to its index or UUID. The script requires exactly one visible device.

```sh
CUDA_VISIBLE_DEVICES="${ASSIGNED_GPU:?select one assigned GPU}" \
  python examples/capture_quantization.py --device cuda --out cuda.json
triton-guard quantization cuda.json --expected-sha256 "$CAPTURE_SHA256" \
  --require-formal --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --json
```

Use the digest from capture for `CAPTURE_SHA256` and absolute paths to
trusted AnTT and Rattle binaries from this version. With a matching local
tool bundle installed, use `--require-formal` alone. Supplying explicit
tools requires both paths. Digest pinning detects changed bytes when the
expected digest is obtained independently. The recording alone cannot
establish where or how the computation ran.

## Interpret failures

- Exit 0 means every byte, prefix and requested bound checked out.
- Exit 1 means a measured prefix failed. `bound_exceeded` flags an error
  beyond the mathematical bound. `prefix_mismatch` means the sum differs
  from the decoded dot product even within the bound. `limit_exceeded`
  identifies a violation of the user-specified budget.
- Exit 2 signals an invalid recording or invocation, including wrong
  rounding, signed-zero errors, nonzero padding, digest mismatch or a
  failed proof check.

The JSON response includes `cases[].steps` and the first failing step
in `cases[].first_error`. Divide the integers `reference`, `expected`,
`measured`, `error`, `increment` and `bound` by the top-level
`denominator` (16,777,216) to obtain real units. `expected` uses the
decoded bytes. `reference` uses the original inputs. `full_check` means
both proof tools agreed with the arithmetic, including when the measured
recording violates the requested budget. Use `ok` for the verdict.

## Record another dot product

The following complete UTF-8 JSON file checks two single-term products.
The FP8 pair rounds upward and shows why the cross term in the error
bound matters.

```json
{
  "schema": "quantized_dot/v1",
  "backend": "cpu",
  "torch": "fixture",
  "cases": [
    {
      "format": "fp8_e4m3fn",
      "left": [1.1875], "right": [1.1875],
      "left_bytes": [58], "right_bytes": [58], "prefix": [1.5625]
    },
    {
      "format": "int4",
      "left": [0], "right": [0],
      "left_bytes": [0], "right_bytes": [0], "prefix": [0]
    }
  ]
}
```

Keep the fields and case order shown. Use `cpu` or `cuda` and record the
actual PyTorch version when taking measurements. Files are limited to
64 KiB. Each case has 1 to 64 matched terms and one measured cumulative
sum per term. Inputs are finite multiples of 2⁻¹² in [-1024, 1024].
Prefixes are finite multiples of 2⁻²⁴ with magnitude at most 2²⁶.
Write binary64 numbers in their shortest round-tripping decimal form.
The checker rejects values off the grid and ambiguous decimal spellings
that silently round onto it.

- **FP8 E4M3FN** clamps to [-448, 448] before conversion. Store one byte
  per operand element, preserving the sign bit even for zero. Magnitudes
  1 through 7 encode subnormals in units of 1/512. Bytes 127 and 255
  encode NaNs and are rejected.
- **INT4** rounds the input multiplied by four to a signed integer and
  clamps to [-8, 7]. Store two two's-complement nibbles per byte, first
  element in the low nibble. Zero the unused high nibble for odd lengths.
  Decode with scale 1/4 and zero point zero.

Both formats round to nearest with ties to even. The capture script uses
a PyTorch FP8 cast and explicit tensor operations for INT4 packing and
unpacking. It reads the converted values back and computes a binary64
cumulative sum of their binary64 products. This grid keeps every partial
sum exact even if the order of addition changes.

## What the proofs cover

For a term with original inputs `a, b`, decoded inputs `x, y` and
`da = abs(x-a)`, `db = abs(y-b)`, the executable bound is

```text
abs(x*y - a*b) <= abs(a)*db + abs(b)*da + da*db
B[0] = 0
B[i+1] = B[i] + abs(a[i])*db[i] + abs(b[i])*da[i] + da[i]*db[i]
```

For the FP8 pair above, both operands become 1.25. The product changes
by 0.15234375. The first two terms give only 0.1484375, and the cross
term contributes the remaining 0.00390625.

The AnTT theory's `quant_product_upper` and `quant_product_lower` cover
both directions of the magnitude error. `quant_dot_error` proves the
prefix invariant by induction over arbitrary natural lengths. Its premises
require the component error bounds, equal initial sums, zero initial
budget and the specified updates of both sums and the budget. For a
negative product the recurrence swaps the original and decoded magnitudes
between the two sums. Their signed difference tracks the dot-product
error across cancellations. The input checker enforces sign preservation.

In strict replay the Python front end decodes and validates the recording,
chooses lattice neighbors and generates concrete arithmetic claims. AnTT
checks those numerical facts. The Rattle driver checks each `quant_bound`
increment and the order comparisons used for rounding, prefix agreement
and error limits. Every scaled input and component error fits below 2³⁰
and all budgets fit in 64 bits. The general induction proof is checked
separately in the theory suite.

This experiment covers fixed scales, saturating conversion and exact
accumulation of the decoded values. Fused GEMM kernels, reduced-precision
accumulator rounding, dynamic or per-channel scales, and downstream
model accuracy require additional evidence.
