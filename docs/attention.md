# Check causal attention, RoPE and softmax

Use this check when changing a position offset, a rotary layout, or the
mask supplied to PyTorch scaled dot product attention (SDPA). The report
identifies the first failing case, field and coordinates. For example,
`window/split` and `mask[q=35,k=32]` locate an off-by-one error at the
excluded edge of a width-three window.

## Try it

```sh
triton-guard attention --example --json
triton-guard attention --example --require-formal
```

`--example` generates a small Python binary64 example. It needs neither
PyTorch nor a GPU. The first command checks it in Python. The second also
requires the installed AnTT and Rattle tools. To use an explicit pair,
pass both absolute paths with `--antt` and `--rattle`. Supplying either
option requests formal replay. A missing or failing checker stops the run.

## Check PyTorch in your environment

From a source checkout with this package installed, use a PyTorch environment
for capture. Replay can run elsewhere with only Triton Guard and, for strict
replay, its two checkers. Each capture needs a new output filename.

```sh
python examples/capture_attention.py --device cpu --out cpu.json
triton-guard attention cpu.json --json

CUDA_VISIBLE_DEVICES="${ASSIGNED_GPU:?select one idle GPU assigned to you}" \
  python examples/capture_attention.py --device cuda --out cuda.json
```

The recorder prints the SHA-256 of the canonical JSON file. Save it separately
as `CAPTURE_SHA256` before copying the file. A CUDA capture requires exactly
one visible GPU. CPU capture never requests a CUDA device.

```sh
triton-guard attention cuda.json --expected-sha256 "$CAPTURE_SHA256" \
  --require-formal --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --json
```

Exit status 0 means the sampled checks passed. Status 1 reports a numerical
or mask mismatch. Status 2 indicates invalid evidence, options, or a checker
failure. In JSON, require both `ok` and `full_check` for a successful strict
check. A counterexample can have `full_check=true` if both tools confirmed
the failing comparison. `first_error` gives its location and operands.

## Inputs and checks

The checker reconstructs eight fixed cases, each with one head, two query
vectors, five keys and four coordinates per vector. Each row below runs in
both interleaved and split-half RoPE layouts. Bit strings run from the first
key to the last. A one means a nonpadding key.

| Case | Query start | Key start | Window | Valid keys | Purpose |
| --- | ---: | ---: | ---: | --- | --- |
| causal | 2 | 0 | 0 | 10111 | Causality with an interior padding hole |
| rebased | 19 | 17 | 0 | 10111 | Add 17 to both absolute positions |
| window | 35 | 32 | 3 | 11011 | Exclude the left endpoint and a padded key |
| padded | 7 | 6 | 1 | 11011 | One singleton row and one fully masked row |

For query position `q`, key position `k` and width `w`, visibility means
`valid == 1 && k <= q && (w == 0 || q - k < w)`. Width zero permits the
entire causal history. SDPA receives this explicit Boolean mask with
`True` for visible keys, dropout zero and scale `1/sqrt(4)`. The recorder
also measures the rotated queries and keys, their scaled dot products,
probabilities and value-weighted sums. It repeats the explicit softmax
path with 8 added to every score. The SDPA backend is selected by PyTorch.

Replay reconstructs the rotations using angular frequencies 1 and 0.01.
It independently computes scores from the original vectors and **relative**
positions. It compares those scores to the recording and checks the dot
products of the recorded rotations. It also checks the squared lengths,
cross-layout permutation, common position offset, probability interval
and row sum, invariance under score translation, weighted sums, active
value bounds and agreement with SDPA. Nonempty rows use max-subtracted
softmax. Fully masked rows have zero mass and zero output by explicit
policy. The recorder avoids applying softmax to all negative infinities.

The inclusive absolute tolerance is `2^-16` for these small fixed inputs.
Masked probabilities and fully masked outputs must be exactly zero.
Probabilities must stay in `[0,1]`. The file cannot override the tolerance,
inputs, positions, layout order or coverage. Observations must be finite,
exactly representable as binary32 and have magnitude at most 16. A digest
binds bytes across machines. Device and version metadata remain assertions
of the recorder, so keep the original digest in a trusted place.

## What the proofs cover

The [AnTT theory](../rattle/theory/src/Lib.antt) contains parameterized
proofs. Run [the theory checks](../rattle/theory/README.md) separately
to check those declarations and reject deliberately false variants.

- `attention_rebase` proves visibility in both directions under a common
  natural position offset. The theory also excludes padding, future keys
  and the positive-width left endpoint and admits a valid self key.
- `rope_pair_layout` establishes equal rotated components under the index
  correspondence `(2i, 2i+1)` to `(i, h+i)` for dimension `2h`.
  `rope_relative` proves the signed polynomial identity below for arbitrary
  integer coordinates and coefficient pairs. Signed values use differences
  of naturals. Fixed-point values can use the same identity after clearing
  their common scales. `rope_radius` gives the exact squared-length factor
  `c²+s²`. Unit length requires that factor to equal one.

```text
R(c,s)(x,y) = (cx - sy, sx + cy)
dot(R(c,s)(x,y), R(d,t)(u,v))
  = (cd + st)(xu + yv) + (sd - ct)(xv - yu)
```

- `softmax_shift` proves that multiplying every nonnegative mass by the
  same positive rational factor preserves normalized shares when total
  mass is positive. `softmax_normalized` proves their sum by clearing a
  common denominator. `softmax_weighted` and `softmax_signed` give the
  corresponding equality for value-weighted sums of any finite length.
  `softmax_interval` bounds a natural-valued weighted mean using the
  active extrema. `softmax_empty` proves that an all-zero mask gives zero
  mass. `softmax_grid_translation` derives the common factor for masses
  `mask[i] * base^(score[i]+shift)` by induction on natural exponents,
  with positive integer base. This models a score grid in units of
  `log(base)` for base greater than one.

For ideal real softmax, the usual identity `exp(x+a) = exp(x) exp(a)`
explains the common factor. Relative rotation uses the sine and cosine
difference identities. The theory covers the algebra after these steps.
Evaluations of transcendental functions, binary floating-point rounding,
kernel implementations and model behavior remain outside those proofs.

For a **recording**, strict replay generates fresh concrete obligations.
Python extracts exact binary fractions from observations and reference
values and clears powers of two. AnTT checks the resulting natural-number
equalities, products, residuals and bounds. Identical obligations are
checked once. Rattle evaluates `attention_visible`, compares the observed
mask bit and checks integer order, splitting wide residuals into 64-bit
limbs. Python parsing, the extraction into obligations and the reference
math library remain trusted. Strict replay applies to the recorded samples.

## Observed results

All rows used strict replay. Each capture covered 80 mask decisions,
two fully masked rows and 1,660 scalar checks. The maximum absolute error
includes the direct comparisons between the two layouts and offsets.
The two independent GPU hosts produced matching bytes per GPU model.

| PyTorch | Device | Captures | Maximum absolute error | Distinct AnTT claims per capture | Rattle decisions per capture |
| --- | --- | ---: | ---: | ---: | ---: |
| 2.9.1+cpu | CPU | 1 | 1.1921e-7 | 1,539 | 2,364 |
| 2.14.0+cu130 | NVIDIA A10 | 2 | 1.4901e-7 | 1,505 | 2,364 |
| 2.14.0+cu130 | NVIDIA GeForce RTX 3080 | 2 | 1.4901e-7 | 1,505 | 2,364 |

Recording SHA-256 values in the same order are

```text
fb69dc2459a05af31c3b8d928a6bde41533d1eb5160e22846a9b4e95a02c5ddd
0443e8da22f8865c68a6b9a27228018f80e3fd4d12a83106ce90e4981439348f
639bfe26398aa3bdb0201d350e32a57dde3e7b9345f1ed883d70362b4cfa8f7b
```

Tests inject future and padded keys, the stale window edge, wrong rotations,
an altered shift path, an incorrect SDPA output and even a single binary32
subnormal in an empty row. To run the optional CPU and checker tests
together, set `TRITON_GUARD_TEST_ATTENTION=1`, `ANTT_BIN` and `RATTLE_BIN`
in an environment with PyTorch, then run
`python -m unittest discover -s tests -p test_attention.py`.
