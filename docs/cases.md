# Seven indexing regressions in inference kernels

[The case file](../src/triton_guard/cases.json) contains two hand-derived address
formulas per fix. Each pair isolates one change in a merged SGLang or vLLM
patch. Replaying a pair checks the arithmetic on the supplied shapes. It does
not load either framework, execute historical kernels or measure GPU performance.

## Reading a case

For zero-based row `r` and column `c`, the view expects `r * stride + c`.
The modeled kernel uses `r * kernel_stride + c`. All offsets count elements.
`bits` sets the signed width of the row product alone. We hold the view fixed
and vary one input to the calculation. The `expected` label applies to
`before`. Every `after` should pass.

### Four in-bounds layout mistakes

Every old offset in these reductions fits inside the allocation. The first
wrong address is always at row 1, column 0.

| Source and merged change | What one row represents | Old offset | Expected offset |
| --- | --- | ---: | ---: |
| [SGLang #51164](https://github.com/sgl-project/sglang/pull/51164) · [patch](https://github.com/sgl-project/sglang/commit/c0bdbb306b2c60557e2516b0d419eb293544a494) | A request's active verification states | 64 | 128 |
| [SGLang #56057](https://github.com/sgl-project/sglang/pull/56057) · [patch](https://github.com/sgl-project/sglang/commit/2e7db4e19f7babfdd940b45d3a46c445d2381804) | One batch's log-sum-exp output at head 0 | 1 | 8 |
| [vLLM #55375](https://github.com/vllm-project/vllm/pull/55375) · [patch](https://github.com/vllm-project/vllm/commit/28e605fb330093fee5a2b98aebc19d9c268c1822) | One request's state index | 1 | 4 |
| [vLLM #57477](https://github.com/vllm-project/vllm/pull/57477) · [patch](https://github.com/vllm-project/vllm/commit/db1bfdd4fb0dd7b8226402ee00abc7a987561b7c) | One padded tail block | 1,024 | 1,280 |

- **Verification state.** The upstream capacity-eight test uses two requests
  with four live steps each. Each step has `1 × 4 × 4 = 16` elements. Request
  1 used to write elements 64–127, the spare capacity of request 0. Using the
  intermediate buffer's batch stride moves it to 128–191. The reduction
  flattens the live steps and omits the parent lookup.
- **Log-sum-exp.** The regression test transposes the last two axes of a
  `[2, 8, 4]` input. Its batch stride is 1. The output has shape `[4, 8]` and
  batch stride 8. Fixing the head at zero isolates the batch term of the store.
  The merged patch derives the output width from the launch grid.
- **State indices.** The two-prefill test selects column zero from a table
  with four slots per request. Advancing one element selects another slot of
  the same request. The patch passes the column view's stride to both
  convolution and writeback.
- **Tail blocks.** The six-block test uses `2 × 4 × 128` live elements and
  256 padding elements per block. We check all possible positions in this
  fixture. The upstream test writes block 3, ring slot 2. Its first key element
  moves from `3 × 1024 + 256 = 3328` to `3 × 1280 + 256 = 4096`. The production
  indexer layout described in the PR has a larger stride.

### Three signed-width mistakes

These reductions check only column zero. For each positive stride `s`, the first
row whose base exceeds signed 32-bit range is `floor((2^31 - 1) / s) + 1`.
We include rows zero through that row, inclusive. These row counts are derived
boundary cases. The patches widen the index **before** multiplication.

| Source and merged change | Elements per row | First failing row | Exact row base |
| --- | ---: | ---: | ---: |
| [SGLang #51285](https://github.com/sgl-project/sglang/pull/51285) · [patch](https://github.com/sgl-project/sglang/commit/eb59d71264853e71d7036cfe1ff508083abba9a4) | 256 × 10,240 | 820 | 2,149,580,800 |
| [vLLM #47671](https://github.com/vllm-project/vllm/pull/47671) · [patch](https://github.com/vllm-project/vllm/commit/095adf1fdc93d5554a3afbf26e97b399309c80db) | 480 × 576 | 7,768 | 2,147,696,640 |
| [vLLM #61938](https://github.com/vllm-project/vllm/pull/61938) · [patch](https://github.com/vllm-project/vllm/commit/689effee6d07bfeb0afe42d44046141657238c23) | 32 × 512 × 513 | 256 | 2,151,677,952 |

- **Packed prefill.** One row is a chunk. We combine an illustrative
  256-token chunk with the reported projection stride of 10,240. The upstream
  report separately describes a 218,543-token run on the patched version.
  The reduction checks the chunk base shared by the scan and final-state paths.
- **KV pages.** One row is a physical page number. The reduction uses the
  reported 480 slots and 576 elements per slot. A real page table may visit
  these rows in any order.
- **Split-KV logits.** One row is a request with 32 heads, 512 splits and
  `512 + 1` elements per split. The upstream grouped test uses 256 requests.
  Its last row starts in range and extends past the limit. We use **257**
  requests to isolate the first overflowing row base. The PR's separate
  workspace reservation change lies outside this model.

The cases were selected because their fixes can be expressed by this formula.
They do not estimate how often indexing bugs occur or what fraction of all
kernel regressions this check can detect.
