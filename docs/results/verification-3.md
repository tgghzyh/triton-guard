# Verification record for Triton Guard 3.0

This record separates properties that hold for all admissible arguments
from results observed on a finite collection of inputs. Start from the
[architecture](../architecture.md) for the trust boundaries.

## Source proofs

The compiler came from the [cold build](../cold-build.md) of
[anthropics/rattle at 3237c149](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56).
The 3.0 run reused the pinned compiler and standard library build cache.
The project library and executable were rebuilt on Ubuntu 24.04 x86-64.
Run `RATTLE_JOBS=1 bash ci/check_formal.sh "$UPSTREAM"` with `ANTT_BIN`
set to the trusted absolute path. The full [CI instructions](../formal-ci.md)
also check the offline installation.

| Test | Observed result |
| --- | --- |
| Library contracts | 71 total functions checked with the project proof requirement enabled |
| Return-goal controls | 71 altered implementations rejected in their respective functions |
| Standalone AnTT theory | 54 declarations admitted, 0 rejected, 0 with holes |
| Negative controls | 23 rejected theoretical statements and 5 rejected changes to generated projects |
| Compiled driver | 68 basic decisions, 529 history vectors and 73 layout cases matched |

The [Rattle library](../../rattle/src/lib.rt) carries state between
successive calls. A block with an outstanding write cannot retire, a
spent ticket cannot be completed again, and a prefix continuation must
match the earlier cursor. The speculative row retains its generation
and selected node. A distributed buffer retains an outstanding sequence
until the matching completion. See [the theory](../../rattle/theory/README.md)
for the induction hypotheses. Python supplies event association, checks
the call stream with a separate reader and retains the original input.

| Artifact | SHA-256 |
| --- | --- |
| 3.0 library | `b7a78fc227ce15eabe465b2a241fdae6bd77b5c002f249b872c66a85ba99c84c` |
| Replay source | `3fed9376c28bcea7bf2dd849000f2638ba9aedecc595dcbc4eeba71dab003cb3` |
| Standalone theory | `7bcdb1b0743dc155d81ea9dddd77a291c1e55990870f5f885f9f4e810b1aeeed` |
| Compiler | `d1f3a4fe775e090cf5aea9930d5a35e694679372661772f3e90e0321d9f6937f` |
| GNU AnTT | `e744ef00f5e4636d4618052cde94434d1ac89df1df5c78fa754c0e29a6ef7176` |
| Replay executable | `5c04e0f49db19fbd7018d08dc39a8c5ddc2f2bf1193d0cabef0b89f315475594` |

Two driver builds in this environment produced the same bytes. These
digests identify this toolchain. A build using different dependency paths
or compiler settings can differ.

## History replay

Run `python ci/check_models.py --require-formal --all-captures` with the
two trusted executable paths in `ANTT_BIN` and `RATTLE_BIN`. Each count
includes all recorded uses of Rattle functions. Arithmetic claims are
shared within each recording.

| Model | Recordings | Ordered decisions | Arithmetic claims |
| --- | ---: | ---: | ---: |
| Prefix | 26 | 20,639 | 16,097 |
| Ownership | 5 | 282 | 168 |
| Speculation | 5 | 213 | 228 |
| Tickets | 3 | 170 | 108 |
| Total | 39 | 21,304 | 16,601 |

Both tools matched every case. The default clean policy accepts 27. The
other 12 require the expected fault to pass as regression tests. These
include [archived CUDA tests](verification-2.md) and [vLLM recordings](../vllm-runs.md).
Those device measurements predate this replay.

The [counterexample search](../counterexamples.md) keeps the SGLang plan
fixed while changing the source generation from 8 to 7. Both tools accept
the original and confirm `stale_source` at step 5 in the changed history.
Regenerating the report from the independent original also matched.

## Asynchronous distributed operation

The [PyTorch example](../../examples/capture_collectives.py) ran on a single
Linux host with Python 3.12.3, PyTorch 2.9.1+cpu and the Gloo backend. Each
rank submitted two independent SUMs, waited in rank-dependent order, then
reused the first buffer. The CPU oracle compared all 64 float32 elements
after every operation. Each capture passed both proof tools.

| Workers | Raw recordings | Events | Rattle calls | Result |
| --- | --- | ---: | ---: | --- |
| 2 | [Two ranks](gloo/real2) | 12 | 24 | [Verified](gloo/confirmed2.json) |
| 4 | [Four ranks](gloo/real4) | 24 | 48 | [Verified](gloo/confirmed4.json) |
| 6 | [Six ranks](gloo/real6) | 36 | 72 | [Verified](gloo/confirmed6.json) |

Replay with the [distributed instructions](../collective-capture.md).
The captures establish host-observed order. They do not establish that a
particular transport overlapped the operations, or that the hardware
implemented SUM correctly for every input.

## Framework boundaries

The [vLLM recorder](../framework-capture.md) targets a single in-process
eager worker. The SGLang recorder covers the state-update and selection
callbacks that the caller routes through it. The pinned Triton 3.8.0
[interpreter run on CPU](sglang-cpu.json) produced continuation 52 for
the current state and 20 for an intentionally stale source. Both
histories passed the expected-finding policy with the independent plan,
AnTT and Rattle. Their event digests also matched the clean input and
the automatically generated stale-source counterexample, respectively. This tests selected kernel paths.
A request or collective omitted from all independent observations can
remain invisible. The experiments do not certify arbitrary framework
versions, complete distributed inference or model quality.
