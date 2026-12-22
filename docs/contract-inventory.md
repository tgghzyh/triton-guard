# Rattle contract inventory

Run a static coverage check before starting the slower source proofs.
From the repository root, use Python 3.10 or newer.

```sh
python3 -B ci/check_contract_inventory.py
python3 -B ci/check_contract_inventory.py --json
python3 -B ci/check_refinement.py
python3 -B -m unittest discover -s tests -p test_contract_inventory.py -v
```

This reads the checkout without a compiler, GPU or network. A missing
link exits with status 2 and names the affected function or command. The
JSON `entries` list gives each public function, its result type, group,
command alias and fixed control count. A null command identifies a
function called as part of the composite layout probe.

See [decision translation and its assumptions](assurance.md) for the runtime checks.

## Coverage by capability

The [reviewed inventory](../ci/check_contract_inventory.py) accounts for
96 public functions. The [model vectors](../rattle/replay/model-cases.json)
supply 730 input and answer pairs. The [layout vectors](../rattle/replay/layout-cases.json)
supply 73. The counts below exclude generated differential tests, driver
self-tests and the composite layout views.

| Group | Functions | Direct controls | What the group covers |
| --- | ---: | ---: | --- |
| Layout | 10 | 73 | Row starts, packed gaps, widened products, first failures and storage bounds |
| Prefix | 16 | 101 | Physical slot identity, prefix intersections, remaps, conflicts and chained appends |
| Ownership | 12 | 103 | Page generations, alias membership, reference counts, detach and copy-on-write snapshots |
| Speculation | 19 | 172 | Draft paths, accepted edges, round transitions, selection and state-copy validation |
| Capture | 6 | 33 | Plan coverage, row and event ordering, observer position and three-way field equality |
| Tickets | 7 | 116 | Lease guards, issuing and settling writes, ticket identity and page history |
| Collectives | 3 | 24 | Group agreement, collective order and buffer reuse |
| Scatter | 4 | 42 | Word destinations, writer uniqueness, stored and untouched words |
| Scheduler | 11 | 93 | Dispatch phase and fences, ownership transitions, pending writes, publication and producer identity |
| Inference | 8 | 46 | Causal windows, access conflicts, product error, quorum, repair, service budget and head selection |
| **Total** | **96** | **803** | **91 direct commands and 5 composite functions** |

The five composite functions share the five-number layout request in
[the driver](../rattle/replay/src/main.rt). The
[comparison script](../rattle/replay/compare.py) sends before and after
views from seven [layout fixtures](../src/triton_guard/cases.json).
`row_one_matches` compares the row pitches. `wide_product` and
`product_fits` check the last row product. Where the stride fits signed
32-bit indexing, `row_offset` computes the second row start. For padded
rows, `packed_gap` computes the omitted storage gap. These calls are
conditional, so 14 views do not imply 14 invocations of each function.
The inventory checks that the views include both pitch and product
outcomes plus a padded row in the offset domain.

## What can fail

1. Every listed function in [the library](../rattle/src/lib.rt) needs
   `#[total]` and an `ensures` clause referring to its result. Removing
   a name from all implementation files still leaves its independent
   inventory entry to flag the omission.
2. The [negative check script](../rattle/check.sh) must name each
   function exactly once. Its original text must match one implementation
   line inside that function, and its replacement must differ.
3. A named driver branch must invoke the expected function, pass arguments
   in the parsed order with matching widths and print the returned value.
   The inventory records legacy aliases such as `slot` for
   `physical_slot` and `copy` for `copy_matches`.
4. Each direct command needs at least the reviewed number of distinct
   inputs. Expected answers must include both Boolean outcomes or at
   least two different integer values. The checker rejects wrong argument
   counts, out-of-range words, integers substituted for Booleans and
   duplicate inputs. A distinct integer value need not represent rejection.

When adding a contract, update the group, minimum control count and any
alias, then add its mutation, driver call and controls. Update the
[omission tests](../tests/test_contract_inventory.py) and this summary
when the inventory changes.

## Limits

The checker recognizes the declaration and dispatch forms used by this
checkout. Changes to Rattle syntax or the replay protocol may require
changing the checker. It does not prove the meaning or strength of a
postcondition, prove input preconditions, establish branch reachability,
execute mutations, or validate the mathematical correctness of expected
answers. Coverage of all declared functions cannot detect a missing
requirement that has never been specified.

Use the [formal workflow](formal-ci.md) for compiled proofs, mutation
rejection and driver comparisons. The
[scheduler differential check](../ci/check_scheduler.py) exercises
independent finite-domain expectations and a stateful history. Evidence
capture, the mapping from framework events to primitive inputs and
cross-host device behavior still require separate experiments.
