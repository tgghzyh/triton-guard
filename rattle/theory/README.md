# Induction over finite histories

Build [AnTT](../README.md) and run the suite from the repository root.
It uses the native natural-number extension and needs no device or trace.

```sh
bash rattle/theory/check.sh /absolute/path/to/antt
```

[Lib.antt](src/Lib.antt) contains 164 checked declarations, including helper
functions and proof terms. The [script](check.sh) first checks the library
without a cache. It then appends one false claim to each of 67 temporary
copies. Each check must fail with exit status 1 and identify the expected
claim as unprovable. A parse failure or an unexpected success fails the run.

## Sealed schedules

`sealed_length` counts a prefix whose cursor advances exactly once per
event. `no_common_truncation` rules out closing a shorter prefix against a
fixed seal. `projection_refinement` lifts an initial agreement and a
one-step simulation to agreement after any finite number of steps.
The simulation hypothesis must still hold for the implementation.

In the [schedule model](../../docs/schedule.md), a pin can be one
suspended holder's membership bit or a pending write. `pinned_interval`
starts with a live pin and assumes local gain/drop balance, no drop,
a bit-valued successor, a reference covering the pin and an allocation
rule that forbids changing a referenced page's epoch. It derives that
the pin survives and the epoch cannot change over the interval.
`suspended_writer_exclusion` rules out a different holder's exclusive
write at the end of any such prefix. `no_epoch_aba` handles later
reallocation by showing that a positive number of unit increments
cannot return to the original epoch.

## Visibility of KV writes

Fix one physical page in the [scheduler history](../../docs/schedule.md).
State `n` means the state after exactly `n` events. Retain every global
event index, including events on other pages. Project the runtime operations
onto three actions for `publication_step` and `publication_tag`.

| Action | Runtime event on this page | Next stamp | Next published generation |
| --- | --- | --- | --- |
| 0 | Read, share, nonfinal release or an unrelated event | Previous stamp | Previous tag |
| 1 | Write or successful completion | Global sequence number + 1 | Current generation |
| 2 | Allocation, issue or final release | 0 | 0 |

Both fields start at zero. A nonclearing event must preserve the page's
generation. These are local conditions on adjacent states. The theorem
does not assume that a search for a producer succeeds.

`published_has_stamp` proves that a positive published tag implies a
positive stamp. For any finite prefix, `read_share_origin` needs only
the generation checks from [`kv_consume`](../src/lib.rt) in addition to
the transition rules. The current generation must be positive and equal
to the published tag. The proof constructs a `Publisher` witness giving
an index `i < n` with a write or completion at `i`, stamp `i + 1`, and
the same generation as the consumer. Every event strictly between that
producer and the consumer is neutral for this page. This identifies the
latest producer, including when the very first event wrote the value.

`no_revived_publication` rules out a timestamp pointing back to an older
generation. Within one generation an issue also clears visibility.
`empty_until_publish` proves that a page starting with stamp zero stays
empty until a write or completion. `empty_since_clear` and
`no_access_since_clear` need only the transitions from a chosen clear
onward and the absence of a later publish. The stamp is zero regardless
of the page's earlier contents, so the read/share guard cannot hold.

The negative checks cover the one-based timestamp, a neutral event
inventing a write, a clear preserving an old stamp or preventing a later
publish, an older producer winning, missing generation stability,
publishing the old generation and omitting the link between the two
fields. The scheduler still has to validate page identity, ownership,
quiescence and the ticket behind each completion.

## Pending writes

A [ticket trace](../../docs/ticket-model.md) starts with no outstanding
writes. For each event, mark each of `issued`, `completed`, `cancelled` as
0 or 1. For a page-specific count, events on other pages contribute zeros.
A successful [`ticket_count`](../src/lib.rt) gives the local equation

```text
pending[j] + issued[j] = pending[j+1] + completed[j] + cancelled[j]
```

`pending_balance` inducts over any number of these equations. At every
prefix, the pending count plus both kinds of terminal events equals the
total issued. `drained_iff` then proves that a zero count is equivalent to
an exact balance of issued and terminal events.

Counts alone can hide one missed ticket and one duplicate completion.
For a fixed ID, consider the suffix beginning just after completion
(phase 2) or cancellation (phase 3). In this projection, action 0 denotes
an unrelated event. Two local conditions govern the proof.

* An unrelated event leaves this ticket's phase unchanged.
* An accepted action on this ID requires a prior phase below 2. This follows
  from the successful cases of `ticket_step`, where a plan requires phase 0
  and a completion or cancellation requires phase 1.

`terminal_suffix` proves by induction that the phase stays equal to its
initial terminal value. `no_second_finish` proves that the next admitted
action in this projection must be 0, even after arbitrarily many unrelated
events. This excludes duplicate completion, cancellation and ID reuse.

## Packed row slices

A successful `planned_row` returns a new cursor for one request's logical
range `[start, finish)`. Its postcondition gives a nonnegative width and

```text
cursor[j+1] + start[j] = cursor[j] + finish[j]
```

`packed_width` uses the induction in `reference_balance` to sum these
equations. The final cursor plus the sum of starts equals the initial cursor
plus the sum of ends. This includes empty rows and nonzero initial offsets.

`separated_slices` starts at the exclusive end of an earlier packed slice.
It applies the monotonicity induction in `epoch_chain` to the intervening
rows. Every position below that boundary is strictly smaller than every
position at or beyond the later start. The claim holds for adjacent slices
and when intervening rows contribute zero width.

## State across events

`state_injective` proves that each pair of 32-bit fields has a distinct
64-bit representation. Its negative control permits the low field to
reach 2³², which would let it carry into the high field.

* `retirement_requires_drain` combines the page fence from `page_chain`
  with `pending_balance`. Every successful retirement accounts for all
  earlier plans on that page, even if completions arrived out of order.
* `pinned_history` projects an outstanding window onto a single page.
  Whenever its count is positive on entry to every event, only ticket
  actions can proceed. The generation and a tracked alias's membership
  stay fixed through the last event, even if it drains the page.
* `prefix_growth` adds the observed append widths across any number of
  accepted resumes, starting from the first observed length.
* `closed_row_advances` applies induction over strictly increasing draft
  row words. Once the low field reaches the closed marker, every later
  accepted row word must have a larger generation.
* `completed_cycles` counts matched enqueue and completion pairs on one
  buffer. Each pair increases the idle word by 2³², one buffer epoch.

The [arithmetic checker](../../src/triton_guard/_claim_binding.py)
also reconstructs concrete history totals from the bound stream. It
checks each page's issued, completed and cancelled counts, the pinned
generation, each request's cumulative append width and the distance
from the first accepted word of each speculative row. For instance, the
[ticket sample](../../examples/tickets.jsonl) reaches
`Equal (1 + 0 + 1) 2` after one cancellation and
`Equal (0 + 1 + 1) 2` after the other write completes. A premature
release requires evidence of a positive outstanding balance.

The proofs quantify over histories satisfying the stated premises.
They rely on the caller matching operations to the correct physical
page, draft row or buffer. The [Rattle state transitions](../README.md#state-carried-between-events)
and replay checks enforce those premises on the supplied events.

## Cache scatter

Project a [scatter launch](../../docs/scatter-model.md) onto its active
word stores. `scatter_bounds` proves that an in-range slot and lane
produce an address strictly below `slots * width`.

For store `j`, let `dest j` be its physical word index. `claim j` and
`pool j` denote the receipt map and cache after the first `j` stores.
Each store must start with an unclaimed destination, create a positive
receipt and preserve every earlier claim. `claimed_through` inducts
over the intervening stores. `scatter_unique` derives that two distinct
stores cannot target the same address, even with identical payloads.

The ideal operation writes the selected word and preserves all other
words. `scatter_written` proves that no later admitted store changes an
earlier payload. `scatter_untouched` proves that a word absent from the
destination sequence retains its initial value. `scatter_exact` combines
both conclusions with the uniqueness proof. These are properties of the
abstract store sequence. The runtime evidence checks the instrumented
addresses and entire synchronized readback against those properties.

## Scope

These are conditional theorems over natural numbers. The [Rattle contracts](../src/lib.rt)
handle machine widths and rejected transitions. The AnTT proofs assume
successful steps and their stated local equations. The two source files
are checked separately. Python supplies the ordered projection onto each
ticket, page or sequence of rows. The proofs do not establish that the
recorder captured every event, that device callbacks were synchronized
or that a particular packed position accesses the intended GPU address.
