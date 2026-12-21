# Induction over finite histories

Build [AnTT](../README.md) and run the suite from the repository root.
It uses the native natural-number extension and needs no device or trace.

```sh
bash rattle/theory/check.sh /absolute/path/to/antt
```

[Lib.antt](src/Lib.antt) contains 43 checked declarations, including helper
functions and proof terms. The [script](check.sh) first checks the library
without a cache. It then appends one false claim to each of 17 temporary
copies. Each check must fail with exit status 1 and identify the expected
claim as unprovable. A parse failure or an unexpected success fails the run.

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

## Scope

These are conditional theorems over natural numbers. The [Rattle contracts](../src/lib.rt)
handle machine widths and rejected transitions. The AnTT proofs assume
successful steps and their stated local equations. The two source files
are checked separately. Python supplies the ordered projection onto each
ticket, page or sequence of rows. The proofs do not establish that the
recorder captured every event, that device callbacks were synchronized
or that a particular packed position accesses the intended GPU address.
