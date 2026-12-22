"""Integer decision image. Rebuild with python ci/check_refinement.py --write."""

from collections.abc import Callable


def _u32(x: int) -> int:
    return x % 4294967296


def _u64(x: int) -> int:
    return x % 18446744073709551616


def row_one_matches(rows: int, active: int, stride: int, pitch: int) -> bool:
    if not ((1 < rows) and (0 < active) and (active <= stride)):
        raise ValueError("row_one_matches outside Rattle preconditions")
    return pitch == stride


def packed_gap(rows: int, step: int, active: int, stride: int) -> int:
    if not ((1 < rows) and (step < active) and (active < stride)):
        raise ValueError("packed_gap outside Rattle preconditions")
    return stride - active


def row_offset(row: int, step: int, active: int, stride: int) -> int:
    if not (
        (step < active) and (active <= stride) and (row * stride + step < 2147483648)
    ):
        raise ValueError("row_offset outside Rattle preconditions")
    return row * stride + step


def wide_product(row: int, pitch: int) -> int:
    return (_u64(row)) * (_u64(pitch))


def physical_slot(block: int, capacity: int, offset: int) -> int:
    if not (offset < capacity):
        raise ValueError("physical_slot outside Rattle preconditions")
    return wide_product(block, capacity) + (_u64(offset))


def prefix_overlap(capacity: int, start: int, stop: int, cached: int) -> bool:
    if not ((start < stop) and (stop <= capacity) and (cached <= capacity)):
        raise ValueError("prefix_overlap outside Rattle preconditions")
    return start < cached


def prefix_conflict(
    capacity: int,
    start: int,
    stop: int,
    cached: int,
    old_page: int,
    writer_page: int,
    resumed_page: int,
    owner: int,
    writer: int,
    previous: int,
    write_step: int,
    resume_step: int,
) -> bool:
    if not ((start < stop) and (stop <= capacity) and (cached <= capacity)):
        raise ValueError("prefix_conflict outside Rattle preconditions")
    if old_page != writer_page:
        return False
    if old_page != resumed_page:
        return False
    if owner == writer:
        return False
    if previous >= write_step:
        return False
    if write_step >= resume_step:
        return False
    return prefix_overlap(capacity, start, stop, cached)


def same_slot(prior: int, current: int, capacity: int, offset: int) -> bool:
    if not (offset < capacity):
        raise ValueError("same_slot outside Rattle preconditions")
    before = physical_slot(prior, capacity, offset)
    return before == physical_slot(current, capacity, offset)


def generation_matches(producer: int, current: int) -> bool:
    return producer == current


def product_fits(product: int, bits: int) -> bool:
    if not ((bits == 32) or (bits == 64)):
        raise ValueError("product_fits outside Rattle preconditions")
    if bits == 32:
        return product < 2147483648
    else:
        return product < 9223372036854775808


def copy_matches(
    row: int, capacity: int, node: int, current: int, source: int, slot: int
) -> bool:
    if not (node < capacity):
        raise ValueError("copy_matches outside Rattle preconditions")
    if source != current:
        return False
    return slot == physical_slot(row, capacity, node)


def prefix_transition(
    prior_step: int,
    next_step: int,
    old_length: int,
    prefix_length: int,
    next_length: int,
    remapped: int,
    overwritten: int,
) -> bool:
    if prior_step >= next_step:
        return False
    if old_length != prefix_length:
        return False
    if old_length > next_length:
        return False
    if remapped != 0:
        return False
    return overwritten == 0


def write_permitted(
    producer: int, current: int, refs: int, member: int, frozen: int
) -> bool:
    if producer != current:
        return False
    if refs != 1:
        return False
    if member != 1:
        return False
    return frozen == 0


def cow_cell(
    source_page: int, target_page: int, before: int, retained: int, copied: int
) -> bool:
    if source_page == target_page:
        return False
    if before != retained:
        return False
    return before == copied


def page_reusable(refs: int, previous: int, proposed: int) -> bool:
    if refs != 0:
        return False
    return (_u64(previous)) + 1 == (_u64(proposed))


def reference_valid(
    tag: int, current: int, refs: int, member: int, joining: int
) -> bool:
    if tag != current:
        return False
    if refs == 0:
        return False
    return (_u64(member)) + (_u64(joining)) == 1


def accepted_edge(live: int, child: int, parent_code: int, previous_code: int) -> bool:
    if not (0 < live):
        raise ValueError("accepted_edge outside Rattle preconditions")
    if child >= live:
        return False
    if parent_code > child:
        return False
    return parent_code == previous_code


def resolution_complete(accepted: int, copies: int) -> bool:
    if accepted == 0:
        return copies == 0
    return copies == 1


def round_action(
    owner: int, actor: int, current: int, tag: int, phase: int, action: int
) -> bool:
    if not ((phase <= 2) and (action < 2)):
        raise ValueError("round_action outside Rattle preconditions")
    if owner != actor:
        return False
    if current != tag:
        return False
    return phase == action


def owner_stamp(known: int, refs: int, previous: int, proposed: int) -> int:
    if refs > 0:
        return 4294967296
    if known == 0:
        return _u64(proposed)
    if known == 1:
        if (_u64(previous)) + 1 == (_u64(proposed)):
            return (_u64(previous)) + 1
    return 4294967296


def owner_refs(
    action: int, tag: int, current: int, refs: int, member: int, frozen: int
) -> int:
    if tag != current:
        return 4294967296
    if action == 0:
        if (_u64(refs)) + (_u64(member)) == 0:
            return 1
        return 4294967296
    if refs < 1:
        return 4294967296
    if action == 1:
        if member == 0:
            return (_u64(refs)) + 1
        return 4294967296
    if member != 1:
        return 4294967296
    if action == 2:
        return (_u64(refs)) - 1
    if action == 3:
        return _u64(refs)
    if action == 4:
        if refs == 1:
            if frozen == 0:
                return 1
    return 4294967296


def owner_frozen(action: int, frozen: int) -> int:
    if action < 2:
        return action
    return frozen


def owner_member(action: int, actor: int, tracked: int, prior: int) -> int:
    if actor == tracked:
        if action <= 1:
            return 1
        if action == 2:
            return 0
    if action == 0:
        return 0
    return prior


def strictly_newer(previous: int, proposed: int) -> bool:
    return previous < proposed


def extend_path(live: int, child: int, parent_code: int, previous_code: int) -> int:
    if not (0 < live):
        raise ValueError("extend_path outside Rattle preconditions")
    if accepted_edge(live, child, parent_code, previous_code):
        return child + 1
    return 0


def advance_round(phase: int, action: int, code: int) -> int:
    if not ((phase <= 2) and (action < 2)):
        raise ValueError("advance_round outside Rattle preconditions")
    if phase != action:
        return 3
    if phase == 0:
        if code == 0:
            return 2
        return 1
    if code == 0:
        return 3
    return 2


def selected_slot(row: int, capacity: int, code: int) -> int:
    if not ((0 < code) and (code <= capacity)):
        raise ValueError("selected_slot outside Rattle preconditions")
    return physical_slot(row, capacity, code - 1)


def slot_in_draft(row: int, capacity: int, live: int, slot: int) -> bool:
    if not ((0 < live) and (live <= capacity)):
        raise ValueError("slot_in_draft outside Rattle preconditions")
    base = wide_product(row, capacity)
    if slot < base:
        return False
    return slot - base < (_u64(live))


def commit_copy(
    phase: int,
    code: int,
    row: int,
    capacity: int,
    live: int,
    owner: int,
    actor: int,
    current: int,
    tag: int,
    source: int,
    slot: int,
) -> int:
    if not ((phase <= 2) and (0 < live) and (live <= capacity)):
        raise ValueError("commit_copy outside Rattle preconditions")
    if code == 0:
        return 3
    if code > live:
        return 3
    if not round_action(owner, actor, current, tag, phase, 1):
        return 3
    if source != current:
        return 3
    if slot != selected_slot(row, capacity, code):
        return 3
    return advance_round(phase, 1, code)


def prefix_extent(length: int, base: int, size: int) -> int:
    if not ((base < length) and (0 < size)):
        raise ValueError("prefix_extent outside Rattle preconditions")
    remaining = length - base
    if remaining < size:
        return remaining
    return size


def prefix_remap_total(
    prior_count: int, old_page: int, new_page: int, present: int
) -> int:
    if not (present <= 1):
        raise ValueError("prefix_remap_total outside Rattle preconditions")
    if present == 0:
        return (_u64(prior_count)) + 1
    if old_page != new_page:
        return (_u64(prior_count)) + 1
    return _u64(prior_count)


def prefix_hit_total(prior_count: int, start: int, stop: int, cached: int) -> int:
    if not (start < stop):
        raise ValueError("prefix_hit_total outside Rattle preconditions")
    if start >= cached:
        return _u64(prior_count)
    if stop <= cached:
        return (_u64(prior_count)) + (_u64(stop - start))
    return (_u64(prior_count)) + (_u64(cached - start))


def prefix_earlier(
    prior_step: int, prior_index: int, candidate_step: int, candidate_index: int
) -> bool:
    if candidate_step < prior_step:
        return True
    if candidate_step > prior_step:
        return False
    return candidate_index < prior_index


def consume_record(
    cursor: int,
    total: int,
    position: int,
    planned_step: int,
    actual_step: int,
    planned_width: int,
    actual_width: int,
) -> int:
    if cursor >= total:
        return 0
    if cursor != position:
        return 0
    if planned_step != actual_step:
        return 0
    if planned_width != actual_width:
        return 0
    return cursor + 1


def owner_issue(
    action: int, known: int, tag: int, current: int, refs: int, member: int, frozen: int
) -> int:
    if not ((action <= 4) and (known <= 1) and (member <= 1) and (frozen <= 1)):
        raise ValueError("owner_issue outside Rattle preconditions")
    if known == 0:
        if action == 0:
            return 0
        return 8
    if action == 0:
        if (_u64(current)) + 1 < (_u64(tag)):
            return 8
        if refs != 0:
            return 1
        if tag <= current:
            return 2
        return 0
    if tag < current:
        if action == 4:
            return 3
        return 2
    if tag > current:
        return 8
    if refs == 0:
        return 4
    if action == 1:
        if member == 1:
            return 5
        if refs == 4294967295:
            return 8
        return 0
    if member == 0:
        return 6
    if action == 4:
        if refs > 1:
            return 7
        if frozen == 1:
            return 7
    return 0


def cow_issue(before: int, retained: int, copied: int) -> int:
    if before != retained:
        return 1
    if before != copied:
        return 2
    return 0


def owner_post(
    action: int,
    old_refs: int,
    old_member: int,
    old_frozen: int,
    refs: int,
    member: int,
    frozen: int,
) -> bool:
    if not ((action <= 4) and (old_member <= 1) and (old_frozen <= 1)):
        raise ValueError("owner_post outside Rattle preconditions")
    if (_u64(old_refs)) + (_u64(member)) != (_u64(refs)) + (_u64(old_member)):
        return False
    if member > refs:
        return False
    if member > 1:
        return False
    if frozen > 1:
        return False
    if refs > 1:
        if frozen == 0:
            return False
    if action < 2:
        return frozen == action
    return frozen == old_frozen


def detach_commit(
    source: int,
    target: int,
    from_actor: int,
    to_actor: int,
    old_refs: int,
    left: int,
    source_bit: int,
    dest_refs: int,
    dest_bit: int,
    dest_frozen: int,
    words: int,
    verified: int,
) -> bool:
    if source == target:
        return False
    if from_actor != to_actor:
        return False
    if (_u64(old_refs)) != (_u64(left)) + 1:
        return False
    if source_bit != 0:
        return False
    if dest_refs != 1:
        return False
    if dest_bit != 1:
        return False
    if dest_frozen != 0:
        return False
    if words == 0:
        return False
    return verified == words


def open_round(
    known: int,
    phase: int,
    previous: int,
    proposed: int,
    row: int,
    pool_width: int,
    width: int,
    live: int,
) -> int:
    if width != pool_width:
        return 18446744073709551615
    if live == 0:
        return 18446744073709551615
    if live > width:
        return 18446744073709551615
    if known == 0:
        if phase != 0:
            return 18446744073709551615
        if previous != 0:
            return 18446744073709551615
        return wide_product(row, width)
    if known != 1:
        return 18446744073709551615
    if phase != 2:
        return 18446744073709551615
    if not strictly_newer(previous, proposed):
        return 18446744073709551615
    return wide_product(row, width)


def draft_parent(live: int, child: int, parent_code: int) -> bool:
    if child >= live:
        return False
    return parent_code <= child


def finish_round(phase: int, code: int, accepted: int, copies: int) -> bool:
    if phase != 2:
        return False
    if accepted > code:
        return False
    if accepted == 0:
        if code != 0:
            return False
        return copies == 0
    return copies == 1


def draft_location(row: int, width: int, live: int, slot: int) -> int:
    if not ((0 < live) and (live <= width)):
        raise ValueError("draft_location outside Rattle preconditions")
    base = wide_product(row, width)
    if slot < base:
        return 0
    offset = slot - base
    if offset >= (_u64(width)):
        return 0
    if offset >= (_u64(live)):
        return 4294967296
    return offset + 1


def path_seen(prior: int, code: int, observed: int) -> bool:
    if not ((prior <= 1) and (0 < code) and (0 < observed)):
        raise ValueError("path_seen outside Rattle preconditions")
    if prior == 1:
        return True
    return code == observed


def round_issue(
    base: int,
    row: int,
    width: int,
    owner: int,
    actor: int,
    current: int,
    tag: int,
    phase: int,
    action: int,
    code: int,
) -> int:
    if not ((0 < width) and (phase <= 2) and (action <= 3)):
        raise ValueError("round_issue outside Rattle preconditions")
    if base != wide_product(row, width):
        return 1
    if action == 3:
        if tag <= current:
            return 2
        if phase != 2:
            return 3
        return 0
    if tag < current:
        return 2
    if tag > current:
        return 3
    if owner != actor:
        return 4
    if action == 0:
        if phase != 0:
            return 5
        return 0
    if action == 2:
        if phase != 2:
            return 3
        return 0
    if phase == 2:
        if code == 0:
            return 7
        return 6
    if phase == 0:
        return 3
    if code == 0:
        return 3
    return 0


def edge_issue(live: int, child: int, parent_code: int, previous_code: int) -> int:
    if child >= live:
        return 1
    if parent_code > child:
        return 2
    if parent_code != previous_code:
        return 2
    return 0


def copy_issue(
    code: int, observed: int, seen: int, current: int, known: int, source: int
) -> int:
    if not ((observed <= 4294967296) and (seen <= 1) and (known <= 1)):
        raise ValueError("copy_issue outside Rattle preconditions")
    if code == 0:
        if observed == 0:
            return 5
        if observed == 4294967296:
            return 5
        return 4
    if observed == 0:
        return 1
    if observed == 4294967296:
        return 2
    if observed != (_u64(code)):
        if seen == 1:
            return 3
        return 4
    if known == 0:
        return 6
    if source < current:
        return 7
    if source > current:
        return 8
    return 0


def prefix_protected(prior: int, prefix: int, logical: int, size: int) -> int:
    if not ((0 < size) and (prior <= size)):
        raise ValueError("prefix_protected outside Rattle preconditions")
    base = wide_product(logical, size)
    if base >= (_u64(prefix)):
        return prior
    current = prefix_extent(prefix, _u32(base), size)
    if current <= prior:
        return prior
    return current


def prefix_mapped(
    position: int,
    start: int,
    end: int,
    logical: int,
    size: int,
    offset: int,
    page: int,
    blocks: int,
    protected: int,
    slot: int,
) -> bool:
    if position < start:
        return False
    if position >= end:
        return False
    if offset < protected:
        return False
    if offset >= size:
        return False
    if page >= blocks:
        return False
    if slot >= wide_product(blocks, size):
        return False
    if physical_slot(logical, size, offset) != (_u64(position)):
        return False
    return slot == physical_slot(page, size, offset)


def prefix_ordered(prior: int, next: int) -> bool:
    return prior < next


def prefix_diagnosis(old_length: int, prefix: int, remaps: int, hits: int) -> int:
    if old_length != prefix:
        return 1
    if remaps > 0:
        return 2
    if hits > 0:
        return 3
    return 0


def planned_row(
    prior: int,
    owner: int,
    actor: int,
    start: int,
    end: int,
    observed_start: int,
    observed_end: int,
) -> int:
    if owner != actor:
        return 4294967296
    if start != observed_start:
        return 4294967296
    if end != observed_end:
        return 4294967296
    if start > end:
        return 4294967296
    next = (_u64(prior)) + (_u64(end - start))
    if next >= 4294967296:
        return 4294967296
    return next


def event_order(previous: int, current: int, consecutive: int) -> bool:
    if not (consecutive <= 1):
        raise ValueError("event_order outside Rattle preconditions")
    if consecutive == 1:
        return (_u64(previous)) + 1 == (_u64(current))
    return previous <= current


def snapshot_extent(
    planned: int, declared: int, initial: int, retained: int, copied: int
) -> bool:
    if planned == 0:
        return False
    if planned != declared:
        return False
    if planned != initial:
        return False
    if planned != retained:
        return False
    return planned == copied


def layout_inside(rows: int, active: int, pitch: int, storage: int) -> bool:
    if not ((0 < rows) and (0 < active) and (0 < pitch)):
        raise ValueError("layout_inside outside Rattle preconditions")
    start = wide_product(rows - 1, pitch)
    return start + (_u64(active)) <= storage


def layout_last_safe(pitch: int, bits: int) -> int:
    if not ((0 < pitch) and ((bits == 32) or (bits == 64))):
        raise ValueError("layout_last_safe outside Rattle preconditions")
    divisor = _u64(pitch)
    if bits == 32:
        return 2147483647 // divisor
    return 9223372036854775807 // divisor


def layout_first(rows: int, stride: int, pitch: int, bits: int) -> int:
    if not (
        (0 < rows) and (0 < stride) and (0 < pitch) and ((bits == 32) or (bits == 64))
    ):
        raise ValueError("layout_first outside Rattle preconditions")
    if rows == 1:
        return 0
    if stride != pitch:
        return 1
    safe = layout_last_safe(pitch, bits)
    if safe >= (_u64(rows - 1)):
        return 0
    return (_u32(safe)) + 1


def layout_kind(rows: int, stride: int, pitch: int, bits: int, storage: int) -> int:
    if not (
        (0 < rows) and (0 < stride) and (0 < pitch) and ((bits == 32) or (bits == 64))
    ):
        raise ValueError("layout_kind outside Rattle preconditions")
    if rows == 1:
        return 0
    if stride != pitch:
        if not product_fits(_u64(pitch), bits):
            return 3
        if (_u64(pitch)) >= storage:
            return 2
        return 1
    if product_fits(wide_product(rows - 1, pitch), bits):
        return 0
    return 3


def layout_boundary(pitch: int, bits: int, first: int) -> bool:
    if not ((0 < pitch) and (0 < first) and ((bits == 32) or (bits == 64))):
        raise ValueError("layout_boundary outside Rattle preconditions")
    if not product_fits(wide_product(first - 1, pitch), bits):
        return False
    return not product_fits(wide_product(first, pitch), bits)


def ticket_step(
    phase: int,
    action: int,
    owner: int,
    actor: int,
    page: int,
    block: int,
    issued_tag: int,
    tag: int,
) -> int:
    if not ((phase <= 3) and (0 < action) and (action <= 3)):
        raise ValueError("ticket_step outside Rattle preconditions")
    if action == 1:
        if phase != 0:
            return 4
        return 1
    if phase == 0:
        return 5
    if owner != actor:
        return 6
    if page != block:
        return 7
    if issued_tag != tag:
        return 8
    if phase == 2:
        if action == 2:
            return 9
        return 10
    if phase == 3:
        if action == 2:
            return 11
        return 12
    return action


def ticket_count(action: int, pending: int) -> int:
    if not ((0 < action) and (action <= 3)):
        raise ValueError("ticket_count outside Rattle preconditions")
    if action == 1:
        return (_u64(pending)) + 1
    if pending == 0:
        return 4294967296
    return (_u64(pending)) - 1


def ticket_fence(source_pending: int, target_pending: int) -> int:
    if source_pending != 0:
        return 1
    if target_pending != 0:
        return 2
    return 0


def ticket_link(
    phase: int,
    action: int,
    ticket: int,
    issued_ticket: int,
    event_index: int,
    issued_index: int,
) -> int:
    if not ((phase <= 3) and (0 < action) and (action <= 3)):
        raise ValueError("ticket_link outside Rattle preconditions")
    if ticket != issued_ticket:
        return 4294967296
    if action == 1:
        if phase != 0:
            return 4294967296
        if event_index != issued_index:
            return 4294967296
        return _u64(issued_index)
    if phase != 1:
        return 4294967296
    if issued_index >= event_index:
        return 4294967296
    return _u64(issued_index)


def lease_guard(
    mode: int, current: int, tag: int, refs: int, pending: int, after: int
) -> bool:
    if not (mode <= 5):
        raise ValueError("lease_guard outside Rattle preconditions")
    if mode <= 2:
        if ticket_fence(pending, after) != 0:
            return False
        if mode <= 1:
            return owner_stamp(mode, refs, current, tag) == _u64(tag)
        if refs == 0:
            return False
        return tag == current
    if refs != 1:
        return False
    if tag != current:
        return False
    return ticket_count(mode - 2, pending) == _u64(after)


def page_chain(
    prior: int,
    previous_block: int,
    block: int,
    previous: int,
    position: int,
    current: int,
    tag: int,
    refs: int,
    pending: int,
    after: int,
    mode: int,
) -> int:
    if not (mode <= 5):
        raise ValueError("page_chain outside Rattle preconditions")
    if previous_block != block:
        return 18446744073709551615
    if previous >= position:
        return 18446744073709551615
    if prior != (_u64(current)) * 4294967296 + (_u64(pending)):
        return 18446744073709551615
    if mode == 0:
        if previous != 0:
            return 18446744073709551615
        if prior != 0:
            return 18446744073709551615
    elif previous == 0:
        return 18446744073709551615
    if not lease_guard(mode, current, tag, refs, pending, after):
        return 18446744073709551615
    return (_u64(tag)) * 4294967296 + (_u64(after))


def ticket_span(
    receipt: int,
    phase: int,
    action: int,
    ticket: int,
    issued_ticket: int,
    position: int,
    issued: int,
    owner: int,
    actor: int,
    page: int,
    block: int,
    issued_tag: int,
    tag: int,
) -> int:
    if not ((phase <= 3) and (0 < action) and (action <= 3)):
        raise ValueError("ticket_span outside Rattle preconditions")
    if issued == 0:
        return 18446744073709551615
    if issued == 4294967295:
        return 18446744073709551615
    origin = ticket_link(phase, action, ticket, issued_ticket, position, issued)
    if origin >= 4294967296:
        return 18446744073709551615
    if ticket_step(phase, action, owner, actor, page, block, issued_tag, tag) != action:
        return 18446744073709551615
    stamp = (_u64(issued)) * 4294967296 + (_u64(issued_ticket))
    if action == 1:
        if receipt != 0:
            return 18446744073709551615
        return stamp
    if receipt != stamp:
        return 18446744073709551615
    return 1


def collective(
    cursor: int,
    ordinal: int,
    key: int,
    planned: int,
    words: int,
    count: int,
    dtype: int,
    reference: int,
) -> int:
    if cursor != ordinal:
        return 0
    if key != planned:
        return 0
    if words == 0:
        return 0
    if words != count:
        return 0
    if dtype != reference:
        return 0
    return (_u64(cursor)) + 1


def flight(state: int, epoch: int, action: int, token: int) -> int:
    if not ((0 < action) and (action <= 3) and (0 < token)):
        raise ValueError("flight outside Rattle preconditions")
    if epoch == 4294967295:
        return 18446744073709551615
    idle = (_u64(epoch)) * 4294967296
    live = idle + (_u64(token))
    if action == 2:
        if state != live:
            return 18446744073709551615
        return idle + 4294967296
    if state != idle:
        return 18446744073709551615
    if action == 3:
        return idle
    return live


def joined(expected: int, observed: int) -> bool:
    if expected == 0:
        return False
    return expected == observed


def prefix_entry(step: int, length: int) -> int:
    return (_u64(step)) * 4294967296 + (_u64(length))


def prefix_chain(
    prior: int,
    owner: int,
    actor: int,
    earlier: int,
    step: int,
    length: int,
    covered: int,
    prefix: int,
    end: int,
    changes: int,
    hits: int,
) -> int:
    if prior != prefix_entry(earlier, length):
        return prior
    if owner != actor:
        return prior
    if length != covered:
        return prior
    if not prefix_transition(earlier, step, length, prefix, end, changes, hits):
        return prior
    return prefix_entry(step, end)


def round_chain(
    prior: int,
    previous_row: int,
    row: int,
    last: int,
    position: int,
    current: int,
    tag: int,
    owner: int,
    actor: int,
    mode: int,
    code: int,
) -> int:
    if not (mode <= 2):
        raise ValueError("round_chain outside Rattle preconditions")
    if previous_row != row:
        return 18446744073709551615
    if last >= position:
        return 18446744073709551615
    if code >= 4294967294:
        return 18446744073709551615
    base = (_u64(current)) * 4294967296
    if mode == 0:
        if last == 0:
            if prior != 0:
                return 18446744073709551615
        else:
            if prior != base + 4294967294:
                return 18446744073709551615
            if not strictly_newer(current, tag):
                return 18446744073709551615
        return (_u64(tag)) * 4294967296
    if last == 0:
        return 18446744073709551615
    if tag != current:
        return 18446744073709551615
    if owner != actor:
        return 18446744073709551615
    if mode == 1:
        if prior != base:
            return 18446744073709551615
        if code == 0:
            return base + 4294967294
        return base + (_u64(code))
    if code == 0:
        return 18446744073709551615
    if prior != base + (_u64(code)):
        return 18446744073709551615
    return base + 4294967294


def scatter_route(
    active: int, slot: int, slots: int, width: int, lane: int, observed: int
) -> int:
    if not ((active <= 1) and (lane < width)):
        raise ValueError("scatter_route outside Rattle preconditions")
    if active == 0:
        if observed == 18446744073709551615:
            return 0
        return 2
    if slot >= slots:
        return 1
    if observed == 18446744073709551615:
        return 3
    if physical_slot(slot, width, lane) != observed:
        return 4
    return 0


def scatter_claim(prior: int, source: int, value: int) -> int:
    if not (source < 4294967294):
        raise ValueError("scatter_claim outside Rattle preconditions")
    if prior != 0:
        return 18446744073709551615
    return ((_u64(source)) + 1) * 4294967296 + (_u64(value))


def scatter_word(
    receipt: int, address: int, target: int, source: int, value: int, before: int
) -> int:
    if not (source < 4294967294):
        raise ValueError("scatter_word outside Rattle preconditions")
    if receipt == 0:
        return _u64(before)
    if address != target:
        return 4294967296
    if receipt != scatter_claim(0, source, value):
        return 4294967296
    return _u64(value)


def scatter_effect(
    receipt: int,
    address: int,
    target: int,
    source: int,
    value: int,
    before: int,
    observed: int,
) -> int:
    if not (source < 4294967294):
        raise ValueError("scatter_effect outside Rattle preconditions")
    expected = scatter_word(receipt, address, target, source, value, before)
    if expected == 4294967296:
        return 3
    if expected == _u64(observed):
        return 0
    if receipt == 0:
        return 2
    return 1


def sched_phase(phase: int, op: int) -> int:
    if not ((phase <= 3) and (op <= 10)):
        raise ValueError("sched_phase outside Rattle preconditions")
    if op == 0:
        if phase == 0:
            return 1
        return 4
    if op == 2:
        if phase == 2:
            return 1
        return 4
    if phase != 1:
        return 4
    if op == 1:
        return 2
    if op == 3:
        return 3
    return 1


def sched_fence(op: int, held: int, pending: int) -> bool:
    if not (op <= 3):
        raise ValueError("sched_fence outside Rattle preconditions")
    if pending != 0:
        return False
    if held == 0:
        return True
    if op == 0:
        return False
    return op < 3


def capture_position(
    cursor: int, planned: int, recorded: int, observed: int, sealed: int
) -> int:
    if cursor >= sealed:
        return 0
    if planned != cursor:
        return 0
    if recorded != cursor:
        return 0
    if observed != cursor:
        return 0
    return cursor + 1


def capture_field(planned: int, recorded: int, observed: int) -> bool:
    if planned != recorded:
        return False
    return observed == recorded


def kv_epoch(previous: int, tag: int, fresh: int) -> int:
    if not (fresh <= 1):
        raise ValueError("kv_epoch outside Rattle preconditions")
    if (_u64(previous)) + (_u64(fresh)) != _u64(tag):
        return 0
    return tag


def kv_refs(op: int, refs: int, member: int, peer: int) -> int:
    if not ((4 <= op) and (op <= 10) and (member <= 1) and (peer <= 1)):
        raise ValueError("kv_refs outside Rattle preconditions")
    if op == 4:
        if refs != 0:
            return 4294967296
        if member != 0:
            return 4294967296
        return 1
    if refs == 0:
        return 4294967296
    if member == 0:
        return 4294967296
    if op == 5:
        if peer != 0:
            return 4294967296
        return (_u64(refs)) + 1
    if op == 10:
        return (_u64(refs)) - 1
    if op == 6:
        return _u64(refs)
    if refs != 1:
        return 4294967296
    return 1


def kv_pending(op: int, pending: int) -> int:
    if not ((4 <= op) and (op <= 10) and (pending <= 1)):
        raise ValueError("kv_pending outside Rattle preconditions")
    if op == 9:
        if pending == 1:
            return 0
        return 2
    if pending == 1:
        return 2
    if op == 8:
        return 1
    return 0


def sched_commit(phase: int, op: int, held: int, pending: int, observed: int) -> bool:
    if not ((phase <= 3) and (op <= 3)):
        raise ValueError("sched_commit outside Rattle preconditions")
    next = sched_phase(phase, op)
    if next == 4:
        return False
    if next != observed:
        return False
    return sched_fence(op, held, pending)


def kv_commit(
    phase: int,
    op: int,
    refs: int,
    member: int,
    peer: int,
    pending: int,
    after_phase: int,
    after_refs: int,
    after_pending: int,
) -> bool:
    if not (
        (phase <= 3)
        and (4 <= op)
        and (op <= 10)
        and (member <= 1)
        and (peer <= 1)
        and (pending <= 1)
    ):
        raise ValueError("kv_commit outside Rattle preconditions")
    next = sched_phase(phase, op)
    if next == 4:
        return False
    if next != after_phase:
        return False
    count = kv_refs(op, refs, member, peer)
    if count != _u64(after_refs):
        return False
    remaining = kv_pending(op, pending)
    if remaining == 2:
        return False
    return remaining == after_pending


def kv_visible(op: int, generation: int, published: int, last: int) -> int:
    if not ((4 <= op) and (op <= 10) and (0 < generation) and (last <= 1)):
        raise ValueError("kv_visible outside Rattle preconditions")
    if op == 4:
        return 0
    if op == 8:
        return 0
    if op == 10:
        if last == 1:
            return 0
    if op == 7:
        return generation
    if op == 9:
        return generation
    return published


def kv_consume(op: int, generation: int, published: int, pending: int) -> bool:
    if not ((4 <= op) and (op <= 10) and (pending <= 1)):
        raise ValueError("kv_consume outside Rattle preconditions")
    if op == 4:
        return True
    if op > 6:
        return True
    if pending != 0:
        return False
    if generation == 0:
        return False
    return generation == published


def kv_origin(op: int, seq: int, prior: int, source: int) -> bool:
    if not ((4 <= op) and (op <= 10)):
        raise ValueError("kv_origin outside Rattle preconditions")
    if op == 4:
        return source == 0
    if op > 6:
        return source == 0
    if prior == 0:
        return False
    if prior > seq:
        return False
    return source == prior


def kv_completion(
    op: int,
    pending: int,
    observed: int,
    actor: int,
    issuer: int,
    block: int,
    issued_block: int,
    tag: int,
    issued_tag: int,
) -> bool:
    if not ((4 <= op) and (op <= 10)):
        raise ValueError("kv_completion outside Rattle preconditions")
    if op == 9:
        if pending == 0:
            return False
        if pending != observed:
            return False
        if actor != issuer:
            return False
        if block != issued_block:
            return False
        return tag == issued_tag
    if pending != 0:
        return False
    if op == 8:
        return observed != 0
    return observed == 0


def attention_visible(q: int, k: int, window: int, valid: int) -> bool:
    if not (valid <= 1):
        raise ValueError("attention_visible outside Rattle preconditions")
    if valid == 0:
        return False
    if k > q:
        return False
    if window == 0:
        return True
    return q - k < window


def memory_race(
    a_start: int,
    a_end: int,
    b_start: int,
    b_end: int,
    write_a: int,
    write_b: int,
    ab: int,
    ba: int,
) -> bool:
    if not (
        (a_start < a_end)
        and (b_start < b_end)
        and (write_a <= 1)
        and (write_b <= 1)
        and (ab <= 1)
        and (ba <= 1)
    ):
        raise ValueError("memory_race outside Rattle preconditions")
    if a_start >= b_end:
        return False
    if b_start >= a_end:
        return False
    if ab != 0:
        return False
    if ba != 0:
        return False
    return write_a + write_b > 0


def quant_bound(a: int, b: int, da: int, db: int) -> int:
    if not (
        (a < 1073741824)
        and (b < 1073741824)
        and (da < 1073741824)
        and (db < 1073741824)
        and (a * db + b * da + da * db < 18446744073709551616)
    ):
        raise ValueError("quant_bound outside Rattle preconditions")
    return wide_product(a, db) + wide_product(b, da) + wide_product(da, db)


def quorum(members: int, votes: int) -> bool:
    if votes > members:
        return False
    return members - votes < votes


def replica_ack(
    term: int, incoming: int, base: int, index: int, live: int, matches: int
) -> bool:
    if not ((live <= 1) and (matches <= 1)):
        raise ValueError("replica_ack outside Rattle preconditions")
    if term == 0:
        return False
    if incoming != term:
        return False
    if live == 0:
        return False
    if matches == 0:
        return False
    return (_u64(base)) + 1 == _u64(index)


def recover_tip(term: int, incoming: int, tip: int, length: int, common: int) -> bool:
    if term == 0:
        return False
    if term != incoming:
        return False
    if length != tip:
        return False
    return common == tip


def queue_budget(ahead: int, period: int, age: int) -> int:
    if not ((age < period) and (ahead < 4294967295)):
        raise ValueError("queue_budget outside Rattle preconditions")
    return wide_product(ahead + 1, period) - (_u64(age))


def queue_head(oldest: int, selected: int, period: int, age: int) -> bool:
    if not ((0 < oldest) and (age < period)):
        raise ValueError("queue_head outside Rattle preconditions")
    if selected == 0:
        return age + 1 < period
    return selected == oldest


DECISIONS: dict[str, Callable[..., int | bool]] = {
    "advance": advance_round,
    "attention_visible": attention_visible,
    "capture_field": capture_field,
    "capture_position": capture_position,
    "collective": collective,
    "commit": commit_copy,
    "conflict": prefix_conflict,
    "consume": consume_record,
    "copy": copy_matches,
    "copy_issue": copy_issue,
    "cow": cow_cell,
    "cow_issue": cow_issue,
    "detach_commit": detach_commit,
    "diagnosis": prefix_diagnosis,
    "draft_parent": draft_parent,
    "earlier": prefix_earlier,
    "edge": accepted_edge,
    "edge_issue": edge_issue,
    "event_order": event_order,
    "extend": extend_path,
    "extent": prefix_extent,
    "finish_round": finish_round,
    "flight": flight,
    "generation": generation_matches,
    "hits": prefix_hit_total,
    "joined": joined,
    "kv_commit": kv_commit,
    "kv_completion": kv_completion,
    "kv_consume": kv_consume,
    "kv_epoch": kv_epoch,
    "kv_origin": kv_origin,
    "kv_pending": kv_pending,
    "kv_refs": kv_refs,
    "kv_visible": kv_visible,
    "layout_boundary": layout_boundary,
    "layout_first": layout_first,
    "layout_inside": layout_inside,
    "layout_kind": layout_kind,
    "layout_last_safe": layout_last_safe,
    "lease_guard": lease_guard,
    "live_slot": slot_in_draft,
    "location": draft_location,
    "mapped": prefix_mapped,
    "memory_race": memory_race,
    "newer": strictly_newer,
    "open_round": open_round,
    "ordered": prefix_ordered,
    "overlap": prefix_overlap,
    "owner_frozen": owner_frozen,
    "owner_issue": owner_issue,
    "owner_member": owner_member,
    "owner_post": owner_post,
    "owner_refs": owner_refs,
    "owner_stamp": owner_stamp,
    "page": same_slot,
    "page_chain": page_chain,
    "path_seen": path_seen,
    "planned_row": planned_row,
    "prefix_chain": prefix_chain,
    "prefix_entry": prefix_entry,
    "protect": prefix_protected,
    "quant_bound": quant_bound,
    "queue_budget": queue_budget,
    "queue_head": queue_head,
    "quorum": quorum,
    "recover_tip": recover_tip,
    "reference": reference_valid,
    "remaps": prefix_remap_total,
    "replica_ack": replica_ack,
    "resolution": resolution_complete,
    "reusable": page_reusable,
    "round": round_action,
    "round_chain": round_chain,
    "round_issue": round_issue,
    "scatter_claim": scatter_claim,
    "scatter_effect": scatter_effect,
    "scatter_route": scatter_route,
    "scatter_word": scatter_word,
    "sched_commit": sched_commit,
    "sched_fence": sched_fence,
    "sched_phase": sched_phase,
    "select": selected_slot,
    "slot": physical_slot,
    "snapshot_extent": snapshot_extent,
    "ticket_count": ticket_count,
    "ticket_fence": ticket_fence,
    "ticket_link": ticket_link,
    "ticket_span": ticket_span,
    "ticket_step": ticket_step,
    "transition": prefix_transition,
    "writable": write_permitted,
}

WIDE_RESULTS = {
    "collective",
    "flight",
    "hits",
    "kv_refs",
    "layout_last_safe",
    "location",
    "open_round",
    "owner_refs",
    "owner_stamp",
    "page_chain",
    "planned_row",
    "prefix_chain",
    "prefix_entry",
    "quant_bound",
    "queue_budget",
    "remaps",
    "round_chain",
    "scatter_claim",
    "scatter_word",
    "select",
    "slot",
    "ticket_count",
    "ticket_link",
    "ticket_span",
}
WIDE_ARGS: dict[str, tuple[int, ...]] = {
    "commit": (10,),
    "copy": (5,),
    "copy_issue": (1,),
    "flight": (0,),
    "layout_inside": (3,),
    "layout_kind": (4,),
    "live_slot": (3,),
    "location": (3,),
    "mapped": (9,),
    "ordered": (0, 1),
    "page_chain": (0,),
    "prefix_chain": (0,),
    "round_chain": (0,),
    "round_issue": (0,),
    "scatter_claim": (0,),
    "scatter_effect": (0,),
    "scatter_route": (5,),
    "scatter_word": (0,),
    "ticket_span": (0,),
}
