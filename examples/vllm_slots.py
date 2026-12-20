"""Run two pinned vLLM Triton kernels with one full-attention group."""

import ast
import hashlib
from functools import lru_cache

import torch
import triton
import triton.language as tl

_FILES = {
    "buffer_utils.py": (
        "fe4b47b28a8bd9de8c1e3e0b9ec8d061419b2775a765350db464803ae2cda6e0",
        {"_load_ptr"},
    ),
    "block_table.py": (
        "706dc3338069087e9b26cd80d20df40ca6371eac550965647094582c0086ec20",
        {"_gather_block_tables_kernel", "_compute_slot_mappings_kernel"},
    ),
}


@lru_cache(maxsize=1)
def _kernels(source):
    # Compile only the selected definitions. Keep their original filename
    # and line numbers for Triton's source inspection.
    namespace = {"triton": triton, "tl": tl, "__name__": __name__}
    for filename, (digest, names) in _FILES.items():
        path = source / filename
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(
                f"unexpected {filename} revision, see docs/model-replay.md"
            )
        tree = ast.parse(data)
        tree.body = [
            fn
            for fn in tree.body
            if isinstance(fn, ast.FunctionDef) and fn.name in names
        ]
        if len(tree.body) != len(names):
            raise ValueError("expected vLLM kernel definitions")
        exec(compile(tree, str(path), "exec"), namespace)
    return namespace["_gather_block_tables_kernel"], namespace[
        "_compute_slot_mappings_kernel"
    ]


def map_slots(table, length, page, source):
    """Exercise request reordering and padding with real, live tensor pointers."""
    batch, columns = table.shape
    if (
        table.dtype != torch.int32
        or batch < 1
        or length < 1
        or (length + page - 1) // page != columns
    ):
        raise ValueError("expected a dense full-attention page table")
    gather, mapping = _kernels(source)
    device = table.device
    total = length * batch
    stored = table.flip(0).contiguous()
    gathered = table.new_full((batch + 1, columns), -1)
    slots = torch.full((total + 8,), -2, device=device, dtype=torch.int64)
    idx = torch.arange(batch - 1, -1, -1, dtype=torch.int32, device=device)
    starts = torch.arange(batch + 1, dtype=torch.int32, device=device) * length
    positions = torch.arange(length, device=device).repeat(batch)
    src = torch.tensor([stored.data_ptr()], dtype=torch.uint64, device=device)
    dst = torch.tensor([gathered.data_ptr()], dtype=torch.uint64, device=device)
    strides = torch.tensor([columns], device=device)
    widths = table.new_full((batch,), columns)
    sizes = table.new_tensor([page])
    enabled = torch.tensor([True], dtype=torch.bool, device=device)
    gather[(1, batch + 1)](
        idx,
        src,
        dst,
        strides,
        widths,
        batch,
        batch,
        table.new_zeros(batch),
        table.new_zeros(1),
        sizes,
        MASK_SLIDING_WINDOW=False,
        BLOCK_SIZE=1024,
    )
    mapping[(1, batch + 1)](
        slots.numel(),
        idx,
        starts,
        positions,
        src,
        strides,
        sizes,
        enabled,
        enabled,
        slots,
        slots.numel(),
        0,
        CP_SIZE=1,
        CP_INTERLEAVE=1,
        PAD_ID=-1,
        TRITON_BLOCK_SIZE=1024,
    )
    if gathered[-1].any() or (slots[total:] != -1).any():
        raise RuntimeError("unexpected vLLM graph padding")
    return gathered[:batch], slots[:total].view(batch, length)
