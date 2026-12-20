"""Exercise vLLM's actual prepare_attn method on a small CPU fixture."""

from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch

from triton_guard.trace import TraceWriter, read_events, replay
from triton_guard.vllm import capture_vllm

SHA256 = "e82e4b451b30d521818e6f46c7dc418af4c1223fc2c768277698123c2022f447"


def load_method(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError(
            "Unexpected model_runner.py. Check the revision in docs/vllm.md."
        )
    tree = ast.parse(source)
    tree.body = [
        fn
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == "GPUModelRunner"
        for fn in cls.body
        if isinstance(fn, ast.FunctionDef) and fn.name == "prepare_attn"
    ]
    if len(tree.body) != 1:
        raise ValueError("expected one prepare_attn method")
    namespace = {}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["prepare_attn"]


class FullAttentionManager:
    pass


class CpuTables:
    """Stand in for the two device kernels called by prepare_attn."""

    def __init__(self):
        self.pages = torch.tensor([[3, 0], [1, 5]])
        self.stale = False

    def gather_block_tables(self, idx_mapping, num_reqs_padded, num_computed_tokens):
        out = self.pages.new_zeros((num_reqs_padded, self.pages.shape[1]))
        out[: len(idx_mapping)] = self.pages[idx_mapping]
        return (out,)

    def compute_slot_mappings(
        self, idx_mapping, query_start_loc, positions, num_tokens_padded
    ):
        owners = idx_mapping.repeat_interleave(
            query_start_loc.diff()[: len(idx_mapping)]
        )
        pos = positions[: len(owners)]
        slots = pos.new_full((1, num_tokens_padded), -1)
        slots[0, : len(owners)] = self.pages[owners, pos // 4] * 4 + pos % 4
        if self.stale:
            # Request A's old page was 4. Its newly assigned page is 3.
            slots[0, len(owners) - 1] = 16
        return slots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned vLLM model_runner.py")
    parser.add_argument("--out", type=Path, required=True, help="New JSON Lines file")
    args = parser.parse_args()
    runner = type("CpuFixture", (), {"prepare_attn": load_method(args.source)})()
    runner.pcp_manager = None
    runner.dcp_size = 1
    runner.block_tables = CpuTables()
    runner.req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([0, 3]))
    )
    group = SimpleNamespace(
        manager_cls=FullAttentionManager,
        uses_slot_mapping=True,
        block_size=4,
        sliding_window_reach=0,
        host_resident=False,
    )
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[group], num_blocks=8)
    batch = SimpleNamespace(
        req_ids=["B", "A"],
        num_reqs=2,
        num_tokens=4,
        num_reqs_after_padding=3,
        num_tokens_after_padding=8,
        idx_mapping=torch.tensor([1, 0]),
        query_start_loc=torch.tensor([0, 3, 4, 4]),
        positions=torch.tensor([3, 4, 5, 0, 0, 0, 0, 0]),
        seq_lens=torch.tensor([6, 1, 0]),
        fast_prefill=None,
    )
    with TraceWriter(args.out) as writer, capture_vllm(runner, writer.capture):
        runner.prepare_attn(batch)
        runner.block_tables.stale = True
        runner.prepare_attn(batch)

    result = replay(read_events(args.out))
    print(result)
    if (
        result.step,
        result.request,
        result.kind,
        result.result.expected,
        result.result.actual,
    ) != (1, "r1", "slot", 12, 16):
        raise RuntimeError("expected the injected stale-page mismatch")


if __name__ == "__main__":
    main()
