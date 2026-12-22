"""Exercise PyTorch RoPE and scaled dot product attention with fixed inputs."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from pathlib import Path
from typing import Any

from triton_guard.attention import attention_plans
from triton_guard.sglang_service import _encode


def capture(device: str) -> dict[str, Any]:
    if device not in ("cpu", "cuda"):
        raise ValueError("choose cpu or cuda")
    if device == "cuda" and not re.fullmatch(
        r"(?:[0-9]+|GPU-[a-fA-F0-9-]+)", os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ):
        raise ValueError("isolate one GPU with CUDA_VISIBLE_DEVICES before capture")
    import torch

    if device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("expected exactly one visible GPU")
    torch.set_float32_matmul_precision("highest")
    freq = torch.tensor([1.0, 0.01], device=device, dtype=torch.float32)

    def rotate(x: Any, positions: Any, layout: str) -> Any:
        angles = positions[:, None] * freq
        c, s = angles.cos(), angles.sin()
        if layout == "split":
            a, b = x.chunk(2, dim=-1)
            return torch.cat((a * c - b * s, a * s + b * c), dim=-1)
        a, b = x[:, 0::2], x[:, 1::2]
        return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(1)

    def probabilities(logits: Any, mask: Any) -> Any:
        # Explicit zero-mass policy avoids ever asking softmax for 0 / 0.
        safe = torch.where(
            mask.any(-1, keepdim=True), logits.masked_fill(~mask, -torch.inf), 0.0
        )
        return safe.softmax(-1).masked_fill(~mask, 0.0)

    cases = []
    for plan in attention_plans():
        q, k, v = (
            torch.tensor(plan[x], device=device, dtype=torch.float32)
            for x in ("q", "k", "v")
        )
        qp = torch.arange(q.size(0), device=device) + plan["q0"]
        kp = torch.arange(k.size(0), device=device) + plan["k0"]
        valid = torch.tensor(plan["valid"], device=device, dtype=torch.bool)
        mask = (kp <= qp[:, None]) & valid
        if plan["window"]:
            mask &= kp > qp[:, None] - plan["window"]
        q = rotate(q, qp, plan["layout"])
        k = rotate(k, kp, plan["layout"])
        scores = (q @ k.T) * 0.5
        p = probabilities(scores, mask)
        shifted = probabilities(scores + 8.0, mask)
        output = torch.nn.functional.scaled_dot_product_attention(
            q[None, None], k[None, None], v[None, None], attn_mask=mask, dropout_p=0.0
        )[0, 0]
        cases.append(
            {
                "plan": plan,
                "mask": mask.tolist(),
                "query": q.tolist(),
                "key": k.tolist(),
                "scores": scores.tolist(),
                "probabilities": p.tolist(),
                "shifted_probabilities": shifted.tolist(),
                "weighted": (p @ v).tolist(),
                "shifted_weighted": (shifted @ v).tolist(),
                "output": output.tolist(),
            }
        )
    return {
        "schema": 1,
        "source": "torch",
        "version": str(torch.__version__),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "cuda": str(torch.version.cuda) if device == "cuda" else "none",
        "dtype": "float32",
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("select a new output file in an existing directory")
    try:
        record = capture(args.device)
        data = _encode(record)
        with args.out.open("xb") as stream:
            stream.write(data)
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"PyTorch {record['version']}  {record['device']}  {args.out}  SHA-256 {hashlib.sha256(data).hexdigest()}"
    )


if __name__ == "__main__":
    main()
