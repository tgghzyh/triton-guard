"""Record bounded CPU or CUDA quantizers and the measured binary64 prefix sums."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from triton_guard.quantization import SCHEMA, samples


def _convert(torch, x, fmt):
    if fmt == "fp8_e4m3fn":
        dtype = getattr(torch, "float8_e4m3fn", None)
        if dtype is None:
            raise ValueError("this PyTorch build has no float8_e4m3fn dtype")
        encoded = x.clamp(-448, 448).to(dtype)
        return encoded.view(torch.uint8), encoded.float()

    # Signed INT4, scale 1/4. Read the dequantized values back from the
    # packed byte tensor to exercise both nibble positions on this device.
    signed = (x * 4).round().clamp(-8, 7).to(torch.int32)
    code = signed.bitwise_and(15)
    packed = (code[::2] | (code[1::2] << 4)).to(torch.uint8)
    raw = torch.stack((packed & 15, packed >> 4), dim=1).flatten().int()
    return packed, ((raw ^ 8) - 8).float() / 4


def capture(device):
    if device == "cuda" and not re.fullmatch(
        r"[0-9]+|(?:GPU|MIG)-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*",
        os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    ):
        raise ValueError("select one assigned GPU via CUDA_VISIBLE_DEVICES")
    import torch

    if device == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.device_count() != 1
    ):
        raise ValueError("expected exactly one visible CUDA device")
    cases = []
    for fmt, (left, right) in samples().items():
        a = torch.tensor(left, device=device, dtype=torch.float32)
        b = torch.tensor(right, device=device, dtype=torch.float32)
        ca, x = _convert(torch, a, fmt)
        cb, y = _convert(torch, b, fmt)
        prefix = torch.cumsum(x.double() * y.double(), dim=0)
        cases.append(
            dict(
                format=fmt,
                left=a.cpu().tolist(),
                right=b.cpu().tolist(),
                left_bytes=ca.cpu().tolist(),
                right_bytes=cb.cpu().tolist(),
                prefix=prefix.cpu().tolist(),
            )
        )
    return dict(
        schema=SCHEMA,
        backend=device,
        torch=str(torch.__version__),
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if os.path.lexists(args.out):
            raise ValueError("choose a new capture filename")
        data = capture(args.device)
        raw = (
            json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
            + "\n"
        ).encode()
        with args.out.open("xb") as stream:
            stream.write(raw)
        print(
            json.dumps(
                {
                    "backend": args.device,
                    "torch": data["torch"],
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        )
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
