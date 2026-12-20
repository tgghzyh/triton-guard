"""Shared setup for the optional Triton examples."""

import argparse
import os
import platform


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--json", action="store_true", help="Print a JSON summary")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Use the Triton CPU interpreter or a CUDA GPU (default)",
    )
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["TRITON_INTERPRET"] = "1"
    elif os.environ.get("TRITON_INTERPRET", "0") != "0":
        parser.error("Unset TRITON_INTERPRET for CUDA or choose --device cpu.")
    return args


def load_backend(device=None):
    try:
        import torch
        import triton
        import triton.language as tl
    except ImportError as exc:
        raise SystemExit(
            "This example needs PyTorch and Triton. See examples/README.md."
        ) from exc
    if device == "cuda" and (not torch.cuda.is_available() or not torch.version.cuda):
        raise SystemExit("CUDA is unavailable. Try --device cpu for the interpreter.")
    return torch, triton, tl


def metadata(device):
    torch, triton, _ = load_backend(device)
    info = {
        "device": device,
        "interpreter": device == "cpu",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda": torch.version.cuda,
        },
    }
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name()
    return info
