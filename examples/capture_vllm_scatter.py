"""Record synthetic cache writes on one GPU selected via CUDA_VISIBLE_DEVICES."""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    # Keep the checkout script usable without installing the package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from triton_guard.vllm_scatter import _options, run_vllm_scatter

    parser = argparse.ArgumentParser(description=__doc__)
    _options(parser)
    parser.set_defaults(legacy=True)
    raise SystemExit(run_vllm_scatter(parser.parse_args()))
