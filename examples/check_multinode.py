"""Verify two node-local torchrun evidence directories without importing PyTorch."""

import argparse

from triton_guard.multinode import add_multinode_arguments, run_multinode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_multinode_arguments(parser)
    try:
        return run_multinode(parser.parse_args())
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
