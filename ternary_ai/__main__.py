"""CLI entry point for `python -m ternary_ai`."""

from __future__ import annotations

import sys


def main() -> int:
    import os

    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "max_split_size_mb:64,garbage_collection_threshold:0.55",
    )
    from ternary_ai.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    sys.exit(main())
