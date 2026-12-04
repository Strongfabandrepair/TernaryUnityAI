"""CLI entry point for `python -m ternary_ai`."""

from __future__ import annotations

import sys


def main() -> int:
    from ternary_ai.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    sys.exit(main())
