#!/usr/bin/env python3
"""Aether CLI launcher: python aether.py <command> ..."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aetherc.cli import main


def _frozen_help_and_pause() -> int:
    """Keep Explorer double-click output readable in the console build."""
    try:
        exit_code = main(["--help"])
    except SystemExit as exc:  # argparse --help exits after printing
        exit_code = int(exc.code or 0)
    if sys.stdin.isatty():
        try:
            input("Press Enter to exit...")
        except EOFError:
            pass
    return exit_code


if __name__ == "__main__":
    if getattr(sys, "frozen", False) and len(sys.argv) == 1:
        raise SystemExit(_frozen_help_and_pause())
    raise SystemExit(main())
