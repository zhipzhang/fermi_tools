"""Top-level command-line interface for ``fermi-tools``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from trackyou import TrackyouError

from . import __version__
from .prep.cli import register_prep_subcommands


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="fermi-tools",
        description="Reusable Fermi-LAT analysis utilities tracked with trackyou.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<tool>")
    prep_parser = subparsers.add_parser(
        "prep",
        help="Prepare Fermi-LAT data: stage weekly FT1/FT2, gtselect+gtmktime, and ltcube.",
    )
    register_prep_subcommands(prep_parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return int(args.handler(args))
    except (FileNotFoundError, ValueError, RuntimeError, TrackyouError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
