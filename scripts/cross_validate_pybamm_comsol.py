"""Compatibility entry point for battery-lab compare."""

from __future__ import annotations

import sys

from battery_lab.cli import build_parser


def main() -> int:
    args = build_parser().parse_args(["compare", *sys.argv[1:]])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
