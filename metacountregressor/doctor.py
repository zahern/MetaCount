"""Check a MetaCount installation: ``python -m metacountregressor.doctor``.

Exits with 0 when every check passes, 1 when one fails and 2 for a usage
error. Warnings do not change the exit code. Nothing is installed or changed.
"""

from __future__ import annotations

import argparse
import platform
import sys
from typing import Optional, Sequence

from .installation_checks import FAIL, WARN, run_checks


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the checks, print a report and return the exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m metacountregressor.doctor",
        description="Check that MetaCount and its dependencies work here.",
    )
    parser.add_argument(
        "--strict", action="store_true", help="fail if JAX runs without x64"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="also fit a small NB2 model"
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="NAME",
        help="also check the dependencies of this extra; can be repeated",
    )
    args = parser.parse_args(argv)

    print(f"Platform: {platform.platform()}")
    results = run_checks(extras=args.extra, strict=args.strict, smoke=args.smoke)
    width = max(len(result.name) for result in results)
    for result in results:
        print(f"[{result.status:^4}] {result.name:<{width}}  {result.detail}")
    failures = sum(result.status == FAIL for result in results)
    warnings = sum(result.status == WARN for result in results)
    print(f"{len(results)} checks: {failures} failed, {warnings} warnings")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
