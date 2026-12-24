"""Check an interpreter and extras against pyproject.toml, for the setup scripts.

Prints the interpreter's major.minor version. It has to run, and explain
itself, on the interpreters it rejects, so it uses only syntax and modules that
old Pythons have (no f-strings, no tomllib).
"""
from __future__ import print_function

import argparse
import io
import operator
import re
import sys

OPERATORS = {
    ">=": operator.ge,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
}


def section(text, name):
    """Return the body of one TOML table."""
    match = re.search(
        r"^\[" + re.escape(name) + r"\][ \t]*$(.*?)(?=^\[|\Z)", text, re.M | re.S
    )
    return match.group(1) if match else ""


def satisfies(version, specifier):
    """Evaluate a requires-python specifier such as ``>=3.10,<3.14``."""
    for clause in specifier.split(","):
        match = re.match(r"^\s*(>=|<=|==|!=|>|<)\s*(\d+(?:\.\d+)*)\s*$", clause)
        if not match:
            raise ValueError("unsupported requires-python clause: " + clause)
        wanted = tuple(int(part) for part in match.group(2).split("."))
        padded = wanted + (0,) * (3 - len(wanted))
        if not OPERATORS[match.group(1)](tuple(version[:3]), padded):
            return False
    return True


def main(argv=None):
    """Return 0 if all is well, 1 for a wrong Python and 3 for a wrong extra."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyproject", required=True)
    parser.add_argument("--extras", default="")
    args = parser.parse_args(argv)
    with io.open(args.pyproject, encoding="utf-8") as handle:
        text = handle.read()

    current = ".".join(str(part) for part in sys.version_info[:3])
    required = re.search(
        r"^requires-python\s*=\s*[\"']([^\"']+)[\"']", section(text, "project"), re.M
    )
    if required and not satisfies(sys.version_info, required.group(1)):
        print(
            "Python {0} ({1}) is not supported: MetaCount needs Python {2}.".format(
                current, sys.executable, required.group(1)
            ),
            file=sys.stderr,
        )
        return 1

    declared = re.findall(
        r"^([A-Za-z0-9_.-]+)\s*=\s*\[", section(text, "project.optional-dependencies"), re.M
    )
    unknown = [e for e in args.extras.split(",") if e and e not in declared]
    if unknown:
        print(
            "Unknown extras: {0}. Declared extras: {1}.".format(
                ", ".join(unknown), ", ".join(sorted(declared))
            ),
            file=sys.stderr,
        )
        return 3
    print("{0}.{1}".format(*sys.version_info[:2]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
