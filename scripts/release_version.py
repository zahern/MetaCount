"""Version policy for the release pull request and the publish workflow.

The wheel version comes from ``version.txt`` (root ``pyproject.toml``
``[tool.setuptools.dynamic]``); the runtime ``__version__`` comes from
``metacountregressor/_version.py``.  Both must move together, and a release is
only publishable while the repository version is newer than PyPI.

``prepare`` runs on ``main`` before the bump PR exists, so it requires the
repository version to equal PyPI and then bumps it.  ``check-publish`` runs on
the merged commit and requires the repository version to be newer than PyPI,
which refuses to publish a version twice.  A failed PyPI lookup is fatal:
guessing here could skip or repeat a version.

The publish workflow loads this file from the workflow revision and passes
``--root`` to inspect the checked-out release commit.  A release commit can
therefore supply the version data but cannot replace the checker.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = Path("version.txt")
RUNTIME_FILE = Path("metacountregressor/_version.py")
PYPI_URL = "https://pypi.org/pypi/metacountregressor/json"

# No leading zeros: the same version string is written to both files and used
# as the distribution version.
SEMVER = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")
RUNTIME_VERSION = re.compile(r'__version__\s*=\s*"(\d+\.\d+\.\d+)"')


class ReleaseError(RuntimeError):
    """A release invariant failed; the message is shown in the workflow log."""


def _parse_version(value: str, source: str) -> str:
    match = SEMVER.fullmatch(value.strip())
    if not match:
        raise ReleaseError(f"{source} does not contain a X.Y.Z version: {value!r}")
    return match.group(0)


def _version_key(version: str) -> tuple[int, int, int]:
    major, minor, patch = version.split(".")
    return int(major), int(minor), int(patch)


def read_repo_version(root: Path = ROOT) -> str:
    """Return the version only when both checked-in version files agree."""

    wheel = _parse_version(
        (root / VERSION_FILE).read_text(encoding="utf-8-sig"),
        str(VERSION_FILE),
    )
    runtime_match = RUNTIME_VERSION.search(
        (root / RUNTIME_FILE).read_text(encoding="utf-8-sig")
    )
    if runtime_match is None:
        raise ReleaseError(f"Could not find __version__ in {RUNTIME_FILE}")
    runtime = _parse_version(runtime_match.group(1), str(RUNTIME_FILE))
    if runtime != wheel:
        raise ReleaseError(
            f"Version files disagree: {VERSION_FILE}={wheel}, "
            f"{RUNTIME_FILE}={runtime}; bump both together."
        )
    return wheel


def write_repo_version(version: str, root: Path = ROOT) -> None:
    """Write one version string to both files."""

    version = _parse_version(version, str(VERSION_FILE))
    (root / VERSION_FILE).write_text(version + "\n", encoding="utf-8")
    (root / RUNTIME_FILE).write_text(
        f'__version__ = "{version}"\n', encoding="utf-8"
    )


def wheel_version(path: Path) -> str:
    """Return the distribution version recorded in a wheel's METADATA."""

    with zipfile.ZipFile(path) as archive:
        metadata = [
            name for name in archive.namelist()
            if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata) != 1:
            raise ReleaseError(
                f"{path} does not contain exactly one .dist-info/METADATA file."
            )
        text = archive.read(metadata[0]).decode("utf-8")
    match = re.search(r"^Version:\s*(\S+)\s*$", text, re.MULTILINE)
    if match is None:
        raise ReleaseError(f"{path} METADATA has no Version line.")
    return _parse_version(match.group(1), str(path))


def latest_pypi_version() -> str:
    try:
        with urllib.request.urlopen(PYPI_URL, timeout=20) as response:
            payload = json.load(response)
        return _parse_version(str(payload["info"]["version"]), "PyPI")
    except Exception as exc:
        raise ReleaseError(f"PyPI version lookup failed: {exc}") from exc


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ("git", *args), cwd=root, capture_output=True, text=True
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise ReleaseError(
            f"git {' '.join(args)} failed: {detail or result.returncode}"
        )
    return result.stdout.strip()


def check_release_commit(
    release_sha: str, *, root: Path = ROOT, main_ref: str = "origin/main"
) -> str:
    """Require the SHA to be main's latest first-parent version bump."""

    if not re.fullmatch(r"[0-9a-f]{40}", release_sha):
        raise ReleaseError(
            "release_sha must be a full 40-character lowercase commit SHA."
        )
    reachable = subprocess.run(
        ("git", "merge-base", "--is-ancestor", release_sha, main_ref),
        cwd=root,
        capture_output=True,
        text=True,
    )
    if reachable.returncode != 0:
        raise ReleaseError(f"{release_sha} is not reachable from {main_ref}.")
    latest = _git(
        root,
        "log",
        "--first-parent",
        "-1",
        "--format=%H",
        main_ref,
        "--",
        str(VERSION_FILE),
        str(RUNTIME_FILE),
    )
    if latest != release_sha:
        raise ReleaseError(
            f"{release_sha} is not the latest version-bump commit on {main_ref} "
            f"(found {latest or 'none'}). Dispatch with that commit instead."
        )
    return release_sha


def next_version(version: str, level: str) -> str:
    major, minor, patch = _version_key(version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ReleaseError(f"Unknown bump level: {level}")


def prepare(
    level: str, *, root: Path = ROOT, pypi_version: str | None = None
) -> str:
    """Bump both version files from the published version and return it."""

    repo = read_repo_version(root)
    pypi = (
        latest_pypi_version()
        if pypi_version is None
        else _parse_version(pypi_version, "PyPI")
    )
    if _version_key(repo) < _version_key(pypi):
        raise ReleaseError(
            f"main is behind PyPI ({repo} < {pypi}); update main before releasing."
        )
    if _version_key(repo) > _version_key(pypi):
        raise ReleaseError(
            f"main is ahead of PyPI ({repo} > {pypi}); publish {repo} from its "
            "merged commit before preparing another release."
        )
    bumped = next_version(repo, level)
    write_repo_version(bumped, root)
    return bumped


def check_publish(
    *, root: Path = ROOT, pypi_version: str | None = None
) -> str:
    """Return the checkout version only when it is unpublished."""

    version = read_repo_version(root)
    pypi = (
        latest_pypi_version()
        if pypi_version is None
        else _parse_version(pypi_version, "PyPI")
    )
    if _version_key(version) <= _version_key(pypi):
        raise ReleaseError(
            f"repository version {version} is not newer than PyPI {pypi}; "
            "nothing to publish."
        )
    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="repository tree to inspect (default: this script's repository)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare_command = commands.add_parser(
        "prepare", help="bump both version files on main"
    )
    prepare_command.add_argument(
        "--level", choices=("patch", "minor", "major"), required=True
    )
    check_commit = commands.add_parser(
        "check-release-commit",
        help="require the SHA to be main's latest version-bump commit",
    )
    check_commit.add_argument("--sha", required=True)
    commands.add_parser("check-repo", help="verify the two version files agree")
    commands.add_parser(
        "check-publish", help="verify the checkout is one unpublished version"
    )
    check_wheel = commands.add_parser(
        "check-wheel", help="verify built wheels match the checked-in version"
    )
    check_wheel.add_argument("wheels", nargs="+")

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            print(prepare(args.level, root=args.root))
        elif args.command == "check-release-commit":
            print(check_release_commit(args.sha, root=args.root))
        elif args.command == "check-repo":
            print(read_repo_version(args.root))
        elif args.command == "check-wheel":
            expected = read_repo_version(args.root)
            for wheel in args.wheels:
                actual = wheel_version(Path(wheel))
                if actual != expected:
                    raise ReleaseError(
                        f"{wheel} has version {actual}, expected {expected}."
                    )
            print(expected)
        else:
            print(check_publish(root=args.root))
    except ReleaseError as exc:
        print(f"::error::{exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
