"""Compatibility wrapper: bump both version files through the release policy."""

from scripts.release_version import main


if __name__ == "__main__":
    raise SystemExit(main(["prepare", "--level", "patch"]))
