"""Checks for the release branch configuration and public links."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_release_links_use_main():
    files = [
        "README.md",
        "README.rst",
        "README.html",
        "README.ipynb",
        "README_legacy.md",
        "pyproject.toml",
        "metacountregressor/PYPI_DESCRIPTION.md",
        "metacountregressor/help.py",
    ]
    for name in files:
        text = (ROOT / name).read_text(encoding="utf-8-sig")
        for kind in ("blob", "tree"):
            assert f"https://github.com/zahern/MetaCount/{kind}/master/" not in text, name
    assert "https://github.com/zahern/MetaCount/blob/main/README.md" in (
        ROOT / "pyproject.toml"
    ).read_text(encoding="utf-8")


def test_workflows_target_main():
    publish = yaml.load(
        (ROOT / ".github/workflows/python-publish.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    assert publish["on"]["push"]["branches"] == ["main"]
    checks = yaml.load(
        (ROOT / ".github/workflows/cmf-tests.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    for event in ("push", "pull_request"):
        config = checks["on"][event]
        if config:
            assert "branches-ignore" not in config
            assert "branches" not in config or "main" in config["branches"]
    assert "tests/test_branch_migration.py" in str(checks["jobs"]["cmf-tests"]["steps"])
