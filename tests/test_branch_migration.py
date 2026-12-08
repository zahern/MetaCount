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
    publish_path = ROOT / ".github/workflows/python-publish.yml"
    publish_text = publish_path.read_text()
    publish = yaml.load(publish_text, Loader=yaml.BaseLoader)
    publish_jobs = publish["jobs"]

    # Normal pushes build and verify only; publishing stays manual and gated
    # by the pypi environment.
    assert set(publish["on"]) == {"push", "workflow_dispatch"}
    assert publish["on"]["push"]["branches"] == ["main"]
    assert "verify-artifact" in publish_jobs
    assert "verify-artifact" in str(publish_jobs["publish"]["needs"])
    assert "workflow_dispatch" in publish_jobs["publish"]["if"]
    assert "refs/heads/main" in publish_jobs["publish"]["if"]
    assert publish_jobs["publish"]["environment"] == "pypi"
    assert "actions/download-artifact@v8" in str(
        publish_jobs["verify-artifact"]["steps"]
    )
    assert "[skip ci]" not in publish_text

    checks = yaml.load(
        (ROOT / ".github/workflows/cmf-tests.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    for event in ("push", "pull_request"):
        config = checks["on"][event] or {}
        # A path or branch filter could silently stop CMF from running on a
        # normal push, so require the broad default trigger.
        assert "branches-ignore" not in config
        assert "branches" not in config or "main" in config["branches"]
        assert "paths" not in config
        assert "paths-ignore" not in config
    assert "tests/test_branch_migration.py" in str(checks["jobs"]["cmf-tests"]["steps"])
