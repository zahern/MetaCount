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


def _as_list(value):
    return value if isinstance(value, list) else [value]


def test_workflows_target_main():
    publish = yaml.load(
        (ROOT / ".github/workflows/python-publish.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    publish_jobs = publish["jobs"]

    # Normal pushes build and verify only; publishing stays manual and gated
    # by the pypi environment. Compare exact values so an `||` condition, a
    # path filter, or a job-level guard cannot silently change that behavior.
    assert set(publish["on"]) == {"push", "workflow_dispatch"}
    assert publish["on"]["push"] == {"branches": ["main"]}
    assert _as_list(publish_jobs["verify-artifact"]["needs"]) == ["build"]
    assert set(publish_jobs["publish"]["needs"]) == {
        "build",
        "verify-artifact",
    }
    assert publish_jobs["publish"]["if"] == (
        "github.event_name == 'workflow_dispatch' && "
        "github.ref == 'refs/heads/main'"
    )
    assert publish_jobs["publish"]["environment"] == "pypi"

    build = publish_jobs["build"]
    verify = publish_jobs["verify-artifact"]
    release = publish_jobs["publish"]
    assert build["permissions"] == {"contents": "read"}
    assert verify["permissions"] == {"contents": "read"}
    assert release["permissions"] == {"contents": "write"}
    for job in (build, verify):
        assert "if" not in job
        assert "environment" not in job
        assert "continue-on-error" not in job
    assert "continue-on-error" not in release
    assert any(
        step.get("uses") == "actions/download-artifact@v8"
        for step in verify["steps"]
    )

    checks = yaml.load(
        (ROOT / ".github/workflows/cmf-tests.yml").read_text(),
        Loader=yaml.BaseLoader,
    )
    assert checks["permissions"] == {"contents": "read"}
    for event in ("push", "pull_request"):
        config = checks["on"][event] or {}
        # A path or branch filter could silently stop CMF from running on a
        # normal push, so require the broad default trigger.
        assert "branches-ignore" not in config
        if "branches" in config:
            branches = config["branches"]
            if not isinstance(branches, list):
                branches = [branches]
            assert branches == ["main"]
        assert "paths" not in config
        assert "paths-ignore" not in config
    steps = checks["jobs"]["cmf-tests"]["steps"]
    runs = [step.get("run", "") for step in steps]
    # The job must run the whole tests directory, not name files one by one:
    # a hand-maintained list goes stale, and the two CMF test files added in
    # #10 were missing from the old one and never ran.
    assert any("python -m pytest tests" in run for run in runs), (
        "cmf-tests must run the tests directory")
    assert not any("tests/test_" in run for run in runs), (
        "cmf-tests must not name test files individually")
