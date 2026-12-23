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


def _workflow(name):
    return yaml.load(
        (ROOT / f".github/workflows/{name}").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )


def _run_text(job):
    return "\n".join(step.get("run", "") for step in job["steps"])


def _checkout(job):
    return next(
        step
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout")
    )


def test_workflows_target_main():
    publish = _workflow("python-publish.yml")
    publish_jobs = publish["jobs"]

    # Normal pushes build and verify only; publishing stays manual and gated
    # by the pypi environment. Compare exact values so an `||` condition, a
    # path filter, or a job-level guard cannot silently change that behavior.
    assert set(publish["on"]) == {"push", "workflow_dispatch"}
    assert publish["on"]["push"] == {"branches": ["main"]}
    assert publish["on"]["workflow_dispatch"]["inputs"]["release_sha"]["required"] == (
        "true"
    )
    assert publish["on"]["workflow_dispatch"]["inputs"]["release_sha"]["type"] == "string"
    assert _as_list(publish_jobs["verify-artifact"]["needs"]) == ["build"]
    assert set(publish_jobs["publish"]["needs"]) == {
        "build",
        "verify-artifact",
        "release-check",
    }
    assert publish_jobs["publish"]["if"] == (
        "github.event_name == 'workflow_dispatch' && "
        "github.ref == 'refs/heads/main'"
    )
    assert publish_jobs["publish"]["environment"] == "pypi"

    build = publish_jobs["build"]
    verify = publish_jobs["verify-artifact"]
    check = publish_jobs["release-check"]
    release = publish_jobs["publish"]
    assert build["permissions"] == {"contents": "read"}
    assert verify["permissions"] == {"contents": "read"}
    assert check["permissions"] == {"contents": "read", "checks": "read"}
    # Publishing uploads an artifact only: no repository write, no push.
    assert release["permissions"] == {"contents": "read"}
    for job in (build, verify):
        assert "if" not in job
        assert "environment" not in job
        assert "continue-on-error" not in job
    assert "environment" not in check
    assert _as_list(check["needs"]) == ["build"]
    assert check["if"] == (
        "github.event_name == 'workflow_dispatch' && "
        "github.ref == 'refs/heads/main'"
    )
    assert "continue-on-error" not in release
    assert any(
        step.get("uses") == "actions/download-artifact@v8"
        for step in verify["steps"]
    )

    # The build checks out the dispatched merged commit; the release check
    # proves that SHA is the latest first-parent version bump on main.
    assert "inputs.release_sha" in _checkout(build)["with"]["ref"]
    assert _checkout(check)["with"]["ref"] == "${{ inputs.release_sha }}"
    assert _checkout(check)["with"]["fetch-depth"] == "0"
    assert "--root . check-repo" in _run_text(build)
    assert "python -m twine check dist/*" in _run_text(build)
    assert "--root . check-wheel dist/*.whl" in _run_text(build)
    assert "--root . check-publish" in _run_text(check)
    assert (
        "--root . check-release-commit --sha" in _run_text(check)
    )
    assert (
        "git fetch --no-tags origin main:refs/remotes/origin/main"
        in _run_text(check)
    )
    cmf_step = next(
        step for step in check["steps"] if "check-runs" in step.get("run", "")
    )
    assert cmf_step["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "RELEASE_SHA": "${{ inputs.release_sha }}",
    }
    assert "cmf-tests%20(3.12)" in cmf_step["run"]
    assert "full-package" in cmf_step["run"]
    assert "conclusion" in cmf_step["run"]
    # Publishing has no checkout, so it cannot commit or push the merged tree.
    assert all(
        not str(step.get("uses", "")).startswith("actions/checkout")
        for step in release["steps"]
    )

    publish_text = (ROOT / ".github/workflows/python-publish.yml").read_text(
        encoding="utf-8"
    )
    for command in ("git push", "git commit", "git add", "contents: write"):
        assert command not in publish_text, command
    download = next(
        step
        for step in release["steps"]
        if step.get("uses") == "actions/download-artifact@v8"
    )
    publisher = next(
        step
        for step in release["steps"]
        if str(step.get("uses", "")).startswith("pypa/gh-action-pypi-publish@")
    )
    assert publisher["with"]["packages-dir"] == download["with"]["path"]
    assert (
        "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086"
        in publish_text
    )
    assert "environment: pypi" in publish_text

    checks = _workflow("cmf-tests.yml")
    assert checks["permissions"] == {"contents": "read"}
    (cmf_version,) = checks["jobs"]["cmf-tests"]["strategy"]["matrix"][
        "python-version"
    ]
    # The publish gate hardcodes the check name; derive it from the CMF matrix
    # so a matrix change cannot silently block every release.
    assert f"cmf-tests%20({cmf_version})" in publish_text
    for event in ("push", "pull_request"):
        config = checks["on"][event] or {}
        # Branch pushes run through pull_request, and a push to main must run
        # so release-check can read its check runs. A path filter would stop
        # CMF silently, so require the full tree.
        assert "branches-ignore" not in config
        if "branches" in config:
            branches = config["branches"]
            if not isinstance(branches, list):
                branches = [branches]
            assert branches == ["main"]
        assert "paths" not in config
        assert "paths-ignore" not in config
    runs = [step.get("run", "") for step in checks["jobs"]["cmf-tests"]["steps"]]
    # The job must run the whole tests directory, not name files one by one:
    # a hand-maintained list goes stale, and the two CMF test files added in
    # #10 were missing from the old one and never ran. The release tests are
    # under tests/ and are collected without editing this workflow.
    assert any("python -m pytest tests" in run for run in runs), (
        "cmf-tests must run the tests directory")
    assert not any("tests/test_" in run for run in runs), (
        "cmf-tests must not name test files individually")
    assert "python -m pytest --collect-only -q" in _run_text(
        checks["jobs"]["cmf-tests"]
    )


def test_cmf_runs_branch_pushes_once_and_never_cancels_main():
    """A main push must finish, and a PR branch must not run twice."""

    checks = _workflow("cmf-tests.yml")
    # push covers only main. A branch push with a pull request runs through the
    # pull_request event, so the same commit does not queue two suites.
    assert checks["on"]["push"] == {"branches": ["main"]}
    assert checks["on"]["pull_request"] == ""
    concurrency = checks["concurrency"]
    # Group pull-request runs by PR so a new push cancels the old run. Group
    # push runs by commit, so a later push cannot cancel an earlier run.
    assert concurrency["group"] == (
        "cmf-tests-${{ github.event.pull_request.number || github.sha }}"
    )
    assert concurrency["cancel-in-progress"] == (
        "${{ github.event_name == 'pull_request' }}"
    )


def test_runbook_documents_the_trusted_checks_and_package_gate():
    """The runbook must match the publish workflow's release gate."""

    text = (ROOT / "BRANCH_MIGRATION.md").read_text(encoding="utf-8")
    for phrase in (
        "$RUNNER_TEMP/release-tool/",
        "--root .",
        "check-repo",
        "check-wheel",
        "check-release-commit",
        "check-publish",
        "cmf-tests (3.12)",
        "full-package",
    ):
        assert phrase in text, phrase
    # The trusted copy covers the publish jobs only. The runbook must not
    # claim it covers full-package or the CMF check runs, and must not deny
    # a same-commit dispatch: there main is the release commit.
    assert "The version checks never use" not in text
    assert "`build` and `release-check` do not run" in text
    assert "A release commit that lacks the script cannot fail" not in text
    assert "When `main` equals `release_sha`" in text
    assert "fails before the `pypi` approval and `publish` never runs" in text
    assert "`full-package` runs the checked-out copy" in text
    assert "Those check runs come from the CMF" in text


def test_release_checks_use_the_workflow_revision_script():
    """The checker must come from github.sha, the main tip at dispatch."""

    publish = _workflow("python-publish.yml")
    for job_name in ("build", "release-check"):
        steps = publish["jobs"][job_name]["steps"]
        export = next(
            step
            for step in steps
            if step.get("name") == "Export the release tool from the workflow revision"
        )
        export_run = export["run"]
        assert 'git fetch --no-tags' in export_run
        assert 'origin "${{ github.sha }}"' in export_run
        if job_name == "build":
            assert "--depth=1" in export_run
        else:
            assert "--depth=1" not in export_run
        assert (
            'git show "${{ github.sha }}:scripts/release_version.py"'
            in export_run
        )
        assert "$RUNNER_TEMP/release-tool/release_version.py" in export_run

        version_steps = [
            step
            for step in steps
            if step is not export and "release_version.py" in step.get("run", "")
        ]
        assert version_steps, job_name
        assert all("--root ." in step["run"] for step in version_steps)
        assert all(
            "$RUNNER_TEMP/release-tool/release_version.py" in step["run"]
            for step in version_steps
        )
        assert all(
            steps.index(export) < steps.index(step) for step in version_steps
        )


def test_prepare_release_opens_a_pr_without_pushing_main():
    prepare = _workflow("prepare-release.yml")
    assert set(prepare["on"]) == {"workflow_dispatch"}
    dispatch = prepare["on"]["workflow_dispatch"]
    assert dispatch["inputs"]["level"]["default"] == "patch"
    assert dispatch["inputs"]["level"]["options"] == ["patch", "minor", "major"]

    job = prepare["jobs"]["prepare"]
    assert job["permissions"] == {
        "contents": "write",
        "pull-requests": "write",
    }
    assert "environment" not in job
    assert _checkout(job)["with"]["ref"] == "main"
    assert _checkout(job)["with"]["token"] == "${{ secrets.RELEASE_TOKEN }}"

    text = (ROOT / ".github/workflows/prepare-release.yml").read_text(
        encoding="utf-8"
    )
    assert "secrets.RELEASE_TOKEN" in text
    assert "github.ref != 'refs/heads/main'" in text
    assert "release_version.py prepare" in text
    assert "gh pr create" in text
    assert "--base main" in text
    pr_step = next(
        step for step in job["steps"] if "gh pr create" in step.get("run", "")
    )
    assert pr_step["env"]["GH_TOKEN"] == "${{ secrets.RELEASE_TOKEN }}"
    assert "git add -u" in text
    assert "git add version.txt" not in text
    assert 'git push origin "release/v' in text
    # The only push is the release branch; main is never pushed directly.
    assert "git push origin main" not in text
    assert "--force" not in text
    assert "environment: pypi" not in text

def test_full_package_job_builds_and_smoke_tests_the_wheel():
    checks = _workflow("cmf-tests.yml")
    job = checks["jobs"]["full-package"]
    assert "needs" not in job
    assert job["permissions"] == {"contents": "read"}
    assert int(job["timeout-minutes"]) == 45
    steps = job["steps"]
    runs = _run_text(job)
    assert "python -m build" in runs
    assert "python -m twine check dist/*" in runs
    assert "release_version.py check-wheel dist/*.whl" in runs
    assert "python -m venv" in runs
    assert "dist/*.whl" in runs
    assert "[bayesian]" in runs
    assert "scripts/verify_installed_package.py" in runs
    smoke = next(
        step for step in steps if "verify_installed_package.py" in step.get("run", "")
    )
    assert smoke["working-directory"] == "${{ runner.temp }}"
    assert any(step.get("uses") == "actions/upload-artifact@v7" for step in steps)
    cmf_job = checks["jobs"]["cmf-tests"]
    assert any(
        step.get("uses") == "actions/upload-artifact@v7"
        and step.get("with", {}).get("name") == "test-report"
        for step in cmf_job["steps"]
    )
