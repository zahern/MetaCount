"""Dependency checks, run against real throwaway distributions on ``sys.path``."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from metacountregressor import installation_checks as checks

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Return a function that installs a fake distribution in a temporary site."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), str(REPO)]))

    def install(name, version="1.0", code="", module=None, metadata=()):
        info = tmp_path / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir()
        lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
        (info / "METADATA").write_text("\n".join([*lines, *metadata]) + "\n")
        if module:
            (info / "top_level.txt").write_text(module + "\n")
            (tmp_path / f"{module}.py").write_text(code)

    return install


def _check(site, requirement):
    site("metacountregressor", "9.9", metadata=[f"Requires-Dist: {requirement}"])
    (result,) = checks.check_requirements()
    return result


def test_missing_dependency(site):
    result = _check(site, "mcr-demo-missing>=2")
    assert result.status == checks.FAIL
    assert result.detail == "NOT INSTALLED (needs mcr-demo-missing>=2)"


def test_outdated_dependency(site):
    site("mcr-demo", "1.0", module="mcr_demo")
    result = _check(site, "mcr-demo>=2")
    assert result.status == checks.FAIL
    assert result.detail.startswith("WRONG VERSION 1.0")


def test_broken_dependency_is_not_called_missing(site):
    site("mcr-demo", module="mcr_demo", code="raise ImportError('bad ABI')")
    result = _check(site, "mcr-demo")
    assert result.status == checks.FAIL
    assert result.detail == "INSTALLED BUT BROKEN 1.0: ImportError: bad ABI"


def test_dependency_that_kills_the_interpreter_is_reported(site):
    # What a wheel built for a newer CPU does on an old cluster node.
    site("mcr-demo", module="mcr_demo", code="import os\nos.abort()")
    result = _check(site, "mcr-demo")
    assert result.status == checks.FAIL
    assert result.detail.startswith("INSTALLED BUT BROKEN 1.0: ")


def test_working_dependency_with_another_import_name(site):
    site("mcr-demo", module="other_name")
    result = _check(site, "mcr-demo>=1")
    assert (result.status, result.detail) == (checks.OK, "1.0")


def test_requirements_come_from_metadata_with_markers_and_extras(site):
    site("mcr-demo", module="mcr_demo", metadata=[
        "Provides-Extra: fast", "Requires-Dist: mcr-speedups; extra == 'fast'",
    ])
    site("metacountregressor", "9.9", metadata=[
        "Requires-Dist: mcr-base",
        "Requires-Dist: mcr-never; python_version < '3'",
        "Provides-Extra: one",
        "Requires-Dist: mcr-demo[fast]; extra == 'one'",
        "Provides-Extra: all",
        "Requires-Dist: metacountregressor[one]; extra == 'all'",
    ])

    def names(*extras):
        return [r.name for r in checks.required_distributions(extras)]

    assert names() == ["mcr-base"]
    assert names("one") == ["mcr-base", "mcr-demo", "mcr-speedups"]
    assert names("all") == names("one")
    with pytest.raises(ValueError, match="unknown extra 'nope'.*all, one"):
        names("nope")


def test_python_version_is_checked_against_metadata(site):
    site("metacountregressor", "9.9", metadata=["Requires-Python: >=99"])
    result = checks.check_python()
    assert result.status == checks.FAIL
    assert "needs >=99" in result.detail


def test_source_folder_is_not_mistaken_for_an_installation(site, monkeypatch):
    site("metacountregressor", "9.9")
    result = checks.check_package()
    if "site-packages" in str(Path(checks.__file__)):
        pytest.skip("the package under test is an installed copy")
    assert result.status == checks.WARN
    assert "source folder" in result.detail


@pytest.mark.parametrize("strict, status", [(False, checks.WARN), (True, checks.FAIL)])
def test_missing_x64_fails_only_under_strict(monkeypatch, strict, status):
    info = {"version": "1", "backend": "cpu", "devices": ["cpu:0"], "x64": False}
    monkeypatch.setattr(checks, "run_probe", lambda name: info)
    computation, precision = checks.check_jax(strict=strict)
    assert computation.status == checks.OK
    assert precision.status == status


def test_jax_failure_is_reported(monkeypatch):
    def fail(name):
        raise checks.ProbeError("killed by SIGILL")

    monkeypatch.setattr(checks, "run_probe", fail)
    (result,) = checks.check_jax()
    assert (result.status, result.detail) == (checks.FAIL, "killed by SIGILL")


def test_real_jax_probe_measures_double_precision():
    info = checks.run_probe("jax")
    assert info["x64"] is True
    assert info["backend"] and info["devices"]
