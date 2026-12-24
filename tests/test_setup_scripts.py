"""Behaviour of scripts/setup.sh and scripts/setup.ps1.

Runs the script for the current platform on real virtual environments. ``pip``
and the doctor are stand-ins that log their arguments, so nothing is
downloaded; .github/workflows/install-validation.yml does the real thing.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
WINDOWS = os.name == "nt"

STAND_IN = """import os, sys
with open(os.environ["SETUP_LOG"], "a") as log:
    log.write(" ".join([{name!r}, *sys.argv[1:]]) + "\\n")
sys.exit(7 if os.environ.get("SETUP_FAIL", "-") in sys.argv else 0)
"""

spec = importlib.util.spec_from_file_location("check_python", SCRIPTS / "check_python.py")
check_python = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_python)


@pytest.fixture
def environment(tmp_path):
    """Create an environment, in a folder with a space, with stand-in modules."""
    path = tmp_path / "my env"
    venv.create(path, with_pip=False)
    site = path / "Lib" / "site-packages" if WINDOWS else next(
        (path / "lib").glob("python*/site-packages")
    )
    for package, module in (("pip", "__main__"), ("metacountregressor", "doctor")):
        (site / package).mkdir()
        (site / package / "__init__.py").write_text("")
        (site / package / f"{module}.py").write_text(STAND_IN.format(name=package))
    return path


def run(tmp_path, *, path, dev=False, smoke=False, extras="", python=None, fail="-"):
    env = {**os.environ, "SETUP_LOG": str(tmp_path / "log"), "SETUP_FAIL": fail}
    env.pop("PYTHON", None)
    if WINDOWS:
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(SCRIPTS / "setup.ps1"), "-VenvPath", str(path)]
        command += ["-Dev"] * dev + ["-Smoke"] * smoke
        command += ["-Extras", extras] if extras else []
        command += ["-PythonExecutable", python] if python else []
    else:
        command = ["bash", str(SCRIPTS / "setup.sh"), "--venv", str(path)]
        command += ["--dev"] * dev + ["--smoke"] * smoke
        command += ["--extras", extras] if extras else []
        if python:
            env["PYTHON"] = python
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
    log = tmp_path / "log"
    return done, log.read_text().splitlines() if log.exists() else []


def test_default_install_is_not_editable(tmp_path, environment):
    done, log = run(tmp_path, path=environment, smoke=True)
    assert done.returncode == 0, done.stderr
    assert [line for line in log if line != "pip --version"] == [
        "pip install --upgrade pip",
        "pip install .",
        "pip check",
        "metacountregressor --strict --smoke",
    ]


def test_dev_install_is_editable_and_checks_its_extras(tmp_path, environment):
    done, log = run(tmp_path, path=environment, dev=True, extras="numba")
    assert done.returncode == 0, done.stderr
    assert "pip install --editable .[dev,numba]" in log
    assert log[-1] == "metacountregressor --strict --extra dev --extra numba"


@pytest.mark.parametrize("step", ["--upgrade", ".", "check", "--strict"])
def test_a_failing_step_stops_the_script(tmp_path, environment, step):
    done, log = run(tmp_path, path=environment, fail=step)
    assert done.returncode != 0
    assert "ERROR: " in done.stderr
    assert step in log[-1].split()  # nothing ran after the failure


def test_other_folders_are_refused_and_kept(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "keep.txt").write_text("mine")
    done, log = run(tmp_path, path=folder)
    assert done.returncode != 0
    assert "is not a virtual environment" in " ".join(done.stderr.split())
    assert (folder / "keep.txt").read_text() == "mine"
    assert log == []


def test_environment_without_pip_is_refused(tmp_path):
    venv.create(tmp_path / "env", with_pip=False)
    done, _ = run(tmp_path, path=tmp_path / "env")
    assert done.returncode != 0
    assert "it has no pip" in done.stderr


def test_unknown_extra_and_missing_python(tmp_path, environment):
    done, log = run(tmp_path, path=environment, extras="nope")
    assert done.returncode != 0
    assert "Unknown extras: nope" in done.stderr
    assert "delete" not in done.stderr
    assert log == []

    done, _ = run(tmp_path, path=tmp_path / "new", python=str(tmp_path / "no python"))
    assert done.returncode != 0
    assert "Python not found" in done.stderr
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("version, specifier, expected", [
    ((3, 10, 0), ">=3.10", True),
    ((3, 9, 13), ">=3.10", False),
    ((3, 14, 0), ">=3.10,<3.14", False),
    ((3, 12, 1), ">=3.10, !=3.12.1", False),
])
def test_requires_python(version, specifier, expected):
    assert check_python.satisfies(version, specifier) is expected


def test_unreadable_requires_python_is_an_error():
    with pytest.raises(ValueError, match="~=3.10"):
        check_python.satisfies((3, 10, 0), "~=3.10")


def test_check_python_rejects_this_interpreter(tmp_path, capsys):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nrequires-python = ">=99"\n')
    assert check_python.main(["--pyproject", str(pyproject)]) == 1
    message = capsys.readouterr().err
    assert ">=99" in message and sys.executable in message
