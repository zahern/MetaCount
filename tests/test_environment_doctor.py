"""Command-line behaviour of ``python -m metacountregressor.doctor``."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from pathlib import Path

import pytest

from metacountregressor import doctor
from metacountregressor import installation_checks as checks
from metacountregressor.installation_checks import FAIL, OK, WARN, CheckResult

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "statuses, code", [((OK,), 0), ((OK, WARN), 0), ((OK, FAIL, WARN), 1)]
)
def test_exit_code_and_report(monkeypatch, capsys, statuses, code):
    results = [CheckResult(f"check {i}", s, "text") for i, s in enumerate(statuses)]
    monkeypatch.setattr(doctor, "run_checks", lambda **kwargs: results)
    assert doctor.main([]) == code
    output = capsys.readouterr().out
    assert all(f"check {i}  text" in output for i in range(len(statuses)))
    assert f"{len(statuses)} checks: {statuses.count(FAIL)} failed" in output


def test_options_reach_the_checks(monkeypatch):
    seen = {}

    def record(**kwargs):
        seen.update(kwargs)
        return [CheckResult("x", OK, "")]

    monkeypatch.setattr(doctor, "run_checks", record)
    doctor.main(["--strict", "--smoke", "--extra", "gis", "--extra", "cli"])
    assert seen == {"extras": ["gis", "cli"], "strict": True, "smoke": True}


def test_usage_error():
    with pytest.raises(SystemExit) as info:
        doctor.main(["--no-such-option"])
    assert info.value.code == 2


def test_not_installed_stops_early(monkeypatch, capsys):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(checks.metadata, "distribution", missing)
    assert doctor.main([]) == 1
    assert "NOT INSTALLED" in capsys.readouterr().out


def test_smoke_runs_only_on_request(monkeypatch):
    ok = CheckResult("x", OK, "")
    monkeypatch.setattr(checks, "check_package", lambda: ok)
    monkeypatch.setattr(checks, "check_python", lambda: ok)
    monkeypatch.setattr(checks, "check_requirements", lambda extras: [ok])
    monkeypatch.setattr(checks, "check_jax", lambda strict: [ok])
    monkeypatch.setattr(
        checks, "check_nb2_smoke", lambda: CheckResult("smoke", FAIL, "")
    )
    assert doctor.main([]) == 0
    assert doctor.main(["--smoke"]) == 1


def test_doctor_runs_without_any_third_party_package():
    # -S leaves site-packages out, so numpy, jax, packaging and pip are absent.
    done = subprocess.run(
        [sys.executable, "-S", "-m", "metacountregressor.doctor"],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr
    assert "[fail]" in done.stdout
