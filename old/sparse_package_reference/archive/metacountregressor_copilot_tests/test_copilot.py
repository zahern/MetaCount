"""Tests for the LLM-orchestrated experiment copilot (deterministic path)."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd

from metacountregressor.copilot import ExperimentCopilot, ScriptedAdvisor
from metacountregressor.copilot.runner import build_constraints, build_experiment, diagnose_result


def _write_data(tmp_path) -> str:
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame(
        {
            "ID": np.arange(n),
            "FREQ": rng.poisson(2.0, n),
            "URB": rng.integers(0, 2, n),
            "CURVES": rng.uniform(0, 5, n),
            "SPEED": rng.uniform(40, 80, n),
            "OFFSET": np.log(rng.uniform(0.2, 1.5, n)),
        }
    )
    path = os.path.join(tmp_path, "tiny.csv")
    df.to_csv(path, index=False)
    return path


def _walk(path: str, max_latent_classes: int = 1) -> ExperimentCopilot:
    cp = ExperimentCopilot(max_iter=5, R=5, max_latent_classes=max_latent_classes)
    cp.start(path)
    answers = [
        "FREQ",          # response
        "count",         # family
        "ID",            # id
        "OFFSET",        # offset
        "none",          # group
        "accept",        # variables
        "accept",        # random-parameter scope
        "accept",        # constraints
        "bic",           # objective
        "sa",            # algo
        str(max_latent_classes),
        "5",             # max_iter
        "5",             # R
    ]
    for answer in answers:
        cp.answer(answer)
    return cp


def test_copilot_accepts_a_quoted_path(tmp_path):
    path = _write_data(str(tmp_path))
    cp = ExperimentCopilot()
    cp.start(f'"{path}"')
    assert cp.profile.n_rows == 60
    assert "FREQ" in cp.profile.response_candidates


def test_copilot_walkthrough_builds_valid_spec(tmp_path):
    path = _write_data(str(tmp_path))
    cp = _walk(path)
    spec = cp.build_spec()
    assert spec.response == "FREQ"
    assert spec.id_col == "ID"
    assert spec.offset_col == "OFFSET"
    assert spec.family == "count"
    assert spec.max_latent_classes == 1
    assert "URB" in spec.included_variables
    assert "CURVES" in spec.included_variables
    assert "FREQ" not in spec.included_variables
    tiers = {t.tier for t in spec.constraints}
    assert {"hard", "structural", "plausibility"} <= tiers


def test_copilot_builds_evaluator_and_constraints(tmp_path):
    path = _write_data(str(tmp_path))
    cp = _walk(path)
    spec = cp.build_spec()
    constraints = build_constraints(spec)
    kw = constraints.to_evaluator_kwargs()
    assert "fixed_override" in kw
    df, builder, evaluator, meta = build_experiment(spec)
    assert "URB" in evaluator.vars
    assert "CURVES" in evaluator.vars
    assert 2 not in evaluator.allowed_roles["URB"]
    assert 6 not in evaluator.allowed_roles["URB"]
    assert 2 in evaluator.allowed_roles["CURVES"]


def test_copilot_can_add_a_variable_back(tmp_path):
    path = _write_data(str(tmp_path))
    cp = ExperimentCopilot(max_iter=5, R=5)
    cp.start(path)
    for answer in ["FREQ", "count", "ID", "OFFSET", "none", "include SPEED"]:
        cp.answer(answer)
    # The remaining turns are not needed to inspect the proposal.
    spec = cp.build_spec()
    speed = next(v for v in spec.variables if v.name == "SPEED")
    assert speed.include


def test_diagnosis_proposes_next_spec(tmp_path):
    path = _write_data(str(tmp_path))
    cp = _walk(path)
    spec = cp.build_spec()
    fake_result = {
        "best_score": 1e12,
        "best_spec": None,
        "n_active": 20,
        "n_obs": 60,
        "family": "unknown",
    }
    diagnosis = diagnose_result(spec, fake_result)
    codes = {issue["code"] for issue in diagnosis["issues"]}
    assert "no_convergence" in codes
    assert "overparameterised" in codes
    assert diagnosis["next_spec"] is not None
    # The patch must not mutate the original spec.
    assert spec.constraints == cp.spec.constraints


def test_scripted_advisor_interpretation(tmp_path):
    path = _write_data(str(tmp_path))
    advisor = ScriptedAdvisor(answers={"family": "cmf", "max_iter": 7})
    cp = ExperimentCopilot(advisor=advisor, max_iter=5, R=5)
    cp.start(path)
    cp.answer("FREQ")
    turn = cp.answer("something free-form")
    assert turn.field == "id_col"
    assert cp.spec.family == "cmf"

