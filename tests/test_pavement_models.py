"""Regression tests for the pavement functional-form / hazard / Markov stack."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor import pavement_hazard as ph
from metacountregressor import pavement_pipeline as pipeline
from metacountregressor.pavement_markov import fit_transitions
from metacountregressor.pavement_search import PavementMultiObjectiveEvaluator
from metacountregressor.pavement_pipeline import (
    Constraints,
    EvalResult,
    PavementDeteriorationEvaluator,
)


@pytest.mark.parametrize(
    "family,params",
    [
        ("exponential", np.array([0.1, 0.2, -0.3])),
        ("weibull", np.array([np.log(4.0), np.log(1.7), 0.2, -0.3])),
        ("gompertz", np.array([0.1, 0.05, 0.2, -0.3])),
        ("loglogistic", np.array([np.log(3.0), np.log(2.0), 0.1, -0.2])),
    ],
)
def test_hazard_loglik_is_consistent_with_hazard_and_survival(family, params):
    rng = np.random.default_rng(0)
    n = 100
    Xd = np.column_stack([np.ones(n), rng.normal(size=n)])
    t = rng.uniform(1.0, 10.0, n)
    event = rng.integers(0, 2, n)

    nll = ph._neg_log_likelihood(params, family, t, event, Xd)
    hazard = ph._hazard_from(params, family, t, Xd)
    survival = ph._survival_from(params, family, t, Xd)
    reference = -np.sum(event * np.log(hazard) + np.log(survival))
    assert nll == pytest.approx(reference, rel=1e-10, abs=1e-10)


def test_hazard_beta_excludes_the_shape_parameter():
    rng = np.random.default_rng(1)
    n = 250
    age = rng.uniform(1.0, 20.0, n)
    aadt = rng.uniform(1.0, 4.0, n)
    Xc = np.column_stack([age, aadt])
    names = ["age", "aadt"]
    hazard = 0.02 * np.exp(-0.05 * age + 0.4 * aadt)
    t_event = rng.exponential(1.0 / hazard)
    t_obs = np.minimum(t_event, age)
    event = (t_event <= age).astype(int)

    for family in ("exponential", "weibull", "gompertz", "loglogistic"):
        fit = ph.fit_hazard(
            Xc, names, 1, np.ones(2), t_obs, event, family=family
        )
        # Two active covariates -> two beta values, not two plus a shape.
        assert len(fit["beta"]) == 2
        assert fit["n_params"] == (3 if family == "exponential" else 4)


def test_gamma_frailty_group_likelihood_and_predictions():
    from scipy.special import gammaln

    rng = np.random.default_rng(3)
    n = 120
    Xd = np.column_stack([np.ones(n), rng.normal(size=n)])
    t = rng.uniform(1.0, 10.0, n)
    event = rng.integers(0, 2, n)
    groups = np.repeat(np.arange(12), 10)
    base = np.array([np.log(4.0), np.log(1.7), 0.2, -0.3])
    theta = 0.5
    params = np.concatenate([base, [np.log(theta)]])

    nll = ph._neg_log_likelihood(
        params, "weibull", t, event, Xd, group_codes=groups
    )
    hazard = ph._hazard_from(params, "weibull", t, Xd)
    survival_cond = ph._survival_from(params, "weibull", t, Xd)
    inv = 1.0 / theta
    reference = 0.0
    for group in np.unique(groups):
        mask = groups == group
        d = float(np.sum(event[mask]))
        H = float(np.sum(-np.log(survival_cond[mask])))
        lh = float(np.sum(event[mask] * np.log(hazard[mask])))
        reference += (
            lh + gammaln(inv + d) - gammaln(inv)
            - inv * np.log(theta) - (inv + d) * np.log(inv + H)
        )
    assert nll == pytest.approx(-reference, rel=1e-10, abs=1e-10)

    # Marginal survival under frailty differs from the conditional curve.
    marginal = ph._survival_from(
        params, "weibull", t, Xd, frailty_theta=theta
    )
    assert not np.allclose(marginal, survival_cond)
    assert np.all(marginal >= survival_cond - 1e-12)


def test_markov_transitions_stay_within_segments():
    states = np.array([1, 2, 2, 1, 1, 2, 2, 1])
    Xd = np.zeros((len(states), 1))
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    tr = fit_transitions(states, Xd, n_states=2, group_ids=groups)
    # Four segments * one transition each, not seven row-to-row links.
    assert tr["n_trans"] == 4


def test_markov_treatment_is_a_covariate():
    states = np.array([1, 2, 1, 2, 1, 2])
    Xd = np.zeros((len(states), 1))
    groups = np.array([0, 0, 1, 1, 2, 2])
    treatment = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    plain = fit_transitions(states, Xd, n_states=2, group_ids=groups)
    with_treatment = fit_transitions(
        states, Xd, n_states=2, group_ids=groups,
        treatment=treatment, has_treatment=True,
    )
    assert with_treatment["b1"].shape[-1] == plain["b1"].shape[-1] + 1
    assert with_treatment["n_params"] > plain["n_params"]


def test_pipeline_marks_only_first_treatment_per_segment(monkeypatch):
    rows = []
    for seg, flags in ((10, (0, 1, 1)), (20, (1, 0, 0))):
        for t, flag in enumerate(flags, start=1):
            rows.append({
                "sample_id": seg,
                "psi": 5.0 - 0.3 * t,
                "age": float(t),
                "aadt": 1000.0 + t,
                "treat": flag,
            })
    df = pd.DataFrame(rows)
    captured = {}

    def fake_fit_hazard(*args, **kwargs):
        # fit_hazard(Xc, names, form, lam_vec, t, event, ...)
        captured["event"] = np.asarray(args[5])
        return {"bic": 1.0, "beta": np.zeros(1), "params": np.zeros(1)}

    monkeypatch.setattr(pipeline, "fit_hazard", fake_fit_hazard)

    seg_ids = np.sort(df["sample_id"].unique())
    evaluator = PavementDeteriorationEvaluator(
        df=df,
        id_col="sample_id",
        psi_col="psi",
        cont_vars=["age", "aadt"],
        cat_vars=[],
        constraints=Constraints(),
        time_col="age",
        treatment_col="treat",
        hazard_time_mode="first",
    )
    structure = {
        "K": 1,
        "membership": np.zeros(len(seg_ids), dtype=int),
        "var_mask": np.array([[True, True]]),
        "form": np.array([1]),
        "lam": np.ones((1, 2)),
        "shape": [None],
        "R": 2,
        "theta": [[2.5]],
        "markov_on": [False],
        "hazard_on": [True],
        "hazard_family": "weibull",
        "gp_tree": None,
    }
    # min_cluster_size default is 50; this tiny fixture needs the guard lowered.
    evaluator.constraints.min_cluster_size = 1
    evaluator.evaluate(structure)
    assert captured["event"].tolist() == [0, 1, 0, 1, 0, 0]


def test_pipeline_recurrent_hazard_clock(monkeypatch):
    rows = []
    for seg in (10, 20):
        for t, flag in zip((1, 2, 3, 4), (0, 1, 0, 1)):
            rows.append({
                "sample_id": seg,
                "psi": 5.0 - 0.2 * t,
                "age": float(t),
                "aadt": 1000.0 + t,
                "treat": flag,
            })
    df = pd.DataFrame(rows)
    captured = {}

    def fake_fit_hazard(*args, **kwargs):
        captured["t"] = np.asarray(args[4])
        captured["event"] = np.asarray(args[5])
        return {"bic": 1.0, "beta": np.zeros(1), "params": np.zeros(1)}

    monkeypatch.setattr(pipeline, "fit_hazard", fake_fit_hazard)
    seg_ids = np.sort(df["sample_id"].unique())
    evaluator = PavementDeteriorationEvaluator(
        df=df,
        id_col="sample_id",
        psi_col="psi",
        cont_vars=["age", "aadt"],
        cat_vars=[],
        constraints=Constraints(),
        time_col="age",
        treatment_col="treat",
        hazard_time_mode="recurrent",
    )
    evaluator.constraints.min_cluster_size = 1
    structure = {
        "K": 1,
        "membership": np.zeros(len(seg_ids), dtype=int),
        "var_mask": np.array([[True, True]]),
        "form": np.array([1]),
        "lam": np.ones((1, 2)),
        "shape": [None],
        "R": 2,
        "theta": [[2.5]],
        "markov_on": [False],
        "hazard_on": [True],
        "hazard_family": "weibull",
        "gp_tree": None,
    }
    evaluator.evaluate(structure)
    assert captured["event"].tolist() == [0, 1, 0, 1, 0, 1, 0, 1]
    assert captured["t"].tolist() == [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]


def test_pavement_objective_uses_composite_bic():
    df = pd.DataFrame({
        "sample_id": np.repeat(np.arange(10), 3),
        "psi": 5.0 - 0.2 * np.tile(np.arange(3), 10),
        "age": np.tile(np.arange(1, 4), 10).astype(float),
        "aadt": 1000.0 + np.tile(np.arange(3), 10),
    })
    membership = np.zeros(10, dtype=int)
    mo = PavementMultiObjectiveEvaluator(
        df=df,
        id_col="sample_id",
        psi_col="psi",
        cont_vars=["age", "aadt"],
        cat_vars=[],
        membership=membership,
        constraints=Constraints(),
        enable_markov=True,
        enable_hazard=True,
        enable_temporal=False,
    )

    def fake_evaluate(structure):
        return EvalResult(
            bic_tot=100.0,
            bic_reg=60.0,
            bic_mk=20.0,
            bic_haz=20.0,
            fits={},
        )

    mo.base.evaluate = fake_evaluate
    vector = np.array([1, 1, 1, 1, 0], dtype=int)
    objective = mo.fitness(vector)
    assert objective[0] == pytest.approx(100.0)
    key = tuple(vector.tolist())
    assert mo._aux[key]["bic_composite"] == pytest.approx(100.0)
    assert mo._aux[key]["bic_regression"] == pytest.approx(60.0)

def test_holdout_ols_and_temporal_use_same_response_scale():
    train = pd.DataFrame({
        "sample_id": [1, 1, 1],
        "psi": [2.5, 3.0, 3.5],
        "age": [1.0, 2.0, 3.0],
        "aadt": [1.0, 2.0, 3.0],
    })
    test = pd.DataFrame({
        "sample_id": [1, 1, 1],
        "psi": [4.0, 4.5, 5.0],
        "age": [4.0, 5.0, 6.0],
        "aadt": [4.0, 5.0, 6.0],
    })
    membership = np.zeros(1, dtype=int)
    mo = PavementMultiObjectiveEvaluator(
        df=train, id_col="sample_id", psi_col="psi",
        cont_vars=["aadt"], cat_vars=[], membership=membership,
        constraints=Constraints(), test_df=test,
        enable_temporal=True,
    )
    st = {
        "K": 1, "membership": membership,
        "var_mask": np.array([[True]]),
        "form": np.array([1]), "lam": np.ones((1, 1)),
        "shape": [None], "R": 4, "theta": [[2.5]],
        "markov_on": [False], "hazard_on": [False],
        "hazard_family": "weibull", "gp_tree": None,
        "temporal_models": ["ols"],
    }
    res_ols = EvalResult(0.0, 0.0, 0.0, 0.0, fits={0: {}})
    assert mo._holdout_logrmse(st, res_ols) == pytest.approx(0.0, abs=1e-10)

    st_ar1 = dict(st, temporal_models=["ar1"])
    fit = {"coefficients": np.array([2.0, 0.5]), "rho_ar1": 0.0}
    res_ar1 = EvalResult(0.0, 0.0, 0.0, 0.0, fits={0: {}},
                         temporal={0: {"fit": fit}})
    assert mo._holdout_logrmse(st_ar1, res_ar1) == pytest.approx(0.0, abs=1e-10)


def test_fit_hazard_accepts_gp_and_frailty():
    rng = np.random.default_rng(4)
    n = 80
    Xc = np.column_stack([rng.uniform(1.0, 5.0, n),
                          rng.uniform(1.0, 5.0, n)])
    t = rng.uniform(1.0, 10.0, n)
    event = rng.integers(0, 2, n)
    groups = np.repeat(np.arange(8), 10)
    fit = ph.fit_hazard(
        Xc, ["aadt", "age"], 11, np.ones(2), t, event,
        family="weibull",
        gp_callable=lambda X, _names: X[:, :1],
        group_ids=groups, frailty=True,
    )
    assert fit["beta"].shape == (1,)
    assert fit["frailty_theta"] is not None
