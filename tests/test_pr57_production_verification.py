"""Independent verification requested for PR #57.

These tests deliberately exercise production entry points and numerical
cross-checks rather than only the helper API in ``significance.py``.
"""

from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from metacountregressor.main_hpc import ModelSpec, print_summary
from metacountregressor.significance import (
    RankingPolicy,
    covariance_from_hessian,
    inference_from_covariance,
    inference_from_hessian,
    normal_wald_pvalue,
)


def _fake_fit_table(marker: str) -> pd.DataFrame:
    rows = [
        {"Parameter": "alpha0", "Estimate": 0.5, "Std.Err": 0.10,
         "p-value": 1e-4},
        {"Parameter": "alpha[X]", "Estimate": 0.4, "Std.Err": 0.10,
         "p-value": 1e-3},
    ]
    if marker == "A":
        # One required coefficient is deliberately insignificant.
        rows.append({"Parameter": "alpha[W]", "Estimate": 0.05, "Std.Err": 0.10,
                     "p-value": 0.25})
    rows.append({"Parameter": "beta0", "Estimate": 1.0, "Std.Err": 0.10,
                 "p-value": 1e-4})
    return pd.DataFrame(rows)


def test_production_experiment_builder_run_selects_by_ranking_policy(monkeypatch):
    """The public ExperimentBuilder.run path must change the final model.

    Candidate A has the better BIC (100 vs 103) but one insignificant
    coefficient.  Candidate B has slightly worse BIC and only supported
    coefficients.  BIC chooses A; both significance modes must choose B.
    """

    import metacountregressor.experiment_package as ep

    class FakeCMFEvaluator:
        vars = ["X", "W"]
        allowed_roles = {"X": [0, 1], "W": [0, 1]}
        allowed_distributions = {"X": ["normal"], "W": ["normal"]}
        max_latent_classes = 1
        cmf_metadata = {"family": "cmf", "driver": "jax_count"}

        def __init__(self):
            self.cache = {}

        def build_spec(self, decision):
            roles = list(np.asarray(decision, dtype=int).reshape(-1)[:2])
            if roles == [1, 1]:
                marker, fixed = "A", ["X", "W"]
            elif roles == [1, 0]:
                marker, fixed = "B", ["X"]
            else:
                return None
            return {
                "fixed_terms": fixed,
                "rdm_terms": [],
                "rdm_cor_terms": [],
                "grouped_terms": [],
                "hetro_in_means": [],
                "zi_terms": [],
                "membership_terms": [],
                "dispersion": 0,
                "latent_classes": 1,
                "model": "poisson",
                "marker": marker,
            }

    class FakeMultiStartSA:
        def __init__(self, evaluator, dimension, **kwargs):
            self.evaluator = evaluator
            self.results = [{"search_stats": None, "stats_csv": None}]

        def optimize(self):
            a = np.array([1, 1, 0, 0, 0])
            b = np.array([1, 0, 0, 0, 0])
            self.evaluator.cache = {
                tuple(a): 100.0,
                tuple(b): 103.0,
            }
            return np.array([a, b]), np.array([100.0, 103.0])

    def fake_fit(self, manual_spec, model="poisson", R=200,
                 print_report=False, **kwargs):
        return {
            "summary": _fake_fit_table(manual_spec["marker"]),
            "spec": dict(manual_spec),
        }

    monkeypatch.setattr(ep, "MultiStartSA", FakeMultiStartSA)
    monkeypatch.setattr(ep.ExperimentBuilder, "fit_manual_model", fake_fit)
    df = pd.DataFrame(
        {
            "ID": np.arange(6),
            "FREQ": np.ones(6),
            "X": np.ones(6),
            "W": np.ones(6),
        }
    )

    def run(policy):
        builder = ep.ExperimentBuilder(
            df=df, id_col="ID", y_col="FREQ", offset_col=None
        )
        with contextlib.redirect_stdout(io.StringIO()):
            return builder.run(
                FakeCMFEvaluator(),
                algo="sa",
                max_iter=1,
                refit=False,
                ranking_policy=policy,
                ranking_max_candidates=2,
            )

    bic = run(None)
    penalized = run(
        RankingPolicy(mode="significance_penalized", penalty_per_term=5.0)
    )
    constrained = run("significance_constrained")
    weak_penalty = run(
        RankingPolicy(mode="significance_penalized", penalty_per_term=1.0)
    )

    # BIC: A wins (100 < 103) even though W is insignificant.
    assert bic["best_solution"].tolist() == [1, 1, 0, 0, 0]
    assert bic["best_score"] == pytest.approx(100.0)
    assert bic["model_spec"]["marker"] == "A"

    # Penalized: A scores 100 + 5 = 105, so B (103) wins.
    assert penalized["best_solution"].tolist() == [1, 0, 0, 0, 0]
    assert penalized["best_score"] == pytest.approx(103.0)
    assert penalized["model_spec"]["marker"] == "B"
    assert penalized["significance_ranking"]["winner"]["candidate_id"] == "1,0,0,0,0"
    assert penalized["significance_ranking"]["winner"]["eligible"] is True
    assert "fit_result" in penalized

    # Constrained: A is excluded, so B is the only eligible winner.
    assert constrained["best_solution"].tolist() == [1, 0, 0, 0, 0]
    assert constrained["best_score"] == pytest.approx(103.0)
    assert constrained["model_spec"]["marker"] == "B"
    assert constrained["significance_ranking"]["winner"]["candidate_id"] == "1,0,0,0,0"

    # A small penalty does not overcome the BIC advantage: policy config matters.
    assert weak_penalty["best_solution"].tolist() == [1, 1, 0, 0, 0]
    assert weak_penalty["best_score"] == pytest.approx(100.0)
    assert weak_penalty["significance_ranking"]["winner"]["score"] == pytest.approx(101.0)
    assert weak_penalty["model_spec"]["marker"] == "A"


def test_observed_information_hessian_agrees_with_independent_differences():
    """Production CMF objective: JAX Hessian vs finite-difference Hessian."""

    import jax
    import jax.numpy as jnp
    import metacountregressor.GA_CMF_AADT_JAX as G

    rng = np.random.default_rng(3)
    n = 140
    aadt = rng.uniform(5000.0, 20000.0, n)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    length = rng.uniform(0.5, 2.0, n)
    eta = -8.0 + 0.35 * x + (0.9 + 0.15 * z) * np.log(aadt)
    y = rng.poisson(np.exp(eta) * length)
    df = pd.DataFrame(
        {"FREQ": y, "AADT": aadt, "LENGTH": length, "X": x, "Z": z}
    )

    with contextlib.redirect_stdout(io.StringIO()):
        (
            result,
            y_j,
            a_j,
            b_j,
            l_j,
            draws,
            _std_info,
            offset,
        ) = G.fit_final_model(
            df,
            ["X"],
            ["Z"],
            [False],
            [False],
            model="poisson",
            R=4,
            integration="halton",
        )

    objective = G.make_objective(
        y_j, a_j, b_j, l_j, (False,), (False,), draws, 4, "poisson",
        offset, None, "halton", 7,
    )
    params = np.asarray(result.params, dtype=float)
    hessian_jax = np.asarray(
        jax.hessian(objective)(jnp.asarray(params)), dtype=float
    )

    # Independent second-order central differences of scalar objective values.
    h = 1e-4
    hessian_fd = np.zeros_like(hessian_jax)
    f0 = float(objective(jnp.asarray(params)))
    for i in range(params.size):
        ei = np.zeros(params.size)
        ei[i] = h
        hessian_fd[i, i] = (
            float(objective(jnp.asarray(params + ei)))
            - 2.0 * f0
            + float(objective(jnp.asarray(params - ei)))
        ) / (h * h)
        for j in range(i + 1, params.size):
            ej = np.zeros(params.size)
            ej[j] = h
            value = (
                float(objective(jnp.asarray(params + ei + ej)))
                - float(objective(jnp.asarray(params + ei - ej)))
                - float(objective(jnp.asarray(params - ei + ej)))
                + float(objective(jnp.asarray(params - ei - ej)))
            ) / (4.0 * h * h)
            hessian_fd[i, j] = hessian_fd[j, i] = value

    assert np.isfinite(hessian_jax).all()
    assert np.isfinite(hessian_fd).all()
    relative_error = np.linalg.norm(hessian_jax - hessian_fd) / np.linalg.norm(
        hessian_jax
    )
    assert relative_error < 1e-4

    # Standard errors from the production Hessian equal the inverse of the
    # independent numerical Hessian.
    labels = G._param_labels(["X"], ["Z"], [False], [False], "poisson")
    inferred = inference_from_hessian(hessian_jax, params, labels)
    assert inferred.available.all()
    expected_cov = np.linalg.inv(hessian_fd)
    expected_se = np.sqrt(np.diag(expected_cov))
    assert np.allclose(inferred.standard_errors, expected_se, rtol=1e-2)
    assert np.allclose(inferred.covariance, expected_cov, rtol=1e-2)
    expected_p = [
        normal_wald_pvalue(e, s)
        for e, s in zip(params, expected_se)
    ]
    assert np.allclose(inferred.p_values, expected_p, rtol=5e-2, atol=1e-12)


def test_covariance_alignment_and_permutation_match_parameter_indices():
    cov = np.array(
        [
            [0.010, 0.002, -0.001],
            [0.002, 0.040, 0.003],
            [-0.001, 0.003, 0.090],
        ]
    )
    estimates = np.array([0.20, -0.30, 0.40])
    names = ["a", "b", "c"]
    result = inference_from_covariance(estimates, cov, names)
    expected_se = np.sqrt(np.diag(cov))
    assert np.allclose(result.standard_errors, expected_se)
    assert np.allclose(
        result.p_values,
        [normal_wald_pvalue(e, s) for e, s in zip(estimates, expected_se)],
    )
    assert result.p_values[1] == pytest.approx(
        normal_wald_pvalue(-0.30, 0.20)
    )
    assert result.p_values[1] != pytest.approx(result.p_values[0])

    order = [2, 0, 1]
    permuted = inference_from_covariance(
        estimates[order],
        cov[np.ix_(order, order)],
        [names[i] for i in order],
    )
    assert np.allclose(permuted.standard_errors, expected_se[order])
    assert np.allclose(permuted.p_values, result.p_values[order])


def test_delta_method_standard_errors_match_independent_jacobian():
    raw_names = ["u", "v"]
    raw_estimates = np.array([0.5, -0.8])
    hessian = np.array([[5.0, 1.0], [1.0, 3.0]])
    raw_covariance = np.linalg.inv(hessian)

    def transform(raw):
        return np.array([raw[0], raw[1] ** 2, raw[0] * raw[1]])

    # Independent numerical Jacobian.
    step = 1e-6
    jacobian = np.zeros((3, 2))
    for i in range(2):
        delta = np.zeros(2)
        delta[i] = step
        jacobian[:, i] = (
            transform(raw_estimates + delta)
            - transform(raw_estimates - delta)
        ) / (2.0 * step)

    reported = transform(raw_estimates)
    reported_names = ["u", "v_squared", "u_times_v"]
    result = inference_from_hessian(
        hessian,
        reported,
        reported_names,
        raw_names=raw_names,
        jacobian=jacobian,
    )
    expected_cov = jacobian @ raw_covariance @ jacobian.T
    expected_se = np.sqrt(np.diag(expected_cov))
    assert result.available.all()
    assert np.allclose(result.covariance, expected_cov, rtol=1e-10)
    assert np.allclose(result.standard_errors, expected_se, rtol=1e-10)
    assert np.allclose(
        result.p_values,
        [normal_wald_pvalue(e, s) for e, s in zip(reported, expected_se)],
        rtol=1e-10,
    )


def test_boundary_random_effect_sd_has_no_ordinary_wald_p_value_in_report():
    from metacountregressor.main_hpc import print_summary

    spec = ModelSpec(
        Kf=1,
        Kr_ind=1,
        Kr_cor=0,
        Kg=0,
        Kh=0,
        model="poisson",
        fixed_names=("x",),
        random_ind_names=("r",),
        random_ind_dists=("normal",),
    )
    result = SimpleNamespace(params=np.array([0.5, 0.0, 0.4], dtype=float))
    with contextlib.redirect_stdout(io.StringIO()):
        table = print_summary(
            result,
            lambda p: 0.0,
            {"y": np.zeros((8, 1), dtype=float)},
            spec,
            None,
            se=np.array([0.10, 0.20, 0.05]),
            return_df=True,
        )
    sd_row = table.loc[table["Parameter"] == "sd(r)"].iloc[0]
    mean_row = table.loc[table["Parameter"] == "mean(r)"].iloc[0]
    assert np.isnan(sd_row["z-value"])
    assert np.isnan(sd_row["p-value"])
    assert np.isfinite(mean_row["z-value"])
    assert np.isfinite(mean_row["p-value"])
