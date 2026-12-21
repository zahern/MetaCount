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


def test_optimizer_convergence_reads_jaxopt_state_success():
    import metacountregressor.GA_CMF_AADT_JAX as G

    assert G._optimizer_converged(
        SimpleNamespace(state=SimpleNamespace(success=True))
    ) is True
    assert G._optimizer_converged(
        SimpleNamespace(state=SimpleNamespace(success=False))
    ) is False
    assert G._optimizer_converged(SimpleNamespace(success=False)) is False
    assert G._optimizer_converged(
        SimpleNamespace(state=SimpleNamespace(error=float("nan")))
    ) is False
    assert G._optimizer_converged(SimpleNamespace(params=np.zeros(2))) is True


def test_default_bic_keeps_legacy_cmf_fitness_while_policy_modes_use_raw_bic(
    monkeypatch,
):
    import metacountregressor.GA_CMF_AADT_JAX as G
    from metacountregressor.family_search import CMFMetaheuristicObjective

    data = pd.DataFrame(
        {
            "FREQ": np.ones(8),
            "AADT": np.linspace(1000, 5000, 8),
            "LENGTH": np.ones(8),
            "X": np.linspace(-1, 1, 8),
            "W": np.linspace(1, -1, 8),
        }
    )

    def fake_eval(*args, **kwargs):
        info = {
            "bic": 100.0,
            "fitness": 105.0,
            "n_insig": 1,
            "coefficients": {"alpha0": 0.2, "alpha[X]": 0.4, "alpha[W]": 0.03,
                             "beta0": 1.0},
            "standard_errors": {"alpha0": 0.1, "alpha[X]": 0.1, "alpha[W]": 0.1,
                                "beta0": 0.1},
            "p_values": {"alpha0": 0.001, "alpha[X]": 0.001, "alpha[W]": 0.25,
                         "beta0": 0.001},
            "p_values_available": {"alpha0": True, "alpha[X]": True,
                                   "alpha[W]": True, "beta0": True},
        }
        return 105.0, info

    monkeypatch.setattr(G, "evaluate_model", fake_eval)
    vector = [1, 1, 1, 0, 0, 0]
    bic_obj = CMFMetaheuristicObjective(data, ["X"], ["W"], R=2)
    bic_result = bic_obj.get_fitness(vector)
    assert bic_result["bic"] == pytest.approx(105.0)
    assert bic_result["bic_raw"] == pytest.approx(100.0)

    policy_obj = CMFMetaheuristicObjective(
        data, ["X"], ["W"], R=2,
        ranking_policy=RankingPolicy(mode="significance_penalized",
                                     penalty_per_term=2.0),
    )
    policy_result = policy_obj.get_fitness(vector)
    assert policy_result["bic"] == pytest.approx(102.0)
    assert policy_result["bic_raw"] == pytest.approx(100.0)


def test_boundary_names_keep_offdiag_cholesky_and_fallback_classification():
    from metacountregressor.family_search import candidate_from_cmf_info
    from metacountregressor.significance import (
        is_boundary_term_name,
        is_excluded_term_name,
    )

    assert is_boundary_term_name("sd(r)") is True
    assert is_boundary_term_name("group_sd(r)") is True
    assert is_boundary_term_name("chol(r,r)") is True
    assert is_boundary_term_name("chol(b,a)") is False
    assert is_excluded_term_name("log_theta") is True
    assert is_excluded_term_name("chol(b,a)") is False

    candidate = candidate_from_cmf_info(
        {
            "bic": 10.0,
            "p_values": {
                "alpha[X]": 0.01,
                "sigma_alpha[X]": 0.0001,
                "log_theta": 0.0001,
            },
        },
        bic=10.0,
        candidate_id="fallback",
    )
    terms = {t.name: t for t in candidate.terms}
    assert terms["alpha[X]"].required is True
    assert terms["alpha[X]"].available is True
    assert terms["sigma_alpha[X]"].required is False
    assert terms["sigma_alpha[X]"].available is False
    assert np.isnan(terms["sigma_alpha[X]"].p_value)
    assert terms["log_theta"].required is False


def _rerank_fake_builder(pvalue: float):
    class FakeBuilder:
        def fit_manual_model(self, manual_spec, model="poisson", R=200,
                             print_report=False, **kwargs):
            return {
                "summary": pd.DataFrame(
                    [
                        {"Parameter": "alpha0", "Estimate": 0.5,
                         "Std.Err": 0.1, "p-value": 1e-4},
                        {"Parameter": "alpha[X]", "Estimate": 0.4,
                         "Std.Err": 0.1, "p-value": pvalue},
                    ]
                )
            }
    return FakeBuilder()


class _RerankFakeEvaluator:
    cmf_metadata = {"family": "cmf"}

    def __init__(self, cache):
        self.cache = dict(cache)

    def build_spec(self, decision):
        return {
            "fixed_terms": ["X"],
            "rdm_terms": [],
            "rdm_cor_terms": [],
            "grouped_terms": [],
            "hetro_in_means": [],
            "zi_terms": [],
            "membership_terms": [],
            "dispersion": 0,
            "latent_classes": 1,
            "model": "poisson",
        }


def test_rerank_clears_stale_winner_when_no_candidate_is_eligible():
    from metacountregressor.family_search import rerank_hierarchical_cmf_result

    evaluator = _RerankFakeEvaluator({(1, 0, 0, 0, 0): 100.0})
    result = {
        "solutions": [np.array([1, 0, 0, 0, 0])],
        "scores": [100.0],
        "best_solution": np.array([1, 0, 0, 0, 0]),
        "best_score": 100.0,
        "model_spec": {"marker": "stale"},
    }
    out = rerank_hierarchical_cmf_result(
        _rerank_fake_builder(0.25),
        evaluator,
        result,
        "significance_constrained",
        final_R=2,
        max_candidates=1,
    )
    assert out["ranking_status"] == "no_eligible_candidate"
    assert out["best_solution"] is None
    assert out["best_score"] is None
    assert out["model_spec"] is None
    assert out.get("fit_result") is None
    assert out["significance_ranking"]["winner_eligible"] is False


def test_rerank_multi_objective_cache_orders_by_bic_not_rmse():
    from metacountregressor.family_search import rerank_hierarchical_cmf_result

    # Old code sorted by min([BIC, RMSE]); B has smaller RMSE (1) than A (5)
    # but a worse BIC (101 vs 100). Correct ordering picks A.
    a = (1, 0, 0, 0, 0)
    b = (1, 1, 0, 0, 0)
    evaluator = _RerankFakeEvaluator({a: [100.0, 5.0], b: [101.0, 1.0]})
    result = {
        "solutions": np.array([a, b]),
        "scores": np.array([[100.0, 5.0], [101.0, 1.0]]),
        "best_solution": np.array(a),
        "best_score": 100.0,
    }
    out = rerank_hierarchical_cmf_result(
        _rerank_fake_builder(0.001),
        evaluator,
        result,
        "significance_penalized",
        final_R=2,
        max_candidates=2,
    )
    assert out["best_solution"].tolist() == list(a)
    assert out["significance_ranking"]["winner"]["candidate_id"] == "1,0,0,0,0"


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



def _agds_data():
    return pd.DataFrame(
        {
            "FREQ": np.ones(6),
            "AADT": np.linspace(1000.0, 6000.0, 6),
            "LENGTH": np.ones(6),
            "X": np.linspace(-1.0, 1.0, 6),
            "W": np.linspace(1.0, -1.0, 6),
        }
    )


def _agds_fake_refit(data, spec, R=300, integration="halton", **kwargs):
    upper = list(spec["upper"])
    labels = ["alpha0"] + [f"alpha[{v}]" for v in upper] + ["beta0"]
    params = []
    for label in labels:
        if label == "alpha0":
            params.append(0.5)
        elif label == "beta0":
            params.append(1.0)
        elif label == "alpha[W]":
            params.append(0.02)
        else:
            params.append(0.4)
    cov = np.diag(np.full(len(labels), 0.01))
    hessian = np.diag(np.full(len(labels), 100.0))
    bic = 100.0 if "W" in upper else 101.0
    return SimpleNamespace(
        result=SimpleNamespace(
            params=np.asarray(params),
            state=SimpleNamespace(success=True),
        ),
        labels=tuple(labels),
        cov=cov,
        hessian=hessian,
        bic=bic,
    )


def _agds_layouts():
    # K=2, genes="slots": [inc0, inc1, up0, up1, lo0, lo1, model, rho].
    a = [1, 1, 1, 1, 0, 0, 1, 0]  # X + W, W insignificant at refit
    b = [1, 0, 1, 0, 0, 0, 1, 0]  # X only, all significant
    return a, b


def test_agds_default_bic_preserves_legacy_fitness(monkeypatch):
    import metacountregressor.GA_CMF_AADT_JAX as G
    from metacountregressor.cmf_agds_search import CMFAGDSObjective

    def fake_eval(*args, **kwargs):
        return 105.0, {"bic": 100.0, "n_insig": 1}

    monkeypatch.setattr(G, "evaluate_model", fake_eval)
    obj = CMFAGDSObjective(
        _agds_data(),
        ["X", "W"],
        R=2,
        n_hops=0,
        allow_models=("poisson",),
        allow_dists=("normal",),
        allow_rho=(0.0,),
    )
    layout = [1, 0, 1, 0, 0, 0, 1, 0]
    result = obj.get_fitness(layout)
    assert result["bic"] == pytest.approx(105.0)
    assert result["bic_raw"] == pytest.approx(100.0)


def test_agds_significance_final_selection_refits_and_applies_policy(monkeypatch):
    import metacountregressor.cmf_agds_search as agds_mod

    a, b = _agds_layouts()

    class FakeAGDS:
        def __init__(self, obj, **kwargs):
            self.obj = obj

        def run(self):
            self.obj.cache = {
                ("a",): {"layout": list(a), "bic": 100.0},
                ("b",): {"layout": list(b), "bic": 101.0},
            }
            return (list(a), 100.0)

    monkeypatch.setattr(agds_mod, "SparseEA_AGDS", FakeAGDS)
    monkeypatch.setattr(agds_mod, "refit_and_report", _agds_fake_refit)

    def run(policy):
        return agds_mod.run_agds_search(
            _agds_data(),
            ["X", "W"],
            seeds=[0],
            pop_size=2,
            generations=1,
            R=2,
            n_hops=0,
            allow_models=("poisson",),
            allow_dists=("normal",),
            allow_rho=(0.0,),
            ranking_policy=policy,
            ranking_final_R=2,
            ranking_max_candidates=2,
        )[0]

    constrained = run(RankingPolicy(mode="significance_constrained"))
    assert constrained["layout"] == b
    assert constrained["spec"]["upper"] == ["X"]
    assert constrained["ranking_eligible"] is True
    assert constrained["significance_ranking"]["winner_eligible"] is True
    assert constrained["significance_ranking"]["winner"]["insignificant_terms"] == []

    strong = run(RankingPolicy(mode="significance_penalized", penalty_per_term=5.0))
    assert strong["layout"] == b
    assert strong["significance_ranking"]["winner"]["score"] == pytest.approx(101.0)

    weak = run(RankingPolicy(mode="significance_penalized", penalty_per_term=0.5))
    assert weak["layout"] == a
    assert weak["fitness"] == pytest.approx(100.0)
    assert weak["bic_raw"] == pytest.approx(100.0)
    assert weak["ranking_score"] == pytest.approx(100.5)
    assert weak["significance_ranking"]["winner"]["score"] == pytest.approx(100.5)


def test_agds_significance_clears_candidate_when_no_refit_is_eligible(monkeypatch):
    import metacountregressor.cmf_agds_search as agds_mod

    a, _ = _agds_layouts()

    class FakeAGDS:
        def __init__(self, obj, **kwargs):
            self.obj = obj

        def run(self):
            self.obj.cache = {("a",): {"layout": list(a), "bic": 100.0}}
            return (list(a), 100.0)

    def all_insignificant(data, spec, **kwargs):
        report = _agds_fake_refit(data, spec, **kwargs)
        labels = list(report.labels)
        report.cov = np.diag(np.full(len(labels), 1.0))
        report.result.params = np.zeros(len(labels), dtype=float)
        return report

    monkeypatch.setattr(agds_mod, "SparseEA_AGDS", FakeAGDS)
    monkeypatch.setattr(agds_mod, "refit_and_report", all_insignificant)
    out = agds_mod.run_agds_search(
        _agds_data(),
        ["X", "W"],
        seeds=[0],
        pop_size=2,
        generations=1,
        R=2,
        n_hops=0,
        allow_models=("poisson",),
        allow_dists=("normal",),
        allow_rho=(0.0,),
        ranking_policy="significance_constrained",
        ranking_final_R=2,
    )[0]
    assert out["layout"] is None
    assert out["spec"] is None
    assert out["ranking_eligible"] is False
    assert out["significance_ranking"]["winner_eligible"] is False


def test_agds_multiobjective_policy_selection_uses_policy_not_n_insig(monkeypatch):
    import metacountregressor.cmf_agds_search as agds_mod

    a, b = _agds_layouts()
    archive = [
        {"layout": list(a), "bic": 100.5, "n_insig": 1},
        {"layout": list(b), "bic": 101.0, "n_insig": 0},
    ]

    class FakeAGDS:
        def __init__(self, obj, **kwargs):
            self.obj = obj

        def run(self):
            return (
                list(a),
                {"bic": 100.5, "n_insig": 1},
                archive,
                None,
            )

    monkeypatch.setattr(agds_mod, "SparseEA_AGDS", FakeAGDS)
    monkeypatch.setattr(agds_mod, "refit_and_report", _agds_fake_refit)
    out = agds_mod.run_agds_search(
        _agds_data(),
        ["X", "W"],
        seeds=[0],
        pop_size=2,
        generations=1,
        R=2,
        n_hops=0,
        allow_models=("poisson",),
        allow_dists=("normal",),
        allow_rho=(0.0,),
        pareto=True,
        ranking_policy=RankingPolicy(
            mode="significance_penalized", penalty_per_term=0.5
        ),
        ranking_final_R=2,
        ranking_max_candidates=2,
    )[0]
    assert out["layout"] == a
    assert out["significance_ranking"]["winner"]["score"] == pytest.approx(100.5)


def test_agds_significance_marks_nonconverged_refit_ineligible(monkeypatch):
    import metacountregressor.cmf_agds_search as agds_mod

    a, _ = _agds_layouts()

    class FakeAGDS:
        def __init__(self, obj, **kwargs):
            self.obj = obj

        def run(self):
            self.obj.cache = {("a",): {"layout": list(a), "bic": 100.0}}
            return (list(a), 100.0)

    def nonconverged(data, spec, **kwargs):
        report = _agds_fake_refit(data, spec, **kwargs)
        report.result.state.success = False
        return report

    monkeypatch.setattr(agds_mod, "SparseEA_AGDS", FakeAGDS)
    monkeypatch.setattr(agds_mod, "refit_and_report", nonconverged)
    out = agds_mod.run_agds_search(
        _agds_data(),
        ["X", "W"],
        seeds=[0],
        pop_size=2,
        generations=1,
        R=2,
        n_hops=0,
        allow_models=("poisson",),
        allow_dists=("normal",),
        allow_rho=(0.0,),
        ranking_policy=RankingPolicy(
            mode="significance_penalized", penalty_per_term=5.0
        ),
        ranking_final_R=2,
    )[0]
    assert out["layout"] is None
    assert out["ranking_eligible"] is False
    assert out["significance_ranking"]["winner_eligible"] is False
    assert out["significance_ranking"]["ranked"][0]["refit_ok"] is False


def test_agds_significance_rejects_indefinite_refit_hessian(monkeypatch):
    import metacountregressor.cmf_agds_search as agds_mod

    a, _ = _agds_layouts()

    class FakeAGDS:
        def __init__(self, obj, **kwargs):
            self.obj = obj

        def run(self):
            self.obj.cache = {("a",): {"layout": list(a), "bic": 100.0}}
            return (list(a), 100.0)

    def indefinite(data, spec, **kwargs):
        report = _agds_fake_refit(data, spec, **kwargs)
        report.hessian = -np.eye(len(report.labels))
        return report

    monkeypatch.setattr(agds_mod, "SparseEA_AGDS", FakeAGDS)
    monkeypatch.setattr(agds_mod, "refit_and_report", indefinite)
    out = agds_mod.run_agds_search(
        _agds_data(),
        ["X", "W"],
        seeds=[0],
        pop_size=2,
        generations=1,
        R=2,
        n_hops=0,
        allow_models=("poisson",),
        allow_dists=("normal",),
        allow_rho=(0.0,),
        ranking_policy="significance_constrained",
        ranking_final_R=2,
    )[0]
    assert out["layout"] is None
    assert out["ranking_eligible"] is False
    decision = out["significance_ranking"]["ranked"][0]
    assert decision["eligible"] is False
    assert all(not t["available"] for t in decision["terms"])
    assert all(np.isnan(t["p_value"]) for t in decision["terms"])


def test_stationary_gradient_check_for_polished_fit_result():
    import jax.numpy as jnp
    from metacountregressor.GA_CMF_AADT_JAX import (
        _stationary_gradient_converged,
    )

    target = jnp.asarray([1.0, -2.0])
    objective = lambda p: jnp.sum((p - target) ** 2)
    bounds = [(-5.0, 5.0), (-5.0, 5.0)]
    assert _stationary_gradient_converged(objective, [1.0, -2.0], bounds)
    assert not _stationary_gradient_converged(objective, [0.0, 0.0], bounds)
    linear = lambda p: -jnp.sum(p)
    assert _stationary_gradient_converged(linear, [1.0], [(0.0, 1.0)])


def test_unified_and_non_cmf_wrappers_reject_significance_policy():
    from metacountregressor.family_search import (
        DurationSearchProblem,
        LinearSearchProblem,
        UnifiedCMFSearchProblem,
    )

    problem = UnifiedCMFSearchProblem(
        builder=object(), evaluator=object(), metadata={}
    )
    with pytest.raises(ValueError, match="delphos_rl"):
        problem.run(algo="delphos_rl", ranking_policy="significance_constrained")
    for wrapper in (LinearSearchProblem(), DurationSearchProblem()):
        with pytest.raises(ValueError, match="CMF searches only"):
            wrapper.run(
                algo="delphos_rl",
                ranking_policy="significance_constrained",
            )

    from metacountregressor.experiment_package import ExperimentBuilder

    df = pd.DataFrame(
        {"ID": np.arange(4), "FREQ": np.ones(4), "X": np.arange(4.0)}
    )
    builder = ExperimentBuilder(df=df, id_col="ID", y_col="FREQ")
    with pytest.raises(ValueError, match="CMF searches only"):
        builder.run(
            LinearSearchProblem(family="linear"),
            ranking_policy="significance_constrained",
        )


def test_cmf_family_search_rejects_ignored_ranking_routes():
    from metacountregressor.family_search import CMFFamilySearchProblem

    problem = CMFFamilySearchProblem(builder=None)
    with pytest.raises(ValueError, match="metaheuristic"):
        problem.run(algo="ga", ranking_policy="significance_constrained")
