"""SIG-01 .. SIG-15: significance-aware ranking and CMF integration regressions."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, norm

from metacountregressor.significance import (
    Candidate,
    RankingPolicy,
    Term,
    boundary_lrt_pvalue,
    covariance_from_hessian,
    evaluate,
    inference_from_covariance,
    inference_from_hessian,
    joint_wald_test,
    normal_wald_pvalue,
    rank,
    terms_from_mapping,
    winner,
)


def _cand(
    cid: str,
    bic: float,
    *,
    p: float = 0.01,
    required: bool = True,
    refit_ok=True,
    terms=None,
    **kwargs,
) -> Candidate:
    if terms is None:
        terms = (
            Term(
                name="x",
                estimate=1.0,
                se=0.25,
                p_value=p,
                required=required,
            ),
        )
    return Candidate(
        id=cid,
        bic=bic,
        terms=tuple(terms),
        refit_ok=refit_ok,
        **kwargs,
    )


# SIG-01: default policy is BIC and remains backward compatible.
def test_sig_01_bic_default_ignores_significance_and_refit_fields():
    assert RankingPolicy().mode == "bic"
    candidates = [
        _cand("bad", 10.0, p=float("nan"), refit_ok=False),
        _cand("good", 5.0, p=0.5, refit_ok=False),
        _cand("wall", 7.0, p=0.01, refit_ok=True),
    ]
    decisions = rank(candidates)
    assert [d.candidate.id for d in decisions] == ["good", "wall", "bad"]
    assert all(d.eligible for d in decisions)
    assert winner(candidates).candidate.id == "good"
    assert winner(candidates, RankingPolicy("significance_constrained")).candidate.id == "wall"


# SIG-02: p-values use the two-sided normal Wald formula and reject bad SEs.
def test_sig_02_normal_wald_formula_and_invalid_standard_errors():
    for beta, se in [(0.0, 1.0), (1.96, 1.0), (-2.5, 0.7), (40.0, 0.2)]:
        expected = float(2.0 * norm.sf(abs(beta / se)))
        assert normal_wald_pvalue(beta, se) == pytest.approx(expected, rel=1e-12)
    assert normal_wald_pvalue(0.0, 0.5) == pytest.approx(1.0)
    for bad_se in (0.0, -1.0, float("nan"), float("inf"), None):
        assert np.isnan(normal_wald_pvalue(1.0, bad_se))
    assert np.isnan(normal_wald_pvalue(float("nan"), 1.0))


# SIG-03: valid Hessian curvature yields covariance/SE/p from the inverse Hessian.
def test_sig_03_valid_hessian_inference_and_convergence_gate():
    hessian = np.array([[4.0, 1.0], [1.0, 3.0]])
    estimates = np.array([0.5, -0.2])
    result = inference_from_hessian(hessian, estimates, ["a", "b"])
    covariance = np.linalg.inv(hessian)
    assert result.available.tolist() == [True, True]
    assert np.allclose(result.covariance, covariance, rtol=1e-12)
    assert np.allclose(result.standard_errors, np.sqrt(np.diag(covariance)))
    expected = [2.0 * norm.sf(abs(e / s)) for e, s in zip(estimates, result.standard_errors)]
    assert np.allclose(result.p_values, expected, rtol=1e-12)
    assert all(np.isfinite(result.p_values))

    stopped = inference_from_hessian(
        hessian, estimates, ["a", "b"], converged=False
    )
    assert stopped.available.tolist() == [False, False]
    assert np.isnan(stopped.p_values).all()
    assert stopped.covariance is None


# SIG-04: singular, indefinite and non-symmetric Hessians report unavailable inference.
def test_sig_04_singular_indefinite_and_non_symmetric_hessians_fail_closed():
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])
    cov, diag = covariance_from_hessian(singular)
    assert cov is None and not diag["available"]
    result = inference_from_hessian(singular, [1.0, 2.0], ["a", "b"])
    assert result.available.tolist() == [False, False]
    assert np.isnan(result.p_values).all()

    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
    cov, diag = covariance_from_hessian(indefinite)
    assert cov is None and diag["n_negative_eigenvalues"] >= 1

    asymmetric = np.array([[1.0, 2.0], [0.0, 1.0]])
    cov, diag = covariance_from_hessian(asymmetric)
    assert cov is None and "symmetric" in diag["reason"]

    # A valid but ill-conditioned matrix is rejected by the requested threshold.
    ill = np.array([[1.0, 1.0 - 1e-8], [1.0 - 1e-8, 1.0]])
    cov, diag = covariance_from_hessian(ill, max_condition=1e6)
    assert cov is None and "ill-conditioned" in diag["reason"]
    ok, diag_ok = covariance_from_hessian(ill, max_condition=1e14)
    assert ok is not None and diag_ok["available"]


# SIG-05: covariance/parameter alignment and delta-method transforms.
def test_sig_05_covariance_alignment_and_parameter_transforms():
    bad = inference_from_covariance(
        [1.0, 2.0, 3.0], np.eye(2), ["a", "b"]
    )
    assert bad.available.tolist() == [False, False, False]
    assert all("does not match" in r for r in bad.reasons)

    bad_cov = inference_from_covariance([1.0, 2.0], np.eye(3), ["a", "b"])
    assert bad_cov.available.tolist() == [False, False]

    hessian = np.array([[4.0, 1.0], [1.0, 3.0]])
    raw_cov = np.linalg.inv(hessian)
    jacobian = np.array([[1.0, 0.0], [1.0, 1.0]])
    transformed = inference_from_hessian(
        hessian,
        [0.5, 0.3],
        ["a", "a_plus_b"],
        raw_names=["a", "b"],
        jacobian=jacobian,
    )
    expected_cov = jacobian @ raw_cov @ jacobian.T
    assert np.allclose(transformed.covariance, expected_cov, rtol=1e-12)
    assert np.allclose(
        transformed.standard_errors, np.sqrt(np.diag(expected_cov)), rtol=1e-12
    )
    assert transformed.available.tolist() == [True, True]
    assert transformed.diagnostics["transformed"] is True

    mismatched = inference_from_hessian(
        hessian, [0.5, 0.3], ["a", "b"], jacobian=np.ones((2, 3))
    )
    assert mismatched.available.tolist() == [False, False]


# SIG-06: zero variance or zero SE is not converted to p=1.
def test_sig_06_zero_variance_and_zero_standard_error_are_unavailable():
    result = inference_from_covariance(
        [1.0, 2.0], np.diag([0.0, 4.0]), ["zero", "ok"]
    )
    assert result.available.tolist() == [False, True]
    assert np.isnan(result.p_values[0])
    assert result.p_values[1] == pytest.approx(2.0 * norm.sf(1.0))
    assert "zero" in result.reasons[0]

    hessian = np.diag([0.0, 1.0])
    cov, diag = covariance_from_hessian(hessian)
    assert cov is None and not diag["available"]

    candidate = _cand(
        "zero-se",
        10.0,
        terms=(Term(name="x", estimate=1.0, se=0.0, p_value=0.99),),
    )
    decision = evaluate(candidate, RankingPolicy("significance_constrained"))
    assert not decision.eligible
    assert np.isnan(decision.terms[0].p_value)
    assert "standard error" in decision.terms[0].reason


# SIG-07: random-effect SDs use boundary-aware inference, never ordinary Wald.
def test_sig_07_boundary_random_effect_sd_uses_boundary_lrt():
    assert boundary_lrt_pvalue(0.0) == 0.5
    assert boundary_lrt_pvalue(-1.0) == 0.5
    assert boundary_lrt_pvalue(2.705543454095404) == pytest.approx(0.05, abs=1e-8)
    assert boundary_lrt_pvalue(3.841458820694124) == pytest.approx(0.025, abs=1e-8)
    assert boundary_lrt_pvalue(10.0) < boundary_lrt_pvalue(5.0)

    wald_only = _cand(
        "wald-sd",
        10.0,
        terms=(
            Term(
                name="sigma_x",
                estimate=0.2,
                se=0.1,
                p_value=0.001,
                kind="sd",
                boundary=True,
                required=True,
            ),
        ),
    )
    decision = evaluate(wald_only, RankingPolicy("significance_constrained"))
    assert not decision.eligible
    assert decision.terms[0].available is False
    assert np.isnan(decision.terms[0].p_value)
    assert "boundary" in decision.terms[0].reason

    lrt = _cand(
        "lrt-sd",
        10.0,
        terms=(
            Term(
                name="sigma_x",
                estimate=0.2,
                se=0.1,
                kind="sd",
                boundary=True,
                boundary_lr=3.841458820694124,
                required=True,
            ),
        ),
    )
    lrt_decision = evaluate(lrt, RankingPolicy("significance_constrained"))
    assert lrt_decision.eligible
    assert lrt_decision.terms[0].p_value == pytest.approx(0.025, abs=1e-8)

    inference = inference_from_hessian(
        np.eye(2), [1.0, 0.2], ["x", "sigma_x"], boundary_names=["sigma_x"]
    )
    assert inference.available.tolist() == [True, False]
    assert np.isnan(inference.p_values[1])


# SIG-08: missing, None or NaN required p-values fail closed / are penalized.
def test_sig_08_missing_or_nan_pvalues():
    terms = terms_from_mapping({"a": None, "b": float("nan"), "c": 0.01})
    assert [t.available for t in terms] == [False, False, True]
    assert np.isnan(terms[0].p_value) and np.isnan(terms[1].p_value)

    candidate = _cand("missing", 20.0, terms=terms)
    constrained = evaluate(candidate, RankingPolicy("significance_constrained"))
    assert not constrained.eligible
    assert set(constrained.unavailable_terms) == {"a", "b"}

    penalized = evaluate(candidate, RankingPolicy("significance_penalized", penalty_per_term=3.0))
    assert penalized.eligible
    assert penalized.score == pytest.approx(20.0 + 3.0 * 2.0)

    bic = evaluate(candidate, RankingPolicy("bic"))
    assert bic.eligible and bic.score == pytest.approx(20.0)


# SIG-09: hierarchy/lower-order terms are enforced in significance modes.
def test_sig_09_hierarchy_requires_lower_order_terms():
    interaction = Term(
        name="x:z",
        estimate=0.4,
        se=0.1,
        p_value=0.001,
        lower_order_terms=("x", "z"),
    )
    candidate = _cand("missing-main", 10.0, terms=(interaction,))
    constrained = evaluate(candidate, RankingPolicy("significance_constrained"))
    assert not constrained.eligible
    assert constrained.hierarchy_violations
    assert "x" in constrained.hierarchy_violations[0]

    penalized = evaluate(candidate, RankingPolicy("significance_penalized", penalty_per_term=2.0))
    assert penalized.eligible
    assert penalized.score == pytest.approx(10.0 + 2.0 * 2.0)

    with_mains = _cand(
        "with-mains",
        10.0,
        terms=(
            interaction,
            Term(name="x", estimate=0.2, se=0.1, p_value=0.01),
            Term(name="z", estimate=0.2, se=0.1, p_value=0.01),
        ),
    )
    assert evaluate(with_mains, RankingPolicy("significance_constrained")).eligible


# SIG-10: joint Wald tests use the covariance sub-block and fail on singular blocks.
def test_sig_10_joint_wald_test_and_term_resolution():
    cov = np.array(
        [
            [0.04, 0.01, 0.0],
            [0.01, 0.09, 0.0],
            [0.0, 0.0, 0.25],
        ]
    )
    estimates = {"b1": 0.5, "b2": -0.5, "other": 1.0}
    result = joint_wald_test(("b1", "b2"), estimates, cov,
                             parameter_names=("b1", "b2", "other"))
    expected_stat = float(
        np.array([0.5, -0.5])
        @ np.linalg.solve(cov[:2, :2], np.array([0.5, -0.5]))
    )
    assert result.available
    assert result.df == 2
    assert result.statistic == pytest.approx(expected_stat)
    assert result.p_value == pytest.approx(float(chi2.sf(expected_stat, 2)))

    singular = np.ones((2, 2))
    bad = joint_wald_test(("b1", "b2"), {"b1": 1.0, "b2": 2.0}, singular)
    assert not bad.available and np.isnan(bad.p_value)

    candidate = Candidate(
        id="joint",
        bic=12.0,
        terms=(
            Term(
                name="both",
                components=("b1", "b2"),
                p_value=0.99,
                required=True,
            ),
        ),
        estimates=estimates,
        covariance=cov,
        parameter_names=("b1", "b2", "other"),
        refit_ok=True,
    )
    decision = evaluate(candidate, RankingPolicy("significance_constrained"))
    assert decision.terms[0].p_value == pytest.approx(result.p_value)
    assert decision.eligible


# SIG-11: constrained rejects insignificant candidates; penalized ranks BIC + penalty.
def test_sig_11_constrained_vs_penalized_and_penalty_weight():
    candidates = [
        _cand("A", 65.0, p=0.01, refit_ok=True),
        _cand("B", 50.0, p=0.20, refit_ok=True),
        _cand("C", 60.0, p=float("nan"), refit_ok=True),
        _cand("D", 70.0, p=0.04, refit_ok=True),
    ]
    constrained = rank(candidates, RankingPolicy("significance_constrained"))
    eligible_ids = [d.candidate.id for d in constrained if d.eligible]
    assert eligible_ids == ["A", "D"]
    assert winner(candidates, RankingPolicy("significance_constrained")).candidate.id == "A"

    weak_penalty = RankingPolicy("significance_penalized", penalty_per_term=5.0)
    # A=65, B=55, C=65, D=70 -> B wins.
    assert winner(candidates, weak_penalty).candidate.id == "B"
    strong_penalty = RankingPolicy("significance_penalized", penalty_per_term=25.0)
    # A=65, B=75, C=85, D=70 -> A wins.
    assert winner(candidates, strong_penalty).candidate.id == "A"
    very_strong = RankingPolicy("significance_penalized", penalty_per_term=60.0)
    # A=65, B=110, C=120, D=70 -> A wins.
    assert winner(candidates, very_strong).candidate.id == "A"


# SIG-12: final selection requires a verified refit in significance modes.
def test_sig_12_failed_or_missing_refit_is_ineligible_at_final():
    candidates = [
        _cand("failed", 10.0, p=0.01, refit_ok=False),
        _cand("missing", 15.0, p=0.01, refit_ok=None),
        _cand("verified", 20.0, p=0.01, refit_ok=True),
    ]
    policy = RankingPolicy("significance_constrained")
    provisional = rank(candidates, policy, final=False)
    assert provisional[0].candidate.id == "missing"
    assert not any(d.candidate.id == "failed" and d.eligible for d in provisional)

    final = rank(candidates, policy, final=True)
    assert final[0].candidate.id == "verified"
    assert final[0].eligible
    assert winner(candidates, policy).candidate.id == "verified"
    assert winner(candidates, policy, final=False).candidate.id == "missing"

    # Explicit require_refit has the same effect even outside a final call.
    explicit = RankingPolicy("significance_constrained", require_refit=True)
    assert winner(candidates, explicit, final=False).candidate.id == "verified"

    # BIC mode ignores failed refit fields.
    assert winner(candidates, RankingPolicy("bic"), final=True).candidate.id == "failed"


# SIG-13: real estimator integration on synthetic known signal and null effects.
def test_sig_13_real_cmf_estimator_pvalues_known_signal_and_null():
    import metacountregressor.GA_CMF_AADT_JAX as G

    rng = np.random.default_rng(11)
    n = 700
    aadt = rng.uniform(1000.0, 20000.0, n)
    x_signal = rng.normal(size=n)
    x_null = rng.normal(size=n)
    z_signal = rng.normal(size=n)
    length = rng.uniform(0.1, 2.0, n)
    eta = (
        -8.0
        + 0.45 * x_signal
        + 0.0 * x_null
        + (0.9 + 0.18 * z_signal) * np.log(aadt)
    )
    y = rng.poisson(np.exp(eta) * length)
    df = pd.DataFrame(
        {
            "FREQ": y,
            "AADT": aadt,
            "LENGTH": length,
            "X_SIGNAL": x_signal,
            "X_NULL": x_null,
            "Z_SIGNAL": z_signal,
        }
    )
    solution = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=int)
    with contextlib.redirect_stdout(io.StringIO()):
        fitness, info = G.evaluate_model(
            solution,
            df,
            ["X_SIGNAL", "X_NULL"],
            ["Z_SIGNAL"],
            model="poisson",
            rand_baseline_all=[False, False],
            rand_local_all=[False],
            R=6,
            integration="halton",
            n_hops=0,
        )
    assert np.isfinite(fitness)
    assert info["p_value_method"] == "hessian_wald"
    assert info["inference_available"] is True
    p = info["p_values"]
    assert p["alpha[X_SIGNAL]"] < 0.05
    assert p["beta[Z_SIGNAL]"] < 0.05
    assert p["alpha[X_NULL]"] > 0.05
    terms = info["significance_terms"]
    assert all(t.available for t in terms if t.required)
    # The unpenalized BIC is exposed separately from the legacy penalized return.
    assert info["bic"] != info["fitness"] or info["n_insig"] == 0


# SIG-14: real end-to-end CMF search performs a final refit and selects a verified winner.
def test_sig_14_end_to_end_cmf_search_and_final_refit():
    from metacountregressor.cmf_package import CMFExperimentBuilder
    from metacountregressor.family_search import CMFFamilySearchProblem

    rng = np.random.default_rng(23)
    n = 340
    aadt = rng.uniform(1000.0, 20000.0, n)
    x_signal = rng.normal(size=n)
    x_null = rng.normal(size=n)
    z_signal = rng.normal(size=n)
    length = rng.uniform(0.1, 2.0, n)
    eta = (
        -8.0
        + 0.50 * x_signal
        + 0.0 * x_null
        + (0.9 + 0.20 * z_signal) * np.log(aadt)
    )
    y = rng.poisson(np.exp(eta) * length)
    df = pd.DataFrame(
        {
            "FREQ": y,
            "AADT": aadt,
            "LENGTH": length,
            "X_SIGNAL": x_signal,
            "X_NULL": x_null,
            "Z_SIGNAL": z_signal,
        }
    )
    builder = CMFExperimentBuilder(
        df=df,
        y_col="FREQ",
        aadt_col="AADT",
        baseline_vars=["X_SIGNAL", "X_NULL"],
        local_vars=["Z_SIGNAL"],
    )
    problem = CMFFamilySearchProblem(builder=builder)
    # Layout: [baseline X_SIGNAL, X_NULL, local Z_SIGNAL, halton, model, rand flags...]
    inits = [
        [1, 0, 1, 1, 0, 0, 0, 0],  # signal-only candidate
        [0, 1, 1, 1, 0, 0, 0, 0],  # null-only candidate
        [1, 1, 1, 1, 0, 0, 0, 0],  # includes the null variable
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        result = problem.run(
            algo="sa",
            R=3,
            final_R=6,
            fit_final=False,
            legacy_cmf_objective=True,
            initial_slns=inits,
            _num_intl_slns=3,
            MAX_ITERATIONS=1,
            STEPS_PER_TEMP=1,
            _max_time=60,
            WIC=1,
            ranking_policy="significance_constrained",
            ranking_max_candidates=3,
        )
    ranking = result["significance_ranking"]
    assert ranking["winner_eligible"] is True
    assert ranking["winner"] is not None
    assert result.get("fit_result") is not None
    assert result["best_solution"] is not None
    assert ranking["winner"]["candidate_id"] == ",".join(
        str(int(v)) for v in result["best_solution"]
    )
    winner_terms = ranking["winner"]["terms"]
    required = [t for t in winner_terms if t["required"]]
    assert required and all(t["available"] for t in required)
    assert all(t["p_value"] <= 0.05 for t in required)


# SIG-15: same-seed ranking is reproducible and candidates do not leak state.
def test_sig_15_seed_reproducibility_and_no_candidate_leakage(monkeypatch):
    import metacountregressor.GA_CMF_AADT_JAX as G
    import metacountregressor.family_search as family_search
    from metacountregressor.cmf_package import CMFExperimentBuilder

    df = pd.DataFrame(
        {
            "FREQ": np.arange(1, 13, dtype=float),
            "AADT": np.linspace(1000, 5000, 12),
            "LENGTH": np.ones(12),
            "X": np.linspace(-1, 1, 12),
            "W": np.linspace(1, -1, 12),
            "Z": np.linspace(-0.5, 0.5, 12),
        }
    )
    calls = {"n": 0}

    def fake_eval(solution, data, baseline_vars, local_vars, **kwargs):
        calls["n"] += 1
        selected = list(np.asarray(solution, dtype=int))
        # Deterministic: prefer X+Z, penalize W slightly.
        bic = 100.0 + 0.1 * calls["n"]
        if selected[0] == 1:
            bic -= 10.0
        if selected[1] == 1:
            bic += 2.0
        pvals = {"alpha0": 0.001}
        est = {"alpha0": 0.5}
        se = {"alpha0": 0.1}
        if selected[0]:
            pvals["alpha[X]"] = 0.002
            est["alpha[X]"] = 0.4
            se["alpha[X]"] = 0.1
        if selected[1]:
            pvals["alpha[W]"] = 0.40
            est["alpha[W]"] = 0.05
            se["alpha[W]"] = 0.1
        pvals["beta0"] = 0.001
        est["beta0"] = 1.0
        se["beta0"] = 0.1
        if selected[2]:
            pvals["beta[Z]"] = 0.003
            est["beta[Z]"] = 0.2
            se["beta[Z]"] = 0.05
        info = {
            "bic": bic,
            "fitness": bic,
            "n_insig": sum(1 for p in pvals.values() if p > 0.05),
            "coefficients": est,
            "standard_errors": se,
            "p_values": pvals,
            "p_values_available": {k: True for k in pvals},
        }
        return bic, info

    def fake_fit(self, search_result, final_R=500):
        # Final refit result is derived only from that candidate's own fields.
        df_summary = pd.DataFrame(
            [
                {"Parameter": "alpha0", "Estimate": 0.5, "Std.Err": 0.1,
                 "p-value": 0.001},
                {"Parameter": "alpha[X]", "Estimate": 0.4, "Std.Err": 0.1,
                 "p-value": 0.002},
                *(
                    [{"Parameter": "alpha[W]", "Estimate": 0.05, "Std.Err": 0.1,
                      "p-value": 0.40}]
                    if "W" in search_result.selected_baseline else []
                ),
                {"Parameter": "beta0", "Estimate": 1.0, "Std.Err": 0.1,
                 "p-value": 0.001},
                {"Parameter": "beta[Z]", "Estimate": 0.2, "Std.Err": 0.05,
                 "p-value": 0.003},
            ]
        )
        return {"summary": df_summary}

    monkeypatch.setattr(G, "evaluate_model", fake_eval)
    monkeypatch.setattr(CMFExperimentBuilder, "fit_best_model", fake_fit)
    builder = CMFExperimentBuilder(
        df=df,
        y_col="FREQ",
        aadt_col="AADT",
        baseline_vars=["X", "W"],
        local_vars=["Z"],
    )
    inits = [
        [1, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
    ]

    def run_once():
        problem = family_search.CMFFamilySearchProblem(builder=builder)
        with contextlib.redirect_stdout(io.StringIO()):
            return problem.run(
                algo="sa",
                R=2,
                final_R=2,
                fit_final=False,
                legacy_cmf_objective=True,
                initial_slns=inits,
                _num_intl_slns=3,
                MAX_ITERATIONS=1,
                STEPS_PER_TEMP=1,
                _max_time=20,
                WIC=1,
                ranking_policy="significance_constrained",
                ranking_max_candidates=2,
            )

    first = run_once()
    second = run_once()
    assert first["best_solution"] == second["best_solution"]
    assert (
        first["significance_ranking"]["winner"]["candidate_id"]
        == second["significance_ranking"]["winner"]["candidate_id"]
    )
    assert first["significance_ranking"]["winner_eligible"] is True
    # A winner containing W could not be eligible under constrained mode; the
    # candidate term list is built only from its own fit table.
    winner_id = first["significance_ranking"]["winner"]["candidate_id"]
    assert winner_id.split(",")[1] == "0"
    assert first["significance_ranking"]["winner"]["insignificant_terms"] == []
    # Re-evaluating the same candidates does not mutate earlier decisions.
    terms_snapshot = [dict(t) for t in first["significance_ranking"]["winner"]["terms"]]
    assert terms_snapshot == [dict(t) for t in second["significance_ranking"]["winner"]["terms"]]
