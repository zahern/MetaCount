"""Significance-aware selection in the production CMF search (SIG01-SIG10).

``test_significance_ranking.py`` covers the ranking helpers.  These tests go
through the search objective itself, where the score is actually formed.
"""
import itertools

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.stats import chi2

from metacountregressor import GA_CMF_AADT_JAX as G
from metacountregressor.cmf_agds_search import (
    CMFAGDSObjective, refit_and_report, run_agds_search)
from metacountregressor.family_search import CMFMetaheuristicObjective
from metacountregressor.significance import (
    POST_SELECTION_NOTE, Candidate, RankingPolicy, Term, evaluate, rank)

NAMES = ["signal", "noise1", "noise2"]


def _frame(n=400, seed=11, sigma=0.0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "AADT": np.exp(rng.normal(8.5, 0.5, n)), "LENGTH": 1.0,
        "signal": rng.normal(size=n), "noise1": rng.normal(size=n),
        "noise2": rng.normal(size=n)})
    slope = 0.35 + sigma * rng.normal(size=n)
    frame["FREQ"] = rng.poisson(np.exp(
        -5.0 + 0.7 * np.log(frame["AADT"]) + slope * frame["signal"]))
    return frame


@pytest.fixture(scope="module")
def frame():
    return _frame()


def _objective(frame, **kwargs):
    options = dict(max_terms=3, R=20, n_hops=0, allow_models=("poisson",),
                   allow_dists=(), allow_rho=(0.0,), seed=0)
    return CMFAGDSObjective(frame, NAMES, **{**options, **kwargs})


def _layouts():
    """Every fixed upper-tier subset: include, upper, lower, model, rho."""
    for chosen in itertools.product([0, 1], repeat=3):
        if any(chosen):
            yield [*chosen, *chosen, 0, 0, 0, 1, 0]


def _scores(frame, **kwargs):
    objective = _objective(frame, **kwargs)
    return [objective.get_fitness(layout) for layout in _layouts()]


def _independent_bic(frame, layout):
    """BIC of a statsmodels fit, counting the parameters by hand."""
    names = [n for n, on in zip(NAMES, layout) if on]
    design = np.column_stack(
        [np.ones(len(frame)), np.log(frame["AADT"]), frame[names]])
    fit = sm.GLM(frame["FREQ"].to_numpy(), design,
                 family=sm.families.Poisson()).fit(tol=1e-12)
    return -2 * fit.llf + (len(names) + 2) * np.log(len(frame))


@pytest.fixture(scope="module")
def default_scores(frame):
    return _scores(frame)


def test_sig01_zero_penalty_reproduces_bic_ranking(frame, default_scores):
    reference = [_independent_bic(frame, layout) for layout in _layouts()]
    plain = _scores(frame, insignificance_penalty=0.0)
    policy = _scores(frame, ranking_policy=RankingPolicy(
        "significance_penalized", penalty_per_term=0.0))
    for results in (plain, policy):
        np.testing.assert_allclose(
            [r["bic"] for r in results], reference, atol=1e-3)
        assert all(r["significance_penalty"] == 0 for r in results)
        assert np.argsort([r["bic"] for r in results]).tolist() == (
            np.argsort(reference).tolist())
    # The default "bic" mode is BIC + 5 per insignificant term, and says so.
    for result, bic in zip(default_scores, reference):
        assert result["bic_raw"] == pytest.approx(bic, abs=1e-3)
        assert result["significance_penalty"] == pytest.approx(
            5.0 * result["n_insig"], abs=1e-6)
    assert max(r["n_insig"] for r in default_scores) == 2


def test_sig02_and_sig07_each_penalty_is_charged_once(frame):
    results = _scores(frame, ranking_policy=RankingPolicy(
        "significance_penalized", penalty_per_term=7.0))
    assert any(r["n_insig"] for r in results)
    for r in results:
        summary = r["ranking_summary"]
        assert r["n_insig"] == len(summary["insignificant_terms"])
        assert summary["significance_penalty"] == 7.0 * r["n_insig"]
        # Neither the legacy 5 points nor a second copy is added.
        assert r["ranking_score"] == pytest.approx(
            r["bic_raw"] + 7.0 * r["n_insig"], abs=1e-9)
        assert summary["bic"] == r["bic_raw"]
        assert r["bic"] == r["ranking_score"]
    with pytest.raises(ValueError, match="insignificance_penalty"):
        _objective(frame, insignificance_penalty=-1.0)


def test_sig07_pareto_front_can_use_bic_without_the_penalty(frame):
    # With significance as a second objective, the default first objective
    # already contains it.  A zero penalty separates the two.
    objective = _objective(frame, pareto=True, insignificance_penalty=0.0)
    for layout in _layouts():
        result = objective.get_fitness(layout)
        assert result["bic"] == result["bic_raw"]


def test_sig03_raising_the_penalty_changes_the_ranking_once():
    clean = Candidate("clean", bic=103.0, terms=(Term("a", p_value=0.001),))
    noisy = Candidate("noisy", bic=100.0, terms=(
        Term("a", p_value=0.001), Term("b", p_value=0.4)))
    order = [rank([clean, noisy], RankingPolicy(
        "significance_penalized", penalty_per_term=p))[0].candidate.id
        for p in (0.0, 1.0, 2.9, 3.1, 5.0, 50.0)]
    assert order == ["noisy"] * 3 + ["clean"] * 3


def test_sig04_unavailable_inference_is_not_called_insignificant():
    candidate = Candidate("c", bic=10.0, terms=(
        Term("weak", p_value=0.3), Term("broken", p_value=float("nan")),
        Term("no_se", estimate=1.0, se=0.0, p_value=0.001)))
    decision = evaluate(candidate, RankingPolicy(
        "significance_penalized", penalty_per_term=2.0, penalty_unavailable=9.0))
    assert decision.insignificant_terms == ("weak",)
    assert decision.unavailable_terms == ("broken", "no_se")
    assert (decision.significance_penalty, decision.unavailable_penalty) == (2, 18)
    assert decision.score == 30.0
    # BIC mode does not penalise them, but does not hide them either.
    plain = evaluate(candidate, "bic")
    assert plain.score == 10.0
    assert plain.insignificant_terms == ("weak",)
    assert plain.unavailable_terms == ("broken", "no_se")


def test_sig05_variance_evidence_is_separate_from_the_mean():
    def decide(**sigma):
        return evaluate(Candidate("c", bic=1.0, terms=(
            Term("alpha[x]", p_value=1e-6),
            Term("sigma_alpha[x]", kind="sd", required=False, **sigma))),
            RankingPolicy("significance_constrained"))
    # A strongly significant mean does not vouch for the random spread, and an
    # ordinary Wald p-value for the spread is discarded.
    assert decide(p_value=1e-6).unsupported_variance_terms == ("sigma_alpha[x]",)
    assert decide(boundary_lr=1.0).unsupported_variance_terms == ("sigma_alpha[x]",)
    supported = decide(boundary_lr=12.0)
    assert supported.unsupported_variance_terms == ()
    assert supported.eligible


def _random_spec():
    return {"upper": ["signal"], "lower": [], "rand_upper": [True],
            "rand_lower": [], "dist_upper": ["normal"], "dist_lower": [],
            "model": "poisson", "rho": 0.0, "group": None}


@pytest.mark.parametrize("sigma", [0.0, 0.7])
def test_sig06_boundary_test_detects_real_heterogeneity_only(sigma):
    report = refit_and_report(
        _frame(sigma=sigma), _random_spec(), R=80, lrt=True)
    test = report.lrt[("upper", "signal")]
    if sigma:
        assert test["p"] < 1e-3
        # Half the usual tail: sigma cannot be negative under the null.
        assert test["p"] == pytest.approx(0.5 * chi2.sf(test["lr"], 1))
    else:
        assert test["p"] > 0.05


def test_sig08_ranking_is_deterministic(frame, default_scores):
    again = _scores(frame)
    assert [r["bic"] for r in again] == [r["bic"] for r in default_scores]
    tied = [Candidate(i, bic=1.0) for i in ("b", "c", "a")]
    for order in itertools.permutations(tied):
        assert [d.candidate.id for d in rank(order)] == ["a", "b", "c"]


def test_sig09_search_output_reports_its_parts_and_its_limits():
    # Only noise is offered, so the winner must carry an insignificant term.
    result = run_agds_search(
        _frame().drop(columns="signal"), ["noise1", "noise2"], seeds=(0,),
        pop_size=4, generations=2, R=20, n_hops=0, max_terms=2, min_terms=2,
        allow_models=("poisson",), allow_dists=(), allow_rho=(0.0,))[0]
    assert result["inference_note"] == POST_SELECTION_NOTE
    assert result["significance_penalty"] >= 5.0
    assert result["fitness"] == result["ranking_score"]
    assert result["ranking_score"] == pytest.approx(
        result["bic_raw"] + result["significance_penalty"])


def test_sig10_hard_and_soft_rules_are_separate(frame):
    noisy = [1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0]
    hard = _objective(frame, ranking_policy="significance_constrained")
    soft = _objective(frame, ranking_policy="significance_penalized")
    assert hard.get_fitness(noisy)["bic"] == 1e12
    assert np.isfinite(soft.get_fitness(noisy)["bic"])
    assert soft.get_fitness(noisy)["bic"] < 1e12
    # Both accept the specification whose terms are all supported.
    clean = [1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0]
    assert hard.get_fitness(clean)["bic"] == pytest.approx(
        soft.get_fitness(clean)["bic"])


def test_intercept_screen_depends_on_units_unless_exempted():
    frame = _frame()
    clean = [1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0]
    fit = _objective(frame).get_fitness(clean)["coefficients"]
    # The AADT unit at which the intercept is zero; the model is unchanged.
    unit = np.exp(-fit["alpha0"] / fit["beta0"])
    restated = frame.assign(AADT=frame["AADT"] / unit)
    policy = dict(mode="significance_penalized", penalty_per_term=5.0)
    base, moved = (_objective(f, ranking_policy=policy).get_fitness(clean)
                   for f in (frame, restated))
    assert moved["bic_raw"] == pytest.approx(base["bic_raw"], abs=1e-4)
    assert moved["ranking_score"] == pytest.approx(
        base["ranking_score"] + 5.0, abs=1e-4)
    policy["exempt_terms"] = ("alpha0", "beta0")
    base, moved = (_objective(f, ranking_policy=policy).get_fitness(clean)
                   for f in (frame, restated))
    assert moved["ranking_score"] == pytest.approx(
        base["ranking_score"], abs=1e-4)


def test_pooled_and_unpooled_models_do_not_share_a_cached_score():
    rng = np.random.default_rng(3)
    region = np.repeat(np.arange(20), 15)
    effect = rng.normal(0, 0.6, 20)[region]
    n = len(region)
    frame = pd.DataFrame({
        "AADT": np.exp(rng.normal(8.5, 0.5, n)), "LENGTH": 1.0,
        "x": rng.normal(size=n), "z": rng.normal(size=n), "region": region})
    frame["FREQ"] = rng.poisson(np.exp(
        -5 + 0.7 * np.log(frame["AADT"]) + (0.3 + effect) * frame["x"]))

    def objective():
        return CMFAGDSObjective(
            frame, ["x", "z"], max_terms=2, R=30, n_hops=0, seed=0,
            group_choices=("region",))

    unpooled = [1, 0, 2, 0, 0, 0, 1, 0, 0]      # last gene: pooling factor
    pooled = unpooled[:-1] + [1]
    shared = objective()
    assert shared.spec(unpooled)["group"] is None
    assert shared.spec(pooled)["group"] == "region"
    first = shared.get_fitness(unpooled)["bic"]
    second = shared.get_fitness(pooled)["bic"]
    assert second == objective().get_fitness(pooled)["bic"]
    assert abs(first - second) > 1.0


def test_the_other_cmf_search_reports_the_same_parts(frame):
    objective = CMFMetaheuristicObjective(
        df=frame, baseline_vars=NAMES, local_vars=[], R=20)
    vector = np.zeros(objective.get_num_parameters())
    vector[:3] = 1
    result = objective.get_fitness(vector)
    _, info = G.evaluate_model(np.ones(3), frame, NAMES, [])
    assert result["bic_raw"] == pytest.approx(info["bic"], abs=1e-3)
    assert result["ranking_summary"]["bic"] == result["bic_raw"]
    assert result["ranking_score"] == result["bic"]
    assert result["bic"] == pytest.approx(
        result["bic_raw"] + 5.0 * info["n_insig"], abs=1e-3)
