"""Constraint-repair / effective-spec interaction tests (PR #46)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor import ExperimentBuilder, ModelConstraints
from metacountregressor.experiment_package import _AGDSEvaluatorObjective
from metacountregressor.genetic_algorithm import GeneticAlgorithmSearch
from metacountregressor.search_fingerprint import SearchContext, spec_fingerprint
from metacountregressor.Solvers_METAJAX import AdvancedSimulatedAnnealing


def _toy(n=180, seed=3):
    rng = np.random.default_rng(seed)
    aadt = rng.uniform(2000, 60000, n)
    x = rng.normal(size=n)
    mu = np.exp(-9.0 + 0.6 * np.log(aadt) + 0.3 * x)
    return pd.DataFrame(
        {
            "ID": np.arange(n),
            "Y": rng.poisson(mu),
            "AADT": aadt,
            "X": x,
            "OFFSET": 0.0,
        }
    )


def _simple_evaluator(
    roles, *, force_include=None, heredity=None, mutex=None,
    max_latent_classes=1
):
    df = _toy(seed=3)
    missing = [v for v in roles if v not in df.columns]
    if missing:
        rng = np.random.default_rng(1007)
        df = df.assign(**{v: rng.normal(size=len(df)) for v in missing})
    builder = ExperimentBuilder(
        df=df, id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    c = ModelConstraints()
    for var, allowed in roles.items():
        c.set_roles(var, allowed)
    if force_include:
        c.force_include(*force_include)
    if heredity:
        c.strong_heredity(*heredity)
    if mutex:
        for group in mutex:
            c.mutual_exclusion(list(group))
    return builder.build_evaluator(
        variables=list(roles),
        constraints=c,
        default_roles=[0, 1],
        max_latent_classes=max_latent_classes,
        R=30,
    )


def test_disallowed_repair_collapses_to_same_effective_spec_and_stops():
    ev = _simple_evaluator({"AADT": [0, 1], "X": [0, 1]}, force_include=["AADT"])
    sa = AdvancedSimulatedAnnealing(ev, dimension=5, max_iter=1)
    current = np.array([1, 0, 0, 0, 0], dtype=int)
    raw = np.array([2, 0, 3, 4, 0], dtype=int)  # role 2 disallowed -> repaired to 1
    repaired = np.asarray(sa.repair(raw.copy()), dtype=int)
    assert repaired[0] == 1 and repaired[1] == 0
    assert ev.build_spec(repaired) is not None
    assert spec_fingerprint(ev.build_spec(repaired)) == spec_fingerprint(
        ev.build_spec(current)
    )

    # A domain containing only the incumbent genes has no legal distinct
    # neighbour once the disallowed proposal is repaired back to it.
    context = SearchContext(
        ev,
        repair_fn=sa.repair,
        domains=[[1], [0], [0], [0], [0]],
        max_retries=2,
    )
    calls = {"n": 0}

    def propose(_attempt):
        calls["n"] += 1
        return raw.copy()

    result = context.propose(current, propose)
    assert calls["n"] == 3  # retries=2 means 3 attempts
    assert result.status == "no_distinct_neighbor"
    assert result.decision is None
    d = context.diagnostics
    assert d.retries == 2
    assert d.no_op_proposals == 4  # 3 attempts + final saturated fallback
    assert d.fallback_enumerations == 1
    assert d.no_distinct_neighbor == 1
    assert d.status == "no_distinct_neighbor"


def test_single_legal_neighbour_fallback_returns_repaired_distinct_spec():
    ev = _simple_evaluator({"AADT": [0, 1], "X": [0, 1]}, force_include=["AADT"])
    sa = AdvancedSimulatedAnnealing(ev, dimension=5, max_iter=1)
    current = np.array([1, 0, 0, 0, 0], dtype=int)
    raw_invalid = np.array([4, 0, 4, 4, 0], dtype=int)
    context = SearchContext(
        ev,
        repair_fn=sa.repair,
        domains=[[1], [0, 1], [0], [0], [0]],
        max_retries=2,
    )
    res = context.propose(current, lambda _attempt: raw_invalid.copy())
    assert res.status == "ok" and res.used_fallback is True
    assert res.fingerprint != context.fingerprint(current)
    fixed = ev.build_spec(res.decision)
    assert fixed is not None
    assert set(fixed["fixed_terms"]) == {"AADT", "X"}
    assert context.diagnostics.retries == 2
    assert context.diagnostics.fallback_enumerations == 1
    assert context.diagnostics.no_distinct_neighbor == 0


def test_real_evaluator_ignores_inactive_distribution_genes_after_repair():
    ev = _simple_evaluator({"AADT": [0, 1], "X": [0, 1]}, force_include=["AADT"])
    a = np.array([1, 0, 0, 0, 0], dtype=int)
    b = np.array([1, 0, 4, 1, 0], dtype=int)  # distributions inert for fixed role
    assert spec_fingerprint(ev.build_spec(a)) == spec_fingerprint(
        ev.build_spec(b)
    )
    bad = np.array([2, 0, 3, 2, 0], dtype=int)
    assert ev.build_spec(bad) is None
    sa = AdvancedSimulatedAnnealing(ev, dimension=5, max_iter=1)
    repaired = np.asarray(sa.repair(bad.copy()), dtype=int)
    assert ev.build_spec(repaired) is not None
    assert spec_fingerprint(ev.build_spec(repaired)) == spec_fingerprint(
        ev.build_spec(a)
    )


def test_all_repair_paths_keep_mutex_and_strong_heredity_feasible():
    ev = _simple_evaluator(
        {"A": [0, 1], "B": [0, 1], "C": [0, 1]},
        force_include=["C"],
        heredity=[("C", "A")],
        mutex=[("A", "B")],
    )
    solution = np.array([1, 1, 1, 0, 0, 0, 0], dtype=int)
    assert ev.build_spec(solution) is None  # violates mutex and heredity

    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    sa_fixed = np.asarray(sa.repair(solution.copy()), dtype=int)
    assert ev.build_spec(sa_fixed) is not None

    ga = GeneticAlgorithmSearch(
        ev, dimension=2 * 3 + 1, population_size=4, max_iter=1, min_active=1
    )
    ga_fixed = np.asarray(ga.repair(solution.copy()), dtype=int)
    assert ev.build_spec(ga_fixed) is not None

    obj = _AGDSEvaluatorObjective(ev)
    agds_fixed = np.asarray(
        obj.repair_layout(list(solution)), dtype=int
    )
    assert ev.build_spec(agds_fixed) is not None

    for fixed in (sa_fixed, ga_fixed, agds_fixed):
        assert fixed[2] != 0  # forced child C stays active
        assert fixed[0] != 0  # heredity parent A is restored
        assert not (fixed[0] != 0 and fixed[1] != 0)  # mutex


def test_builder_sa_result_includes_complete_diagnostics_fields():
    ev = _simple_evaluator({"AADT": [0, 1], "X": [0, 1]}, force_include=["AADT"])
    builder = ExperimentBuilder(
        df=_toy(seed=3), id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    # Avoid slow refits but still exercise the real SA driver/result path.
    import metacountregressor.experiment_package as ep

    result = ep.ExperimentBuilder.run(
        builder,
        ev,
        algo="sa",
        max_iter=1,
        n_starts=1,
        seed=0,
        refit=False,
        max_spec_retries=1,
        ranking_policy=None,
    )
    diag = result["search_diagnostics"]
    assert isinstance(diag, dict)
    for key in (
        "raw_proposals",
        "effective_proposals",
        "no_op_proposals",
        "no_op_rate",
        "retries",
        "unique_evaluations",
        "cache_hits",
        "failed_fits",
        "fallback_enumerations",
        "no_distinct_neighbor",
        "status",
    ):
        assert key in diag
    assert diag["raw_proposals"] >= diag["no_op_proposals"] >= 0
    assert diag["unique_evaluations"] >= 1
    assert diag["no_op_rate"] == pytest.approx(
        diag["no_op_proposals"] / diag["raw_proposals"]
        if diag["raw_proposals"] else 0.0
    )
    assert isinstance(result["no_distinct_neighbor"], bool)


def test_fake_saturated_constraints_never_returns_disallowed_proposal():
    from test_metaheuristic_perturbations import FakeEvaluator

    ev = FakeEvaluator(
        allowed={"A": [1], "B": [0, 1]},
        constant_spec=True,
    )
    ev._force_included_vars = {"A"}
    sa = AdvancedSimulatedAnnealing(
        ev,
        dimension=5,
        max_iter=2,
        T0=1.0,
        init_solution=np.array([1, 1, 0, 0, 0], dtype=int),
        max_spec_retries=1,
    )
    sa.optimize()
    assert sa.no_distinct_neighbor is True
    assert sa.search_diagnostics["status"] == "no_distinct_neighbor"
    assert ev.fit_count == 1
    # Every repaired proposal must preserve the forced-include role.
    for raw in (
        np.array([0, 0, 0, 0, 0], dtype=int),
        np.array([7, 2, 3, 4, 1], dtype=int),
    ):
        repaired = np.asarray(sa.repair(raw.copy()), dtype=int)
        assert int(repaired[0]) == 1


def test_evaluate_many_repairs_unrepaired_population_before_fitting():
    from metacountregressor.Solvers_METAJAX import AdaptiveDE, NSGA2Engine

    ev = _simple_evaluator(
        {"A": [0, 1], "B": [0, 1]}, heredity=[("B", "A")]
    )
    recorded = []

    def synthetic_fit(decision):
        recorded.append(np.asarray(decision, dtype=int).copy())
        return 10.0

    ev.fitness = synthetic_fit
    engine = NSGA2Engine(
        ev, AdaptiveDE(), dimension=5, pop_size=2, max_iter=1, n_jobs=1,
        max_spec_retries=1,
    )
    context = SearchContext(
        ev, repair_fn=engine.repair, max_retries=1
    )
    # Both candidates orphan B; repair drops B and they collapse to one
    # effective spec before the synthetic expensive fit runs.
    bad = [
        np.array([0, 1, 0, 0, 0], dtype=int),
        np.array([0, 1, 3, 4, 0], dtype=int),
    ]
    scores = engine.evaluate_population(bad, context=context)
    assert np.isfinite(scores).all()
    assert len(recorded) == 1
    assert recorded[0][:2].tolist() == [0, 0]
    assert context.diagnostics.unique_evaluations == 1
    assert context.diagnostics.cache_hits == 1
    assert np.all(scores == 10.0)
