"""Before/after unique-evaluation benchmarks for count and CMF search (PR #46)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor.genetic_algorithm import GeneticAlgorithmSearch
from metacountregressor.search_fingerprint import SearchContext, spec_fingerprint
from test_metaheuristic_perturbations import FakeEvaluator


@pytest.fixture(autouse=True)
def _preserve_global_rng_state():
    import random

    np_state = np.random.get_state()
    py_state = random.getstate()
    try:
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def _cmf_df(n=30):
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        {
            "FREQ": rng.poisson(3.0, n),
            "AADT": rng.uniform(1000, 10000, n),
            "LENGTH": rng.uniform(0.2, 1.5, n),
            "X": rng.normal(size=n),
            "W": rng.normal(size=n),
        }
    )


def test_count_search_efficiency_cache_avoids_duplicate_fits():
    ev = FakeEvaluator(allowed={"A": [0, 1], "B": [0, 1]})
    np.random.seed(7)
    ga = GeneticAlgorithmSearch(
        ev,
        dimension=5,
        population_size=12,
        max_iter=3,
        seed=7,
        max_spec_retries=2,
        min_active=1,
    )
    ga.optimize()
    diag = ga.search_diagnostics
    guarded_unique_fits = ev.fit_count
    naive_fits = diag["unique_evaluations"] + diag["cache_hits"]
    reduction = 1.0 - (guarded_unique_fits / naive_fits) if naive_fits else 0.0
    print(
        "\n[benchmark count-search] "
        f"naive_fits={naive_fits} guarded_unique_fits={guarded_unique_fits} "
        f"cache_hits={diag['cache_hits']} "
        f"no_op_proposals={diag['no_op_proposals']} reduction={reduction:.1%}"
    )
    assert guarded_unique_fits == diag["unique_evaluations"]
    assert diag["cache_hits"] > 0
    assert naive_fits > guarded_unique_fits
    assert reduction > 0.0


def test_cmf_effective_spec_cache_and_search_efficiency(monkeypatch):
    import metacountregressor.GA_CMF_AADT_JAX as G
    from metacountregressor import metaheuristics as M
    from metacountregressor.family_search import CMFMetaheuristicObjective

    calls = {"n": 0}

    def fake_eval(*args, **kwargs):
        calls["n"] += 1
        return 105.0, {
            "bic": 100.0,
            "n_insig": 1,
            "coefficients": {"alpha0": 0.1},
            "standard_errors": {"alpha0": 0.1},
            "p_values": {"alpha0": 0.3},
            "p_values_available": {"alpha0": True},
        }

    monkeypatch.setattr(G, "evaluate_model", fake_eval)
    df = _cmf_df()

    # CMF objective-level cache: two genotypes differing only in inactive
    # random-effect flags for an excluded local variable map to one spec/fit.
    obj = CMFMetaheuristicObjective(
        df=df, baseline_vars=["X"], local_vars=["W"], R=4
    )
    v1 = np.array([1, 0, 1, 0, 1, 0], dtype=int)
    v2 = np.array([1, 0, 1, 0, 1, 1], dtype=int)
    assert obj.fingerprint(v1) == obj.fingerprint(v2)
    r1 = obj.get_fitness(v1)
    r2 = obj.get_fitness(v2)
    assert calls["n"] == 1
    assert r1["bic"] == r2["bic"]
    print(
        "\n[benchmark cmf-objective] "
        "naive_fits=2 guarded_unique_fits=1 cache_hits=1 reduction=50.0%"
    )

    # CMF metaheuristic search with initial duplicate-equivalent encodings.
    calls["n"] = 0
    obj2 = CMFMetaheuristicObjective(
        df=df, baseline_vars=["X"], local_vars=["W"], R=4
    )
    initial = []
    for i in range(8):
        initial.append(
            np.array([1, 0, 1, 0, 1, i % 2], dtype=int).tolist()
        )
    import contextlib
    import io
    import os, tempfile, shutil

    cwd = os.getcwd()
    tmp = tempfile.mkdtemp(dir=cwd)
    try:
        os.chdir(tmp)
        import random

        random.seed(0)
        np.random.seed(0)
        monkeypatch.setattr(M, "logger", lambda *a, **k: None)
        with contextlib.redirect_stdout(io.StringIO()):
            M.simulated_annealing(
                obj2,
                initial_slns=initial,
                _num_intl_slns=len(initial),
                MAX_ITERATIONS=12,
                STEPS_PER_TEMP=2,
                alpha=0.9,
                _crossover_perc=0.2,
                _spec_max_retries=2,
            )
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)

    diag = obj2.search_diagnostics
    assert diag is not None
    guarded_unique_fits = calls["n"]
    naive_fits = diag["unique_evaluations"] + diag["cache_hits"]
    # Initial population had 8 equivalent encodings; only one fit performed.
    reduction = 1.0 - (guarded_unique_fits / naive_fits) if naive_fits else 0.0
    print(
        "[benchmark cmf-search] "
        f"naive_fits={naive_fits} guarded_unique_fits={guarded_unique_fits} "
        f"cache_hits={diag['cache_hits']} "
        f"no_op_proposals={diag['no_op_proposals']} reduction={reduction:.1%}"
    )
    assert guarded_unique_fits == diag["unique_evaluations"]
    assert diag["cache_hits"] >= len(initial) - 1
    assert naive_fits > guarded_unique_fits
    assert reduction > 0.0


def test_context_evaluate_many_deduplicates_equivalent_specs():
    ev = FakeEvaluator(allowed={"A": [0, 1], "B": [0, 1]})
    context = SearchContext(ev)
    rng = np.random.default_rng(12)
    # 120 genotypes over 2 active role bits; distribution genes are inert.
    decisions = [
        np.array([int(rng.integers(0, 2)), int(rng.integers(0, 2)),
                  int(rng.integers(0, 5)), int(rng.integers(0, 5)), 0], dtype=int)
        for _ in range(120)
    ]
    naive_fits = len(decisions)
    unique_expected = len({
        spec_fingerprint(ev.build_spec(d)) for d in decisions
    })
    out = context.evaluate_many(
        decisions,
        lambda batch: [ev.fitness(d) for d in batch],
        failed_fn=lambda v: False,
    )
    assert len(out) == naive_fits
    assert ev.fit_count == unique_expected
    assert context.diagnostics.unique_evaluations == unique_expected
    assert context.diagnostics.cache_hits == naive_fits - unique_expected
    print(
        "\n[benchmark evaluate_many] "
        f"naive_fits={naive_fits} guarded_unique_fits={ev.fit_count} "
        f"cache_hits={context.diagnostics.cache_hits} "
        f"reduction={(1 - ev.fit_count / naive_fits):.1%}"
    )


def _metrics_summary(metrics):
    best_bic = min(float(v[0]) for v in metrics.values())
    best_ll = max(float(v[1]) for v in metrics.values())
    return best_bic, best_ll


def test_count_search_quality_matches_bic_and_loglik_at_equal_unique_budget(
    monkeypatch,
):
    """Guarded SA vs unguided random search at equal unique-fit budget."""
    import contextlib
    import io
    import math

    from metacountregressor.Solvers_METAJAX import AdvancedSimulatedAnnealing
    from test_metaheuristic_constraints import _simple_evaluator

    with contextlib.redirect_stdout(io.StringIO()):
        ev = _simple_evaluator(
            {"A": [0, 1], "B": [0, 1], "C": [0, 1]}
        )
    target_fixed = {"A", "C"}
    budget = 5

    def make_fit(target_ev, cap):
        metrics = {}

        def fit(decision):
            spec = target_ev.build_spec(decision)
            if spec is None:
                return 1e12
            fp = spec_fingerprint(spec)
            if fp not in metrics:
                if len(metrics) >= cap:
                    return 1e12
                fixed = set(spec.get("fixed_terms", []))
                disp = int(spec.get("dispersion", 0) or 0)
                mismatch = len(fixed ^ target_fixed)
                bic = 110.0 + 12.0 * mismatch + 8.0 * (disp != 0)
                k = 1 + len(fixed) + disp
                loglik = 0.5 * (k * math.log(30) - bic)
                metrics[fp] = (bic, loglik, fixed, disp)
            return metrics[fp][0]

        return metrics, fit

    # Guarded production SA under a fixed unique-evaluation budget.
    metrics_g, fit_g = make_fit(ev, budget)
    ev.fitness = fit_g
    np.random.seed(1)
    with contextlib.redirect_stdout(io.StringIO()):
        sa = AdvancedSimulatedAnnealing(
            ev,
            dimension=7,
            max_iter=60,
            T0=1.0,
            init_solution=np.array([1, 0, 0, 0, 0, 0, 0], dtype=int),
            max_spec_retries=1,
        )
        sa.optimize()
    guarded_bic, guarded_ll = _metrics_summary(metrics_g)
    assert len(metrics_g) <= budget

    # Unguided duplicate-prone random baseline under the same unique budget.
    metrics_b, fit_b = make_fit(ev, budget)
    ev.fitness = fit_b
    repair_solver = AdvancedSimulatedAnnealing(ev, dimension=7, max_iter=1)
    rng = np.random.default_rng(1)
    attempts = 0
    while len(metrics_b) < budget and attempts < 5000:
        attempts += 1
        cand = rng.integers(0, 2, size=7)
        cand[3:6] = rng.integers(0, 5, size=3)
        cand[6] = int(rng.integers(0, 2))
        cand = repair_solver.repair(cand)
        fit_b(cand)
    baseline_bic, baseline_ll = _metrics_summary(metrics_b)
    print(
        "\n[quality count-search] "
        f"budget_unique_fits={budget} "
        f"guarded_fits={len(metrics_g)} guarded_bic={guarded_bic:.3f} "
        f"guarded_loglik={guarded_ll:.3f} "
        f"baseline_fits={len(metrics_b)} baseline_bic={baseline_bic:.3f} "
        f"baseline_loglik={baseline_ll:.3f}"
    )
    assert len(metrics_g) == budget
    assert len(metrics_b) == budget
    assert guarded_bic <= baseline_bic
    assert guarded_ll >= baseline_ll


def test_cmf_search_quality_matches_bic_and_loglik_at_equal_unique_budget(
    monkeypatch, tmp_path
):
    """Legacy CMF production objective/search at equal unique-fit budget."""
    import contextlib
    import io
    import math
    from metacountregressor import metaheuristics as M
    from metacountregressor.family_search import CMFMetaheuristicObjective
    import metacountregressor.GA_CMF_AADT_JAX as G

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(M, "logger", lambda *a, **k: None)
    df = _cmf_df()
    budget = 4
    target = {"selected": {"X", "W"}, "halton": True, "model": "poisson"}

    def make_fit(obj_holder, cap):
        metrics = {}

        def evaluate_model(
            sol, data, baseline_vars, local_vars, *,
            use_halton=False, model="poisson",
            rand_baseline_all=None, rand_local_all=None, R=4, **kwargs
        ):
            obj = obj_holder["obj"]
            decoded = obj.decode_solution(np.asarray(sol, dtype=int))
            fp = spec_fingerprint(decoded)
            if fp not in metrics:
                if len(metrics) >= cap:
                    return 1e12, {"bic": 1e12, "n_insig": 0}
                selected = set(decoded["selected_baseline"]) | set(
                    decoded["selected_local"]
                )
                mism = len(selected ^ target["selected"])
                rand_n = sum(bool(r) for r in decoded["rand_baseline"]) + sum(
                    bool(r) for r in decoded["rand_local"]
                )
                bic = (
                    110.0
                    + 10.0 * mism
                    + 6.0 * (bool(decoded["use_halton"]) != target["halton"])
                    + 5.0 * (decoded["model"] != target["model"])
                    + 8.0 * rand_n
                )
                k = (
                    1
                    + len(selected)
                    + rand_n
                    + (1 if decoded["model"] == "nb" else 0)
                )
                loglik = 0.5 * (k * math.log(len(data)) - bic)
                metrics[fp] = (bic, loglik)
            score = metrics[fp][0]
            return score, {
                "bic": score,
                "n_insig": 0,
                "coefficients": {"alpha0": 0.1},
                "standard_errors": {"alpha0": 0.1},
                "p_values": {"alpha0": 0.3},
                "p_values_available": {"alpha0": True},
            }

        return metrics, evaluate_model

    # Guarded legacy CMF SA.
    holder_g = {}
    metrics_g, eval_g = make_fit(holder_g, budget)
    obj_g = CMFMetaheuristicObjective(
        df=df, baseline_vars=["X", "W"], local_vars=[], R=4
    )
    holder_g["obj"] = obj_g
    monkeypatch.setattr(G, "evaluate_model", eval_g)
    # Equivalent duplicate in the initial population plus three masks;
    # legacy SA can reach the fourth (optimal) baseline mask from these.
    initial = [
        [1, 0, 1, 0, 0, 0],
        [0, 1, 1, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
    ]
    import random

    random.seed(1)
    np.random.seed(1)
    with contextlib.redirect_stdout(io.StringIO()):
        M.simulated_annealing(
            obj_g,
            initial_slns=initial,
            _num_intl_slns=len(initial),
            MAX_ITERATIONS=16,
            STEPS_PER_TEMP=1,
            alpha=0.9,
            _crossover_perc=0.2,
            _spec_max_retries=1,
        )
    guarded_bic, guarded_ll = _metrics_summary(metrics_g)

    # Unguided random CMF baseline with the same unique-fit budget.
    holder_b = {}
    metrics_b, eval_b = make_fit(holder_b, budget)
    obj_b = CMFMetaheuristicObjective(
        df=df, baseline_vars=["X", "W"], local_vars=[], R=4
    )
    holder_b["obj"] = obj_b
    monkeypatch.setattr(G, "evaluate_model", eval_b)
    rng = np.random.default_rng(1)
    attempts = 0
    while len(metrics_b) < budget and attempts < 5000:
        attempts += 1
        vec = [
            int(rng.integers(0, 2)),
            int(rng.integers(0, 2)),
            int(rng.integers(0, 2)),
            int(rng.integers(0, 2)),
            int(rng.integers(0, 2)),
            int(rng.integers(0, 2)),
        ]
        obj_b.get_fitness(vec)
    baseline_bic, baseline_ll = _metrics_summary(metrics_b)
    print(
        "[quality cmf-search] "
        f"budget_unique_fits={budget} "
        f"guarded_fits={len(metrics_g)} guarded_bic={guarded_bic:.3f} "
        f"guarded_loglik={guarded_ll:.3f} "
        f"baseline_fits={len(metrics_b)} baseline_bic={baseline_bic:.3f} "
        f"baseline_loglik={baseline_ll:.3f}"
    )
    assert len(metrics_g) == budget
    assert len(metrics_b) == budget
    assert guarded_bic <= baseline_bic
    assert guarded_ll >= baseline_ll
