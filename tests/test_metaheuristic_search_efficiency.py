"""Before/after unique-evaluation benchmarks for count and CMF search (PR #46)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor.genetic_algorithm import GeneticAlgorithmSearch
from metacountregressor.search_fingerprint import SearchContext, spec_fingerprint
from test_metaheuristic_perturbations import FakeEvaluator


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
