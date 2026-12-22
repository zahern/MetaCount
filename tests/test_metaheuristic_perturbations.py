"""Effective-spec perturbation guard tests across production search engines.

Covers per-algorithm no-op handling on collapsed specification spaces,
single legal-neighbour fallback, fingerprint cache reuse and fixed-seed
reproducibility.  Likelihood maths are untouched; these tests count fits.
"""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd
import pytest

from metacountregressor.search_errors import SearchFailureTracker
from metacountregressor.search_fingerprint import (
    SearchContext,
    score_is_failed,
    spec_fingerprint,
)

_DISTS = ["normal", "lognormal", "triangular", "uniform", "neglognormal"]


@pytest.fixture(autouse=True)
def _preserve_global_rng_state():
    np_state = np.random.get_state()
    py_state = random.getstate()
    try:
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


class FakeEvaluator:
    """Lightweight count-structure evaluator with inactive dist genes.

    Decision layout: [roles (D), distributions (D), dispersion (1)].
    Distributions only matter for random roles; fixed and excluded genes
    carry inert distribution/dispersion metadata suitable for testing
    effective-spec collapse.
    """

    mode = "single"

    def __init__(self, *, constant_spec=False, vars=("A", "B"),
                 allowed=None, ignore_dispersion=False):
        self.vars = list(vars)
        self.allowed_roles = allowed or {
            v: [0, 1, 2] for v in self.vars
        }
        self.allowed_distributions = {
            v: list(_DISTS) for v in self.vars
        }
        self.max_latent_classes = 1
        self._force_included_vars = set()
        self._banned_variables = set()
        self.mutual_exclusion = None
        self.strong_heredity = None
        self.cache = {}
        self.fingerprint_cache = {}
        self.failure_tracker = SearchFailureTracker()
        self.constant_spec = constant_spec
        self.ignore_dispersion = ignore_dispersion
        self.fit_count = 0
        self._last_fit_cache = None
        self._last_successful_decision = None
        self.last_rejection_reason = None
        self.instance_name = "run_test"

    def structural_signature(self, spec):
        if spec is None:
            return None
        return (
            tuple(sorted(spec.get("fixed_terms", []))),
            tuple(sorted(spec.get("rdm_terms", []))),
            tuple(sorted(spec.get("rdm_cor_terms", []))),
            int(spec.get("dispersion", 0) or 0),
            int(spec.get("latent_classes", 1) or 1),
            str(spec.get("model", "poisson")),
        )

    def build_spec(self, decision):
        d = np.asarray(decision, dtype=int).reshape(-1)
        D = len(self.vars)
        if self.constant_spec:
            return {
                "fixed_terms": ["A"],
                "rdm_terms": [],
                "rdm_cor_terms": [],
                "grouped_terms": [],
                "hetro_in_means": [],
                "zi_terms": [],
                "dispersion": 0,
                "latent_classes": 1,
                "model": "poisson",
            }
        fixed = []
        rdm = []
        for i, var in enumerate(self.vars):
            role = int(d[i]) if i < len(d) else 0
            if role == 1:
                fixed.append(var)
            elif role in (2, 3):
                code = int(d[D + i]) if len(d) > D + i else 0
                dist = _DISTS[code % len(_DISTS)]
                rdm.append(f"{var}:{dist}")
        disp = 0
        if len(d) > 2 * D and not self.ignore_dispersion:
            disp = int(d[2 * D]) % 2
        return {
            "fixed_terms": fixed,
            "rdm_terms": rdm,
            "rdm_cor_terms": [],
            "grouped_terms": [],
            "hetro_in_means": [],
            "zi_terms": [],
            "dispersion": disp,
            "latent_classes": 1,
            "model": "poisson",
        }

    def fitness(self, decision):
        d = np.asarray(decision, dtype=int).reshape(-1)
        self.fit_count += 1
        D = len(self.vars)
        roles = [int(v) for v in d[:D]]
        return float(10.0 + sum((i + 1) * abs(r) for i, r in enumerate(roles)))


class FakeBuilder:
    def __init__(self):
        self.df = pd.DataFrame(
            {
                "A": np.linspace(0.0, 2.0, 24),
                "B": np.linspace(-1.0, 1.0, 24),
                "X": np.linspace(0.0, 2.0, 24),
                "W": np.linspace(-1.0, 1.0, 24),
            }
        )


class DummyLegacyObjective:
    """Minimal legacy ObjectiveFunction protocol for SA/DE/HS tests."""

    is_multi = False
    _obj_1 = "bic"
    _obj_2 = "MSE"

    def __init__(self, constant=True):
        self.constant = constant
        self.is_multi = False
        self._obj_1 = "bic"
        self._obj_2 = "MSE"
        self.instance_name = "run_legacy"
        self._characteristics = 2
        self._max_characteristics = 90
        self._min_characteristics = 0
        self._discrete_values = [[0, 1], [0, 1], [0, 1, 2], [0, 1]]
        self.complexity_level = 4
        self.solution_analyst = None
        self.Last_Sol = None
        self._max_imp = 6
        self._max_time = 10
        self._hmcr = 0.9
        self._par = 0.3
        self._hms = 3
        self._mpai = 1
        self._mpap = 0.5
        self._max_iterations_improvement = 4
        self.fits = 0
        self.failure_tracker = SearchFailureTracker()
        self.search_diagnostics = None
        self.no_distinct_neighbor = False

    def get_num_parameters(self):
        return 4

    def get_num_discrete_values(self, i):
        return len(set(self._discrete_values[i]))

    def get_value(self, i, j=None):
        vals = self._discrete_values[i]
        if j is None:
            return random.choice(vals)
        return vals[int(j) % len(vals)]

    def get_index(self, i, v):
        vals = self._discrete_values[i]
        return vals.index(v) if v in vals else 0

    def modulo_or_divisor(self, a, b):
        r = a % b
        return b if r == 0 else r

    def get_indexes_of_ints(self):
        return [0, 1, 2, 3]

    def _get_obj1(self):
        return self._obj_1

    def _get_obj2(self):
        return self._obj_2

    def get_param_num(self, dispersion=0):
        return 1

    def get_max_imp(self):
        return self._max_imp

    def get_max_time(self):
        return self._max_time

    def get_hmcr(self):
        return self._hmcr

    def get_par(self):
        return self._par

    def get_hms(self):
        return self._hms

    def get_mpai(self):
        return self._mpai

    def get_mpap(self):
        return self._mpap

    def get_termination_iter(self):
        return self._max_iterations_improvement

    def use_random_seed(self):
        return False

    def set_random_seed(self):
        return None

    def maximize(self):
        return False

    def nbr_routine(self, vector):
        return None

    def modify_initial_fit(self, data):
        return data

    def reconstruct_vector(self, data):
        return data

    def repair(self, vector):
        return None

    def get_fitness(self, vector, multi=False, verbose=False, max_routine=3):
        self.fits += 1
        v = [int(x) for x in vector]
        score = 7.0 + sum((i + 1) * abs(v[i]) for i in range(min(2, len(v))))
        result = {"bic": score, "MSE": score, "layout": v}
        self.Last_Sol = result
        return result

    def effective_spec(self, vector):
        if self.constant:
            return {"fixed_terms": ["A"], "rdm_terms": [], "dispersion": 0}
        v = [int(x) for x in vector]
        fixed = [f"v{i}" for i in range(min(2, len(v))) if v[i] == 1]
        rdm = [f"v{i}:normal" for i in range(min(2, len(v))) if v[i] == 2]
        return {
            "fixed_terms": fixed,
            "rdm_terms": rdm,
            "dispersion": int(v[2]) if len(v) > 2 else 0,
        }


def test_search_context_retry_bound_fallback_and_no_distinct_status():
    ev = FakeEvaluator()
    context = SearchContext(ev, max_retries=2)
    current = np.array([1, 0, 0, 0, 0], dtype=int)
    calls = {"n": 0}

    def always_same(_attempt):
        calls["n"] += 1
        return current.copy()

    # Retry exactly max_retries+1 times, then enumerate legal neighbours.
    # Legal domains: A role [0,1,2], B role [0,1,2], dists, dispersion.
    res = context.propose(current, always_same, max_retries=1)
    assert calls["n"] == 2
    assert res.status == "ok" and res.used_fallback
    assert res.fingerprint != context.fingerprint(current)
    assert context.diagnostics.retries == 1
    assert context.diagnostics.fallback_enumerations == 1
    assert context.diagnostics.no_distinct_neighbor == 0

    # A single-spec world exhausts retries + fallback and reports status.
    const_ev = FakeEvaluator(constant_spec=True)
    ctx2 = SearchContext(const_ev, max_retries=2)
    r2 = ctx2.propose(
        np.array([1, 1, 0, 0, 0], dtype=int),
        lambda _attempt: np.array([1, 1, 0, 0, 0], dtype=int),
    )
    assert r2.status == "no_distinct_neighbor"
    assert r2.decision is None
    assert ctx2.diagnostics.retries == 2
    assert ctx2.diagnostics.fallback_enumerations == 1
    assert ctx2.diagnostics.no_distinct_neighbor == 1
    assert ctx2.diagnostics.status == "no_distinct_neighbor"
    assert ctx2.diagnostics.as_dict()["no_op_rate"] == pytest.approx(1.0)


def _run_advanced_sa(ev, *, init=None, max_iter=3, seed=0):
    from metacountregressor.Solvers_METAJAX import AdvancedSimulatedAnnealing

    np.random.seed(seed)
    sa = AdvancedSimulatedAnnealing(
        ev,
        dimension=2 * len(ev.vars) + 1,
        max_iter=max_iter,
        T0=1.0,
        init_solution=init,
        max_spec_retries=2,
    )
    out = sa.optimize()
    return sa, out


def _run_multistart_sa(ev, *, init=None, n_starts=2, max_iter=2):
    from metacountregressor.Solvers_METAJAX import MultiStartSA


    sa = MultiStartSA(
        ev,
        dimension=2 * len(ev.vars) + 1,
        n_starts=n_starts,
        n_jobs=1,
        max_iter=max_iter,
        T0=1.0,
        init_solutions=[init] if init is not None else None,
        max_spec_retries=1,
    )
    return sa, sa.optimize()


def _run_ga(ev, *, max_iter=2, seed=0):
    from metacountregressor.genetic_algorithm import GeneticAlgorithmSearch

    np.random.seed(seed)
    ga = GeneticAlgorithmSearch(
        ev,
        dimension=2 * len(ev.vars) + 1,
        population_size=4,
        max_iter=max_iter,
        seed=seed,
        max_spec_retries=1,
        min_active=1,
    )
    out = ga.optimize()
    return ga, out


def _run_nsga(ev, operator, *, max_iter=2, seed=0):
    from metacountregressor.Solvers_METAJAX import NSGA2Engine

    np.random.seed(seed)
    eng = NSGA2Engine(
        ev,
        operator,
        dimension=2 * len(ev.vars) + 1,
        pop_size=4,
        max_iter=max_iter,
        n_jobs=1,
        max_spec_retries=1,
    )
    out = eng.optimize()
    return eng, out


def _run_agds(ev, *, max_iter=2):
    from metacountregressor.experiment_package import _AGDSEvaluatorObjective
    from metacountregressor.metaheuristics import SparseEA_AGDS

    obj = _AGDSEvaluatorObjective(ev)
    solver = SparseEA_AGDS(
        obj, _pop_size=4, _max_iter=max_iter, max_spec_retries=1
    )
    out = solver.run()
    return solver, obj, out


def test_each_engine_reports_no_distinct_neighbor_on_saturated_space():
    # SA
    ev = FakeEvaluator(constant_spec=True)
    sa, _ = _run_advanced_sa(
        ev, init=np.array([1, 1, 0, 0, 0], dtype=int)
    )
    assert sa.no_distinct_neighbor is True
    assert sa.search_diagnostics["status"] == "no_distinct_neighbor"
    assert sa.search_diagnostics["fallback_enumerations"] >= 1
    assert ev.fit_count == 1

    # Parallel SA (MultiStartSA; n_jobs=1 exercises aggregation path)
    ev_ms = FakeEvaluator(constant_spec=True)
    ms, _ = _run_multistart_sa(
        ev_ms, init=np.array([1, 1, 0, 0, 0], dtype=int)
    )
    assert ms.no_distinct_neighbor is True
    assert ms.search_diagnostics["status"] == "no_distinct_neighbor"
    assert ms.search_diagnostics["no_distinct_neighbor"] >= 1
    assert ev_ms.fit_count == 1

    # GA
    ev_ga = FakeEvaluator(constant_spec=True)
    ga, _ = _run_ga(ev_ga)
    assert ga.no_distinct_neighbor is True
    assert ga.search_diagnostics["status"] == "no_distinct_neighbor"
    assert ga.search_diagnostics["cache_hits"] >= 1
    assert ev_ga.fit_count == 1

    # DE / HS engines share NSGA2Engine
    for cls_name in ("AdaptiveDE", "DynamicHarmony"):
        import metacountregressor.Solvers_METAJAX as S

        operator = getattr(S, cls_name)()
        ev_ns = FakeEvaluator(constant_spec=True)
        ns, _ = _run_nsga(ev_ns, operator)
        assert ns.no_distinct_neighbor is True
        assert ns.search_diagnostics["status"] == "no_distinct_neighbor"
        assert ns.search_diagnostics["fallback_enumerations"] >= 1
        assert ev_ns.fit_count == 1

    # AGDS
    ev_ag = FakeEvaluator(constant_spec=True)
    agds, obj, _ = _run_agds(ev_ag)
    assert agds.no_distinct_neighbor is True
    assert agds.search_diagnostics["status"] == "no_distinct_neighbor"
    assert ev_ag.fit_count == 1


def test_bandit_guided_sa_uses_guard_and_reports_no_distinct(monkeypatch, tmp_path):
    from metacountregressor.adaptive_search import BanditGuidedSA

    monkeypatch.chdir(tmp_path)
    ev = FakeEvaluator(constant_spec=True)
    sa = BanditGuidedSA(
        FakeBuilder(),
        ev,
        t_start=1.0,
        t_end=0.5,
        alpha=0.99,
        use_checker=False,
        max_spec_retries=1,
    )
    out = sa.run(max_iter=4, seed=0, print_every=0)
    assert out["no_distinct_neighbor"] is True
    diag = out["search_diagnostics"]
    assert diag["status"] == "no_distinct_neighbor"
    assert diag["fallback_enumerations"] >= 1
    assert diag["no_op_proposals"] >= 2
    assert ev.fit_count == 1


def test_legacy_sa_de_hs_use_guard_and_reports_no_distinct(monkeypatch, tmp_path):
    from metacountregressor import metaheuristics as M

    monkeypatch.chdir(tmp_path)

    # Legacy SA
    obj_sa = DummyLegacyObjective(constant=True)
    random.seed(0); np.random.seed(0)
    M.simulated_annealing(
        obj_sa,
        _max_iter=3,
        alpha=0.9,
        _num_intl_slns=3,
        _crossover_perc=0.2,
        _spec_max_retries=1,
    )
    assert obj_sa.fits == 1
    assert obj_sa.no_distinct_neighbor is True
    assert obj_sa.search_diagnostics["status"] == "no_distinct_neighbor"

    # Legacy DE
    obj_de = DummyLegacyObjective(constant=True)
    random.seed(0); np.random.seed(0)
    M.differential_evolution(
        obj_de,
        _max_iter=2,
        _pop_size=4,
        _AI=1,
        _cr=0.5,
        max_spec_retries=1,
    )
    assert obj_de.fits == 1
    assert obj_de.no_distinct_neighbor is True
    assert obj_de.search_diagnostics["status"] == "no_distinct_neighbor"

    # Legacy HS
    obj_hs = DummyLegacyObjective(constant=True)
    random.seed(0); np.random.seed(0)
    M.harmony_search(obj_hs, _max_imp=4, _hms=3, _spec_max_retries=1)
    assert obj_hs.fits == 1
    assert obj_hs.no_distinct_neighbor is True
    assert obj_hs.search_diagnostics["status"] == "no_distinct_neighbor"
    # kwargs are forwarded to HarmonySearch: the retry bound must be honored.
    assert obj_hs.search_diagnostics["retries"] == 1


def test_delphos_rl_reuses_fingerprint_cache_and_marks_no_distinct():
    from metacountregressor.copilot.delphos.env import DelphosCountEnv
    from metacountregressor.copilot.delphos.search import (
        DelphosSearch,
        SearchConfig,
    )
    from metacountregressor.copilot.delphos.state import (
        SearchSpace,
        VariableSpec,
    )

    ev = FakeEvaluator(vars=("X",), allowed={"X": [0, 1]}, constant_spec=True)
    space = SearchSpace(
        (
            VariableSpec(
                "X",
                (("identity", "X"),),
                ("fixed",),
                allowed_distributions=("normal",),
            ),
        ),
        max_latent_classes=1,
        allow_dispersion=False,
        family="count",
    )
    env = DelphosCountEnv(ev, space, max_steps=4, seed=0, max_spec_retries=1)
    cfg = SearchConfig(n_episodes=2, seed=0, verbose=False, log_every=100)
    search = DelphosSearch(env, cfg)
    history = search.run()
    assert len(history) == 2
    # One fit for the null baseline (excluded X) + one for the default
    # candidate (fixed X); episode 2 reuses the cached candidate.
    assert ev.fit_count == 2
    assert env.n_fits == 2
    assert search.no_distinct_neighbor is True
    diag = env.search_diagnostics
    assert diag["status"] == "no_distinct_neighbor"
    assert diag["cache_hits"] >= 1
    assert diag["unique_evaluations"] == 2
    assert diag["effective_proposals"] == 0
    assert diag["retries"] == 0


def test_fixed_seed_reproducibility_across_engines():
    init = np.array([1, 0, 0, 0, 0], dtype=int)

    # SA
    ev1, ev2 = FakeEvaluator(), FakeEvaluator()
    sa1, (arch1, score1) = _run_advanced_sa(ev1, init=init, max_iter=4, seed=7)
    sa2, (arch2, score2) = _run_advanced_sa(ev2, init=init, max_iter=4, seed=7)
    assert np.array_equal(arch1, arch2)
    assert np.allclose(score1, score2)
    assert sa1.search_diagnostics == sa2.search_diagnostics
    assert ev1.fit_count == ev2.fit_count

    # GA
    ev1, ev2 = FakeEvaluator(), FakeEvaluator()
    ga1, (a1, s1) = _run_ga(ev1, max_iter=2, seed=3)
    ga2, (a2, s2) = _run_ga(ev2, max_iter=2, seed=3)
    assert np.array_equal(a1, a2)
    assert np.allclose(s1, s2)
    assert ga1.search_diagnostics == ga2.search_diagnostics
    assert ev1.fit_count == ev2.fit_count

    # DE engine
    import metacountregressor.Solvers_METAJAX as S

    ev1, ev2 = FakeEvaluator(), FakeEvaluator()
    e1, (x1, y1) = _run_nsga(ev1, S.AdaptiveDE(), max_iter=2, seed=5)
    e2, (x2, y2) = _run_nsga(ev2, S.AdaptiveDE(), max_iter=2, seed=5)
    assert np.array_equal(x1, x2)
    assert np.allclose(y1, y2)
    assert e1.search_diagnostics == e2.search_diagnostics
    assert ev1.fit_count == ev2.fit_count

    # AGDS
    ev1, ev2 = FakeEvaluator(), FakeEvaluator()
    random.seed(4); np.random.seed(4)
    g1, _, r1 = _run_agds(ev1, max_iter=2)
    random.seed(4); np.random.seed(4)
    g2, _, r2 = _run_agds(ev2, max_iter=2)
    assert r1[0] == r2[0] and r1[1] == r2[1]
    assert g1.search_diagnostics == g2.search_diagnostics
    assert ev1.fit_count == ev2.fit_count

    # BanditGuidedSA
    from metacountregressor.adaptive_search import BanditGuidedSA

    ev1 = FakeEvaluator()
    ev2 = FakeEvaluator()
    b1 = BanditGuidedSA(FakeBuilder(), ev1, use_checker=False, max_spec_retries=1)
    b2 = BanditGuidedSA(FakeBuilder(), ev2, use_checker=False, max_spec_retries=1)
    o1 = b1.run(max_iter=3, seed=11, print_every=0)
    o2 = b2.run(max_iter=3, seed=11, print_every=0)
    assert np.array_equal(o1["best_solution"], o2["best_solution"])
    assert o1["best_score"] == o2["best_score"]
    assert o1["search_diagnostics"] == o2["search_diagnostics"]
    assert ev1.fit_count == ev2.fit_count


def test_equivalent_genotypes_reuse_cached_objective_value():
    ev = FakeEvaluator()
    context = SearchContext(ev, max_retries=1)
    # Fixed role ignores distribution and dispersion genes.
    a = np.array([1, 0, 0, 3, 0], dtype=int)
    b = np.array([1, 0, 4, 1, 0], dtype=int)
    assert context.fingerprint(a) == context.fingerprint(b)
    assert spec_fingerprint(ev.build_spec(a)) == spec_fingerprint(ev.build_spec(b))
    r1 = context.evaluate(
        a, lambda d: ev.fitness(d),
        fingerprint=context.fingerprint(a),
        failed_fn=lambda v: score_is_failed(v, 1e12),
    )
    r2 = context.evaluate(
        b, lambda d: ev.fitness(d),
        fingerprint=context.fingerprint(b),
        failed_fn=lambda v: score_is_failed(v, 1e12),
    )
    assert r1 == r2
    assert ev.fit_count == 1
    assert context.diagnostics.cache_hits == 1
    assert context.diagnostics.unique_evaluations == 1


def test_legacy_multithreaded_wrappers_use_guard_and_deduplicate(monkeypatch, tmp_path):
    """Exercise the legacy MP entry points with a synchronous in-process pool."""
    from contextlib import redirect_stdout
    import io
    from metacountregressor import metaheuristics as M

    class SyncPool:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, items):
            return [fn(item) for item in items]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(M.mp, "Pool", lambda processes=None: SyncPool())
    monkeypatch.setattr(M, "logger", lambda *a, **k: None)

    for mode in ("de", "sa", "hs"):
        obj = DummyLegacyObjective(constant=True)
        obj._hms = 2
        obj._max_imp = 2
        random.seed(0)
        np.random.seed(0)
        solver = M.Mutlithreaded_Meta(
            obj, _pop_size=4, _AI=1, _cr=0.5, _spec_max_retries=1
        )
        solver._hms = 2
        solver._MAX_ITERATIONS = 2
        with redirect_stdout(io.StringIO()):
            if mode == "de":
                solver.run_mp()
            elif mode == "sa":
                solver.run_sa()
            else:
                solver.run_hs_mp()
        assert obj.fits == 1, mode
        assert solver.no_distinct_neighbor is True, mode
        assert obj.search_diagnostics["status"] == "no_distinct_neighbor", mode
        assert obj.search_diagnostics["cache_hits"] >= 1, mode


def test_context_repairs_before_hashing_and_evaluating():
    ev = FakeEvaluator(allowed={"A": [1], "B": [0, 1]})
    raw = np.array([0, 1, 0, 0, 0], dtype=int)

    def repair(decision):
        fixed = np.asarray(decision, dtype=int).copy()
        fixed[0] = 1
        fixed[1] = 0
        return fixed

    context = SearchContext(ev, repair_fn=repair, max_retries=0)
    seen = []

    def evaluate(decision):
        seen.append(np.asarray(decision, dtype=int).copy())
        return 12.0

    assert context.evaluate(raw, evaluate) == 12.0
    assert len(seen) == 1
    assert seen[0].tolist() == [1, 0, 0, 0, 0]
    # Second call hashes the repaired effective spec and reuses the value.
    assert context.evaluate(raw, evaluate) == 12.0
    assert len(seen) == 1
    assert context.diagnostics.cache_hits == 1
    assert context.diagnostics.unique_evaluations == 1

    # A batch of raw candidates is also repaired before evaluation and keys.
    seen.clear()
    ctx2 = SearchContext(ev, repair_fn=repair)
    batch = [raw, np.array([0, 0, 3, 4, 1], dtype=int)]
    out = ctx2.evaluate_many(batch, lambda items: [evaluate(d) for d in items])
    assert out == [12.0, 12.0]
    assert all(d[0] == 1 and d[1] == 0 for d in seen)
    assert ctx2.diagnostics.unique_evaluations == 1
    assert ctx2.diagnostics.cache_hits == 1

    ctx3 = SearchContext(FakeEvaluator())
    with pytest.raises(ValueError, match="returned 1 result"):
        ctx3.evaluate_many(
            [
                np.array([1, 0, 0, 0, 0], dtype=int),
                np.array([0, 1, 0, 0, 0], dtype=int),
            ],
            lambda items: [1.0],
        )


def test_context_fallback_scan_is_bounded_by_examined_candidates():
    ev = FakeEvaluator(constant_spec=True)
    context = SearchContext(ev, max_retries=0)
    current = np.array([0, 0, 0, 0, 0], dtype=int)
    domains = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 500 for _ in range(5)]
    result = context.propose(
        current,
        lambda _attempt: current.copy(),
        domains=domains,
        max_fallback_examined=10,
    )
    assert result.status == "no_distinct_neighbor"
    assert context.diagnostics.fallback_enumerations == 1
    assert context.diagnostics.no_distinct_neighbor == 1


class _RepairingLegacyObjective(DummyLegacyObjective):
    def repair(self, vector):
        vector[0] = 1
        return None

    def effective_spec(self, vector):
        v = [int(x) for x in vector]
        return {
            "fixed_terms": ["v0"] if v[0] == 1 else [],
            "rdm_terms": [],
            "dispersion": int(v[2]) if len(v) > 2 else 0,
        }


def test_legacy_sa_stores_repaired_layout_as_incumbent(monkeypatch, tmp_path):
    from metacountregressor import metaheuristics as M

    monkeypatch.chdir(tmp_path)
    obj = _RepairingLegacyObjective(constant=False)
    random.seed(0)
    np.random.seed(0)
    sa = M.SimulatedAnnealing(
        obj, _num_intl_slns=1, _max_iter=1, _spec_max_retries=1
    )
    sa._search_context = M._legacy_context(sa)
    initial = sa._initialize(initial_slns=[[0, 1, 0, 1]])
    assert initial[0][0][0] == 1
    assert sa._sa_memory and sa._sa_memory[0]["layout"][0] == 1


def test_bandit_fallback_on_distribution_gene_does_not_crash():
    from metacountregressor.adaptive_search import BanditGuidedSA

    ev = FakeEvaluator(vars=("A",), allowed={"A": [2]})
    sa = BanditGuidedSA(
        FakeBuilder(),
        ev,
        t_start=1.0,
        t_end=0.5,
        alpha=0.99,
        use_checker=False,
        max_spec_retries=1,
    )
    out = sa.run(max_iter=4, seed=0, print_every=0)
    assert np.isfinite(out["best_score"])
    assert out["search_diagnostics"]["effective_proposals"] >= 1


def test_multistart_sa_reuses_initialization_cache_without_refit():
    from metacountregressor.Solvers_METAJAX import MultiStartSA

    ev = FakeEvaluator(constant_spec=True)
    np.random.seed(2)
    sa = MultiStartSA(
        ev,
        dimension=5,
        n_starts=2,
        n_jobs=1,
        max_iter=1,
        T0=1.0,
        max_spec_retries=1,
    )
    sa.optimize()
    assert ev.fit_count == 1
    assert sa.search_diagnostics["unique_evaluations"] == 1
    assert sa.search_diagnostics["cache_hits"] >= 1


def test_delphos_failed_fit_is_recorded_but_not_cached():
    from metacountregressor.copilot.delphos.env import DelphosCountEnv
    from metacountregressor.copilot.delphos.state import (
        SearchSpace,
        VariableSpec,
    )

    class ToggleEvaluator:
        def __init__(self):
            self.vars = ["X"]
            self.allowed_roles = {"X": [0, 1]}
            self.allowed_distributions = {"X": ["normal"]}
            self.max_latent_classes = 1
            self.cache = {}
            self._last_fit_cache = None
            self.calls = 0
            self.fail_fixed = True

        def fitness(self, decision):
            d = np.asarray(decision, dtype=float)
            self.calls += 1
            if self.fail_fixed and int(d[0]) == 1:
                raise ValueError("forced failure")
            return 100.0

    ev = ToggleEvaluator()
    space = SearchSpace(
        (
            VariableSpec(
                "X",
                (("identity", "X"),),
                ("excluded", "fixed"),
                allowed_distributions=("normal",),
            ),
        ),
        max_latent_classes=1,
        allow_dispersion=False,
        family="count",
    )
    env = DelphosCountEnv(ev, space, max_steps=4, seed=0, max_spec_retries=1)
    state = space.default_state()  # default role is fixed
    fp = env.fingerprint(state)

    failed = env.evaluate_state(state)
    assert not failed.success
    assert ev.calls == 2  # baseline (excluded) + failed fixed candidate
    assert fp not in env.fingerprint_cache
    assert fp not in env._evaluated_fps
    assert len(env._eval_cache) == 0
    assert env.diagnostics.failed_fits == 1
    assert env.diagnostics.unique_evaluations == 2

    ev.fail_fixed = False
    ok = env.evaluate_state(state)
    assert ok.success and not ok.from_cache
    assert ev.calls == 3
    assert fp in env.fingerprint_cache
    assert fp in env._evaluated_fps
    assert env.diagnostics.failed_fits == 1
    assert env.diagnostics.unique_evaluations == 3

    cached = env.evaluate_state(state)
    assert cached.success and cached.from_cache
    assert ev.calls == 3
    assert env.diagnostics.cache_hits >= 1
