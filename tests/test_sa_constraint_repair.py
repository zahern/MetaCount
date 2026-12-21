"""Regression tests for SA constraint handling and repair."""
import numpy as np
import pandas as pd
import pytest

from metacountregressor import ExperimentBuilder, ModelConstraints
from metacountregressor.Solvers_METAJAX import AdvancedSimulatedAnnealing


def _toy(n=240, seed=0):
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


def _evaluator(df=None, seed=0, n_vars=2):
    df = _toy(seed=seed) if df is None else df
    if n_vars == 3 and "Z" not in df.columns:
        rng = np.random.default_rng(seed + 1000)
        df = df.assign(Z=rng.normal(size=len(df)))
    variables = ["AADT", "X", "Z"][:n_vars]
    builder = ExperimentBuilder(
        df=df, id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    c = ModelConstraints()
    for var in variables:
        c.set_roles(var, [0, 1])
    c.force_include("AADT")
    ev = builder.build_evaluator(
        variables=variables,
        constraints=c,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=30,
    )
    return builder, ev


@pytest.mark.parametrize("n_vars", [2, 3])
def test_valid_fixed_seed_search_with_force_include_avoids_invalid_specs(
    n_vars,
):
    builder, ev = _evaluator(seed=3, n_vars=n_vars)
    assert "AADT" in ev._force_included_vars
    assert ev.allowed_roles["AADT"] == [1]

    result = builder.run(
        ev, algo="sa", max_iter=1, n_starts=1, seed=0, refit=False
    )

    assert np.isfinite(result["best_score"])
    assert result["best_score"] < 1e12
    assert all(float(v) < 1e12 for v in ev.cache.values())


def test_sa_fallback_respects_min_active_and_allowed_roles():
    _, ev = _evaluator(seed=3)
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 2 + 1, max_iter=1)
    solution = np.array([1, 1, 0, 0, 0])

    neighbor = sa.generate_neighbor(solution, max_attempts=0, min_active=2)

    assert ev.build_spec(neighbor) is not None
    assert int((neighbor[:2] != 0).sum()) >= 2
    assert neighbor[0] == 1


def test_sa_repair_keeps_roles_allowed():
    df = _toy(seed=3)
    rng = np.random.default_rng(3 + 1000)
    df = df.assign(Z=rng.normal(size=len(df)))
    builder = ExperimentBuilder(
        df=df, id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    c = ModelConstraints()
    c.set_roles("AADT", [0, 1])
    c.set_roles("X", [0, 1, 5])
    c.set_roles("Z", [0, 1])
    ev = builder.build_evaluator(
        variables=["AADT", "X", "Z"],
        constraints=c,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=30,
    )
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    repaired = sa.repair(np.array([1, 5, 0, 0, 0, 0, 0]))

    assert ev.build_spec(repaired) is not None
    for i, var in enumerate(ev.vars):
        assert int(repaired[i]) in ev.allowed_roles[var]


def test_sa_repair_keeps_force_included_variable_in_mutex_group():
    df = _toy(seed=3)
    builder = ExperimentBuilder(
        df=df, id_col="ID", y_col="Y", offset_col="OFFSET"
    )
    c = ModelConstraints()
    c.set_roles("X", [0, 1])
    c.set_roles("AADT", [0, 1])
    c.force_include("AADT")
    c.mutual_exclusion(["X", "AADT"])
    ev = builder.build_evaluator(
        variables=["X", "AADT"],
        constraints=c,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=30,
    )
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 2 + 1, max_iter=1)
    repaired = sa.repair(np.array([1, 1, 0, 0, 0]))

    assert ev.build_spec(repaired) is not None
    assert repaired[1] == 1


def _simple_evaluator(roles, *, force_include=None, heredity=None,
                      mutex=None, max_latent_classes=1):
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


def _force_sa_move(monkeypatch, move_name, step_choice=None):
    import metacountregressor.experiment_package as experiment_package

    original_choice = np.random.choice

    def choose_move(values, *args, **kwargs):
        if isinstance(values, (list, tuple)) and values:
            if values[0] == "explore":
                return move_name
            if step_choice is not None and list(values) == [-1, 1]:
                return step_choice
        return original_choice(values, *args, **kwargs)

    class _RandomProxy:
        def __getattr__(self, name):
            if name == "choice":
                return choose_move
            return getattr(np.random, name)

    class _NPProxy:
        def __getattr__(self, name):
            if name == "random":
                return _RandomProxy()
            return getattr(np, name)

    monkeypatch.setattr(experiment_package, "np", _NPProxy())


def test_sa_het_var_move_skips_banned_variables(monkeypatch):
    ev = _simple_evaluator({"AADT": [0, 1, 2, 3], "X": [0, 1, 2, 3]})
    ev.allowed_roles["X"] = [0, 1, 2, 3, 9]
    ev._banned_variables = {"X"}
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 2 + 1, max_iter=1)
    solution = np.array([2, 0, 0, 0, 0])

    _force_sa_move(monkeypatch, "het_var")
    neighbor = sa.generate_neighbor(solution, max_attempts=1, min_active=2)

    assert int(neighbor[1]) == 0
    spec = ev.build_spec(neighbor)
    assert spec is not None
    assert "X" not in spec.get("hetro_in_variances", [])


def test_sa_het_var_then_repair_does_not_revive_banned_variable(monkeypatch):
    ev = _simple_evaluator({"AADT": [0, 1, 2, 3], "X": [0, 1, 2, 3]})
    ev.allowed_roles["AADT"] = [0, 1, 2, 3, 9]
    ev._banned_variables = {"X"}
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 2 + 1, max_iter=1)
    solution = np.array([1, 0, 0, 0, 0])

    _force_sa_move(monkeypatch, "het_var")
    neighbor = sa.generate_neighbor(solution, max_attempts=1, min_active=1)

    assert int(neighbor[1]) == 0
    assert int(neighbor[0]) in (2, 3)
    spec = ev.build_spec(neighbor)
    assert spec is not None
    assert all(
        not str(term).startswith("X:")
        for term in spec.get("rdm_terms", [])
    )


@pytest.mark.parametrize(
    "parent_roles, expected_role", [([0, 1], 1), ([0, 2], 2)]
)
def test_sa_repair_activates_parent_of_force_included_child(
    parent_roles, expected_role
):
    ev = _simple_evaluator(
        {"AADT": parent_roles, "X": [0, 1]},
        force_include=["X"],
        heredity=[("X", "AADT")],
    )
    assert "X" in ev._force_included_vars
    assert ev.allowed_roles["X"] == [1]
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 2 + 1, max_iter=1)
    solution = np.array([0, 1, 0, 0, 0])
    assert ev.build_spec(solution) is None

    repaired = sa.repair(solution.copy())

    assert repaired[0] == expected_role
    assert repaired[1] == 1
    assert ev.build_spec(repaired) is not None


@pytest.mark.parametrize("protected_role", [7, 8, 9])
def test_sa_lc_cleanup_remaps_force_included_roles_to_feasible_role(
    monkeypatch, protected_role
):
    ev = _simple_evaluator(
        {"AADT": [0, 1], "X": [0, 1]},
        force_include=["AADT"],
        max_latent_classes=2,
    )
    ev.allowed_roles["AADT"] = [1, protected_role]
    ev.allowed_roles["X"] = [0, protected_role]
    assert "AADT" in ev._force_included_vars
    assert 0 not in ev.allowed_roles["AADT"]
    sa = AdvancedSimulatedAnnealing(ev, dimension=4 * 2 + 2, max_iter=1)
    solution = np.zeros(4 * 2 + 2, dtype=int)
    solution[:2] = [protected_role, protected_role]
    solution[2 * 2 + 1] = 1  # two latent classes
    assert ev.build_spec(solution) is not None

    _force_sa_move(monkeypatch, "lc_step", step_choice=-1)
    neighbor = sa.generate_neighbor(solution, max_attempts=1, min_active=1)

    assert int(neighbor[2 * 2 + 1]) == 0
    assert int(neighbor[0]) == 1
    assert int(neighbor[1]) == 0
    assert sa.is_feasible(neighbor)
    assert ev.build_spec(neighbor) is not None


def test_sa_lc_cleanup_rejects_protected_role7_without_feasible_fallback(
    monkeypatch,
):
    ev = _simple_evaluator(
        {"AADT": [0, 1], "X": [0, 1]},
        force_include=["AADT"],
        max_latent_classes=2,
    )
    ev.allowed_roles["AADT"] = [7]
    ev.allowed_roles["X"] = [0, 7]
    sa = AdvancedSimulatedAnnealing(ev, dimension=4 * 2 + 2, max_iter=1)
    solution = np.zeros(4 * 2 + 2, dtype=int)
    solution[:2] = [7, 7]
    solution[2 * 2 + 1] = 1  # two latent classes
    assert sa.is_feasible(solution)
    assert ev.build_spec(solution) is not None

    _force_sa_move(monkeypatch, "lc_step", step_choice=-1)
    neighbor = sa.generate_neighbor(solution, max_attempts=1, min_active=1)

    # The single-class transition is rejected because role 7 has no outcome
    # term and cannot be remapped under the allowed roles.
    assert int(neighbor[2 * 2 + 1]) == 1
    assert int(neighbor[0]) == 7
    assert sa.is_feasible(neighbor)
    assert ev.build_spec(neighbor) is not None



def test_sa_repair_chained_heredity_activates_missing_ancestors():
    ev = _simple_evaluator(
        {"A": [0, 1], "B": [0, 1], "C": [0, 1]},
        force_include=["C"],
        heredity=[("C", "B"), ("B", "A")],
    )
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    solution = np.array([0, 1, 1, 0, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert repaired[0] != 0 and repaired[1] != 0 and repaired[2] != 0
    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None


def test_sa_repair_keeps_mutex_after_protected_heredity_activation():
    ev = _simple_evaluator(
        {"A": [0, 1], "B": [0, 1], "C": [0, 1]},
        force_include=["C"],
        heredity=[("C", "A")],
        mutex=[("A", "B")],
    )
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    solution = np.array([0, 1, 1, 0, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert repaired[0] != 0 and repaired[1] == 0 and repaired[2] != 0
    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None


def test_sa_repair_keeps_random_support_for_special_roles():
    ev = _simple_evaluator(
        {"A": [0, 1, 5], "B": [0, 1, 2], "C": [0, 1]},
        heredity=[("B", "C")],
    )
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    # C was dropped, so B is orphaned; repair must not drop B while role 5
    # still needs a random term.
    solution = np.array([5, 2, 0, 0, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert 5 in repaired[:3]
    assert 2 in repaired[:3] or 3 in repaired[:3]
    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None


def test_sa_repair_degrades_unsupported_special_role_to_allowed_role():
    ev = _simple_evaluator(
        {"A": [0, 1], "B": [0, 1]},
        force_include=["A"],
    )
    ev.allowed_roles["A"] = [1, 9]
    ev.allowed_roles["B"] = [0, 1]
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 2 + 1, max_iter=1)
    solution = np.array([9, 1, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert repaired[0] == 1
    assert 9 not in repaired[:2]
    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None


def test_sa_repair_activates_random_support_when_available():
    ev = _simple_evaluator(
        {"A": [0, 1], "B": [0, 1], "C": [0, 1]},
    )
    ev.allowed_roles["A"] = [0, 1, 9]
    ev.allowed_roles["B"] = [0, 1, 2]
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    solution = np.array([9, 0, 0, 0, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert repaired[0] == 9
    assert int(repaired[1]) == 2
    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None


def test_sa_generate_neighbor_respects_min_active_after_repair():
    ev = _simple_evaluator(
        {"A": [0, 1, 2], "B": [0, 1], "C": [0, 1]},
        heredity=[("A", "B")],
    )
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    solution = np.array([2, 1, 0, 0, 0, 0, 0], dtype=int)
    state = np.random.get_state()
    try:
        np.random.seed(5)
        for _ in range(20):
            neighbor = sa.generate_neighbor(
                solution, max_attempts=20, min_active=2
            )
            assert int(np.sum(neighbor[:3] != 0)) >= 2
            assert sa.is_feasible(neighbor)
            assert ev.build_spec(neighbor) is not None
        fallback = sa.generate_neighbor(
            solution, max_attempts=0, min_active=2
        )
        assert int(np.sum(fallback[:3] != 0)) >= 2
        assert sa.is_feasible(fallback)
        assert ev.build_spec(fallback) is not None
    finally:
        np.random.set_state(state)


def test_sa_initialize_valid_solution_enforces_min_active_under_bans():
    ev = _simple_evaluator(
        {"A": [0, 1], "B": [0, 1], "C": [0, 1]},
    )
    ev._banned_variables = {"B", "C"}
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)

    with pytest.raises(ValueError, match="at least 2 active"):
        sa.initialize_valid_solution(max_attempts=2, min_active=2)



def test_sa_repair_min_active_activates_required_parents():
    ev = _simple_evaluator(
        {"A": [0, 1, 2], "B": [0, 1], "C": [0, 1]},
        heredity=[("A", "B")],
    )
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    solution = np.array([1, 0, 1, 0, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy(), min_active=2)

    assert int(np.sum(repaired[:3] != 0)) >= 2
    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None

    ev2 = _simple_evaluator(
        {"A": [0, 1], "B": [0, 1]},
        heredity=[("A", "B")],
    )
    sa2 = AdvancedSimulatedAnnealing(ev2, dimension=2 * 2 + 1, max_iter=1)
    repaired2 = sa2.repair(
        np.array([1, 0, 0, 0, 0], dtype=int), min_active=1
    )
    assert int(np.sum(repaired2[:2] != 0)) >= 1
    assert sa2.is_feasible(repaired2)
    assert ev2.build_spec(repaired2) is not None


def test_sa_generate_neighbor_fallback_repairs_invalid_zero_solution():
    ev = _simple_evaluator(
        {"A": [0, 1], "B": [0, 1], "C": [0, 1]},
        heredity=[("A", "B")],
    )
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    solution = np.zeros(2 * 3 + 1, dtype=int)
    state = np.random.get_state()
    try:
        for seed in range(10):
            np.random.seed(seed)
            neighbor = sa.generate_neighbor(
                solution, max_attempts=0, min_active=2
            )
            assert int(np.sum(neighbor[:3] != 0)) >= 2
            assert sa.is_feasible(neighbor)
            assert ev.build_spec(neighbor) is not None
    finally:
        np.random.set_state(state)


def test_sa_repair_mutex_prefers_hard_protected_over_soft_support():
    ev = _simple_evaluator(
        {"A": [0, 3], "B": [3, 5]},
        force_include=["B"],
        mutex=[("A", "B")],
    )
    ev.allowed_roles["A"] = [0, 3]
    ev.allowed_roles["B"] = [3, 5]
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 2 + 1, max_iter=1)
    solution = np.array([3, 5, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert repaired[0] == 0 and repaired[1] != 0
    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None


def test_sa_repair_degrade_special_role_when_support_lineage_impossible():
    ev = _simple_evaluator(
        {"A": [0, 1, 5], "B": [0, 1, 2], "C": [0, 1]},
        heredity=[("B", "C")],
    )
    ev.allowed_roles["C"] = [0]
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    solution = np.array([5, 2, 0, 0, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None
    assert 5 not in repaired[:3]



def test_sa_repair_soft_heredity_mutex_cycle_resolves():
    ev = _simple_evaluator(
        {"B": [1, 5], "C": [0, 1, 3, 5], "D": [0, 3]},
        force_include=["B"],
        heredity=[("C", "D")],
        mutex=[("C", "D")],
    )
    ev.allowed_roles["B"] = [1, 5]
    ev.allowed_roles["C"] = [0, 1, 3, 5]
    ev.allowed_roles["D"] = [0, 3]
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    solution = np.array([5, 3, 3, 0, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None
    assert repaired[0] != 0
    assert not (repaired[1] != 0 and repaired[2] != 0)
    assert repaired[1] == 0 and repaired[2] != 0



def test_sa_repair_soft_heredity_blocked_by_hard_mutex_member():
    ev = _simple_evaluator(
        {"A": [0, 1, 2, 3, 5], "B": [0, 1, 2, 3, 5], "C": [2, 5]},
        force_include=["C"],
        heredity=[("A", "B")],
        mutex=[("B", "C")],
    )
    ev.allowed_roles["A"] = [0, 1, 2, 3, 5]
    ev.allowed_roles["B"] = [0, 1, 2, 3, 5]
    ev.allowed_roles["C"] = [2, 5]
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    solution = np.array([2, 0, 5, 0, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None
    assert repaired[0] == 0



def test_sa_repair_unrelated_hard_mutex_member_does_not_block_support():
    ev = _simple_evaluator(
        {"A": [1, 5], "B": [0, 1, 2, 3, 5], "C": [0, 1], "D": [5]},
        force_include=["D"],
        mutex=[("D", "C")],
    )
    ev.allowed_roles["A"] = [1, 5]
    ev.allowed_roles["B"] = [0, 1, 2, 3, 5]
    ev.allowed_roles["C"] = [0, 1]
    ev.allowed_roles["D"] = [5]
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 4 + 1, max_iter=1)
    solution = np.array([5, 5, 1, 5, 0, 0, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None
    assert repaired[3] == 5
    assert any(r in (2, 3, 4) for r in repaired[:4])



def test_sa_repair_mutex_prefers_mandatory_heredity_parent_over_support():
    ev = _simple_evaluator(
        {"B": [1, 2, 5], "C": [0, 1, 3, 5], "D": [0, 1, 2, 3, 5]},
        force_include=["B"],
        heredity=[("B", "D")],
        mutex=[("C", "D")],
    )
    ev.allowed_roles["B"] = [1, 2, 5]
    ev.allowed_roles["C"] = [0, 1, 3, 5]
    ev.allowed_roles["D"] = [0, 1, 2, 3, 5]
    sa = AdvancedSimulatedAnnealing(ev, dimension=2 * 3 + 1, max_iter=1)
    solution = np.array([5, 3, 2, 0, 0, 0, 0], dtype=int)

    repaired = sa.repair(solution.copy())

    assert sa.is_feasible(repaired)
    assert ev.build_spec(repaired) is not None
    assert repaired[0] != 0 and repaired[1] == 0 and repaired[2] != 0
