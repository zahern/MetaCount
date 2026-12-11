"""Variant runner, warm-start handoff, bootstrap feature map and solver paths."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from metacountregressor.sparse import (
    BootstrapEnsemble,
    PanelVariantFactory,
    SparseBayesianRegressor,
    SparseSolver,
    SparseVariantFactory,
    Variant,
    VariantOutput,
    VariantRunner,
    quick_sparsity_path,
)


def _fitted_source() -> SparseBayesianRegressor:
    source = SparseBayesianRegressor(n_features=4)
    source.m = np.arange(1.0, 5.0)
    source.S = np.eye(4) * 2.0
    source.a = np.arange(1.0, 5.0)
    source.b = np.arange(2.0, 6.0)
    source.c = 3.0
    source.d = 4.0
    source.fitted_ = True
    return source


def test_warm_start_maps_feature_subset():
    source = _fitted_source()
    target = SparseBayesianRegressor(n_features=2)
    target.warm_start_from(source, feature_indices=np.array([1, 3]))

    assert np.array_equal(target.m, source.m[[1, 3]])
    assert np.array_equal(target.S, source.S[np.ix_([1, 3], [1, 3])])
    assert np.array_equal(target.a, source.a[[1, 3]])
    assert np.array_equal(target.b, source.b[[1, 3]])
    assert target.c == source.c
    assert target.d == source.d
    assert target.fitted_

    scalar = _fitted_source()
    scalar.a = 5.0
    scalar.b = 6.0
    scalar_target = SparseBayesianRegressor(n_features=2)
    scalar_target.warm_start_from(scalar, feature_indices=np.array([0, 2]))
    assert np.array_equal(scalar_target.a, [5.0, 5.0])
    assert np.array_equal(scalar_target.b, [6.0, 6.0])

    with pytest.raises(ValueError, match="fitted"):
        SparseBayesianRegressor(n_features=4).warm_start_from(
            SparseBayesianRegressor(n_features=4)
        )
    with pytest.raises(ValueError, match="feature count"):
        SparseBayesianRegressor(n_features=3).warm_start_from(source)
    with pytest.raises(ValueError, match="feature_indices"):
        SparseBayesianRegressor(n_features=2).warm_start_from(
            source, feature_indices=np.array([0])
        )
    with pytest.raises(ValueError, match="unique"):
        SparseBayesianRegressor(n_features=2).warm_start_from(
            source, feature_indices=np.array([0, 0])
        )
    with pytest.raises(ValueError, match="outside"):
        SparseBayesianRegressor(n_features=2).warm_start_from(
            source, feature_indices=np.array([0, 9])
        )


def test_bootstrap_keeps_feature_map_and_uses_warm_start(monkeypatch):
    X = np.arange(1.0, 25.0).reshape(6, 4) / 10.0
    y = np.linspace(0.0, 1.0, 6)
    source = _fitted_source()

    calls = []
    fit_calls = []
    original = SparseBayesianRegressor.warm_start_from
    original_fit = SparseBayesianRegressor.fit

    def spy(self, other, feature_indices=None):
        calls.append(
            None if feature_indices is None else np.array(feature_indices, copy=True)
        )
        return original(self, other, feature_indices)

    def fit_spy(self, X, y, warm_start=True, max_iter=None):
        fit_calls.append(warm_start)
        return original_fit(self, X, y, warm_start=warm_start, max_iter=max_iter)

    monkeypatch.setattr(SparseBayesianRegressor, "warm_start_from", spy)
    monkeypatch.setattr(SparseBayesianRegressor, "fit", fit_spy)
    solver = SparseSolver(
        base_config={"max_iter": 2, "tol": 1e-5}, n_features=4
    )
    models = solver.bootstrap_ensemble(
        X,
        y,
        n_bootstrap=2,
        feature_frac=0.5,
        n_jobs=1,
        base_warm_start=source,
        seed=4,
    )

    assert isinstance(models, BootstrapEnsemble)
    assert isinstance(models, list)
    assert len(models) == 2
    assert len(models.feature_indices) == 2
    assert len(models.sample_indices) == 2
    assert len(calls) == 2
    assert fit_calls == [True, True]
    for model, requested, ensemble_map, sample_map in zip(
        models, calls, models.feature_indices, models.sample_indices
    ):
        assert requested is not None
        assert np.array_equal(ensemble_map, requested)
        assert len(ensemble_map) == 2
        assert len(sample_map) == 4
        assert model.m.shape == (2,)


def test_bootstrap_full_feature_and_parallel_map():
    X = np.arange(1.0, 25.0).reshape(6, 4) / 10.0
    y = np.linspace(0.0, 1.0, 6)
    source = _fitted_source()
    solver = SparseSolver(
        base_config={"max_iter": 2, "tol": 1e-5}, n_features=4
    )

    full = solver.bootstrap_ensemble(
        X,
        y,
        n_bootstrap=1,
        feature_frac=1.0,
        base_warm_start=source,
        seed=2,
    )
    assert np.array_equal(full.feature_indices[0], np.arange(4))

    parallel = solver.bootstrap_ensemble(
        X,
        y,
        n_bootstrap=2,
        feature_frac=0.5,
        n_jobs=2,
        base_warm_start=source,
        seed=2,
    )
    assert len(parallel.feature_indices) == 2
    for features, samples in zip(
        parallel.feature_indices, parallel.sample_indices
    ):
        assert len(features) == 2
        assert len(samples) == 4

    restored = pickle.loads(pickle.dumps(full))
    assert isinstance(restored, BootstrapEnsemble)
    assert np.array_equal(restored.feature_indices[0], np.arange(4))

    copied = full.copy()
    assert isinstance(copied, BootstrapEnsemble)
    assert np.array_equal(copied.feature_indices[0], np.arange(4))


def test_sparsity_path_warm_starts_every_step(monkeypatch):
    X = np.arange(1.0, 19.0).reshape(6, 3) / 10.0
    y = np.linspace(0.0, 1.0, 6)
    calls = []
    original = SparseBayesianRegressor.warm_start_from

    def spy(self, other, feature_indices=None):
        calls.append(feature_indices)
        return original(self, other, feature_indices)

    monkeypatch.setattr(SparseBayesianRegressor, "warm_start_from", spy)
    path = quick_sparsity_path(
        X,
        y,
        alpha_grid=np.array([1e-2, 1e-3, 1e-4]),
        base_config={"max_iter": 2, "tol": 1e-5},
    )
    assert len(path) == 3
    assert calls == [None, None]


def test_posterior_sampling_accepts_a_local_rng():
    source = _fitted_source()
    first = source.sample_posterior(3, rng=np.random.default_rng(0))
    second = source.sample_posterior(3, rng=np.random.default_rng(0))
    assert np.array_equal(first, second)


def test_variant_runner_owns_policy_and_keeps_legacy_export():
    from metacountregressor.sparse.sparse_solver import BootstrapEnsemble as LegacyBootstrapEnsemble

    assert LegacyBootstrapEnsemble is BootstrapEnsemble
    assert hasattr(VariantRunner, "sweep")
    assert hasattr(VariantRunner, "panel_leave_one_out")
    assert not hasattr(SparseSolver, "_variant_factory")

    variants = VariantRunner().grid_variants(
        {"max_iter": 2, "tol": 1e-5},
        3,
        np.zeros((2, 3)),
        np.zeros(2),
        {"a0": [1e-2]},
    )
    assert [variant.name for variant in variants] == ["grid-0"]


def test_solver_runner_reads_current_configuration():
    X = np.arange(1.0, 19.0).reshape(6, 3) / 10.0
    y = np.linspace(0.0, 1.0, 6)
    solver = SparseSolver(
        base_config={"max_iter": 2, "tol": 1e-5}, n_features=3
    )

    solver.base_config["max_iter"] = 1
    model = solver.solve_one(X, y)
    assert model.max_iter == 1

    solver.n_features = 4
    wider = np.column_stack([X, np.ones(6)])
    model = solver.solve_one(wider, y)
    assert model.n_features == 4


def test_variant_runner_chains_and_uses_local_rng():
    def next_value(previous, rng):
        value = 1 if previous is None else previous + 1
        return VariantOutput(value, value)

    variants = [
        Variant(name=f"step-{index}", run=next_value, chain=True)
        for index in range(3)
    ]
    assert VariantRunner(seed=0).run(variants) == [1, 2, 3]

    def draw(previous, rng):
        return VariantOutput(rng.random())

    np.random.seed(1234)
    expected_global = np.random.random()
    np.random.seed(1234)

    first = VariantRunner(seed=7).run([Variant("draw-a", draw)])
    second = VariantRunner(seed=7).run([Variant("draw-b", draw)])
    assert np.array_equal(first, second)
    assert np.random.random() == expected_global


def test_perturbation_reports_the_actual_local_seed():
    X = np.arange(1.0, 19.0).reshape(6, 3) / 10.0
    y = np.linspace(0.0, 1.0, 6)
    solver = SparseSolver(
        base_config={"max_iter": 2, "tol": 1e-5}, n_features=3
    )

    first = solver.random_feature_perturbation(
        X, y, n_perturbations=2, seed=3
    )
    second = solver.random_feature_perturbation(
        X, y, n_perturbations=2, seed=3
    )
    first_seeds = [result["seed"] for result in first]
    second_seeds = [result["seed"] for result in second]

    assert first_seeds == second_seeds
    assert first_seeds != [0, 1]
    assert len(set(first_seeds)) == 2
    assert all(isinstance(seed, int) for seed in first_seeds)


def test_variant_runner_parallel_matches_sequential():
    def draw(previous, rng):
        return VariantOutput(int(rng.integers(0, 10_000)))

    variants = [
        Variant(name=f"draw-{index}", run=draw) for index in range(4)
    ]
    sequential = VariantRunner(n_jobs=1, seed=11).run(variants)
    parallel = VariantRunner(n_jobs=2, seed=11).run(variants)
    assert sequential == parallel


def test_sweep_path_and_loo_share_the_variant_runner():
    X = np.arange(1.0, 19.0).reshape(6, 3) / 10.0
    y = np.linspace(0.0, 1.0, 6)
    base_config = {"max_iter": 2, "tol": 1e-5}

    path = quick_sparsity_path(
        X, y, alpha_grid=np.array([1e-2, 1e-3]), base_config=base_config
    )
    assert [entry["alpha_scale"] for entry in path] == [1e-2, 1e-3]
    assert all("n_active" in entry for entry in path)

    solver = SparseSolver(base_config=base_config, n_features=3)
    fitted = solver.solve_one(X, y, seed=3)
    assert fitted.fitted_
    sweep = solver.sweep_hyperparameters(
        X, y, param_grid={"a0": [1e-2, 1e-3]}, n_jobs=1
    )
    assert len(sweep) == 2
    assert [entry["params"]["a0"] for entry in sweep] == [1e-2, 1e-3]

    loo = solver.leave_one_out_cv(X, y)
    assert loo["predictions"].shape == (6,)
    assert np.isfinite(loo["predictions"]).all()


def test_deprecated_factories_are_exported_everywhere():
    import metacountregressor
    from metacountregressor.sparse.risk_predictor import (
        PanelVariantFactory as LegacyPanelVariantFactory,
    )
    from metacountregressor.sparse.sparse_solver import (
        SparseVariantFactory as LegacySparseVariantFactory,
    )
    from metacountregressor.sparse.variants import PanelVariantFactory, SparseVariantFactory

    import metacountregressor.sparse as sparse_package

    assert metacountregressor.SparseVariantFactory is SparseVariantFactory
    assert metacountregressor.PanelVariantFactory is PanelVariantFactory
    assert sparse_package.SparseVariantFactory is SparseVariantFactory
    assert sparse_package.PanelVariantFactory is PanelVariantFactory
    assert LegacySparseVariantFactory is SparseVariantFactory
    assert LegacyPanelVariantFactory is PanelVariantFactory


def _deprecated_sparse_factory(n_jobs: int = 2) -> SparseVariantFactory:
    with pytest.warns(DeprecationWarning):
        return SparseVariantFactory(
            {"max_iter": 2, "tol": 1e-5}, 3, n_jobs=n_jobs, seed=5
        )


_SENTINEL_X = object()
_SENTINEL_Y = object()
_SENTINEL_GRID = object()

SPARSE_FORWARD_CASES = [
    (
        "grid_variants",
        (_SENTINEL_X, _SENTINEL_Y, _SENTINEL_GRID),
        {"base_warm_start": None},
        2,
    ),
    (
        "sweep",
        (_SENTINEL_X, _SENTINEL_Y, _SENTINEL_GRID),
        {"base_warm_start": None},
        2,
    ),
    (
        "bootstrap_variants",
        (_SENTINEL_X, _SENTINEL_Y),
        {
            "n_bootstrap": 50,
            "sample_frac": 0.8,
            "feature_frac": 1.0,
            "base_warm_start": None,
        },
        2,
    ),
    (
        "bootstrap",
        (_SENTINEL_X, _SENTINEL_Y),
        {
            "n_bootstrap": 50,
            "sample_frac": 0.8,
            "feature_frac": 1.0,
            "base_warm_start": None,
        },
        2,
    ),
    (
        "perturbation_variants",
        (_SENTINEL_X, _SENTINEL_Y),
        {"n_perturbations": 20, "noise_scale": 0.1, "base_model": None},
        2,
    ),
    (
        "perturbation",
        (_SENTINEL_X, _SENTINEL_Y),
        {"n_perturbations": 20, "noise_scale": 0.1, "base_model": None},
        2,
    ),
    ("leave_one_out_variants", (_SENTINEL_X, _SENTINEL_Y), {}, 2),
    ("leave_one_out", (_SENTINEL_X, _SENTINEL_Y), {}, 2),
    (
        "path_variants",
        (_SENTINEL_X, _SENTINEL_Y),
        {"alpha_grid": None},
        2,
    ),
    # A path is a warm-start chain, so the failure it must expose is the
    # owner's: the adapter has to run it sequentially even at n_jobs=2.
    ("path", (_SENTINEL_X, _SENTINEL_Y), {"alpha_grid": None}, 1),
]


@pytest.mark.parametrize(
    "method_name, args, kwargs, expected_jobs", SPARSE_FORWARD_CASES
)
def test_deprecated_sparse_factory_forwards_each_method(
    monkeypatch, method_name, args, kwargs, expected_jobs
):
    calls = []

    def recorder(self, config, n_features, *call_args, **call_kwargs):
        calls.append((self.n_jobs, config, n_features, call_args, call_kwargs))
        return "sentinel"

    monkeypatch.setattr(VariantRunner, method_name, recorder)
    factory = _deprecated_sparse_factory()

    assert getattr(factory, method_name)(*args, **kwargs) == "sentinel"
    assert len(calls) == 1
    n_jobs, config, n_features, call_args, call_kwargs = calls[0]
    assert n_jobs == expected_jobs
    assert config == {"max_iter": 2, "tol": 1e-5}
    assert n_features == 3
    assert call_args == args
    assert call_kwargs == kwargs


def test_deprecated_factories_reject_zero_jobs():
    with pytest.raises(ValueError, match="n_jobs"):
        SparseVariantFactory({"max_iter": 2}, 3, n_jobs=0)
    with pytest.raises(ValueError, match="n_jobs"):
        PanelVariantFactory(n_jobs=0)


def test_deprecated_sparse_factory_keeps_its_path_and_seed_behavior():
    X = np.arange(1.0, 19.0).reshape(6, 3) / 10.0
    y = np.linspace(0.0, 1.0, 6)
    factory = _deprecated_sparse_factory(n_jobs=1)

    path = factory.path(X, y)
    assert [entry["alpha_scale"] for entry in path] == list(
        np.logspace(-6, 2, 20)
    )
    assert all("n_active" in entry for entry in path)

    first = factory.bootstrap(X, y, n_bootstrap=2, feature_frac=0.5)
    second = factory.bootstrap(X, y, n_bootstrap=2, feature_frac=0.5)
    for left, right in zip(first.feature_indices, second.feature_indices):
        assert np.array_equal(left, right)
    for left, right in zip(first.sample_indices, second.sample_indices):
        assert np.array_equal(left, right)


def test_deprecated_sparse_factory_runs_every_method_on_real_data():
    X = np.arange(1.0, 19.0).reshape(6, 3) / 10.0
    y = np.linspace(0.0, 1.0, 6)
    factory = _deprecated_sparse_factory(n_jobs=1)

    grid = factory.grid_variants(X, y, {"a0": [1e-2]})
    assert [variant.name for variant in grid] == ["grid-0"]
    sweep = factory.sweep(X, y, {"a0": [1e-2]})
    assert sweep[0]["params"] == {"a0": 1e-2}

    assert len(factory.bootstrap_variants(X, y, n_bootstrap=2)) == 2
    models = factory.bootstrap(X, y, n_bootstrap=2)
    assert len(models) == 2 and len(models.feature_indices) == 2

    assert len(factory.perturbation_variants(X, y, n_perturbations=2)) == 2
    perturbed = factory.perturbation(X, y, n_perturbations=2)
    assert all("feature_stability" in entry for entry in perturbed)

    assert len(factory.leave_one_out_variants(X, y)) == 6
    loo = factory.leave_one_out(X, y)
    assert loo["predictions"].shape == (6,)

    alphas = np.array([1e-2])
    assert len(factory.path_variants(X, y, alpha_grid=alphas)) == 1
    path = factory.path(X, y, alpha_grid=np.array([1e-2, 1e-3]))
    assert [entry["alpha_scale"] for entry in path] == [1e-2, 1e-3]


def test_solvers_never_construct_the_deprecated_factories(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("VariantRunner must own plan construction")

    monkeypatch.setattr(SparseVariantFactory, "__init__", forbidden)
    monkeypatch.setattr(PanelVariantFactory, "__init__", forbidden)

    X = np.arange(1.0, 19.0).reshape(6, 3) / 10.0
    y = np.linspace(0.0, 1.0, 6)
    solver = SparseSolver({"max_iter": 2, "tol": 1e-5}, 3)

    assert len(solver.sweep_hyperparameters(X, y, {"a0": [1e-2]})) == 1
    assert len(solver.bootstrap_ensemble(X, y, n_bootstrap=1)) == 1
    solver.leave_one_out_cv(X, y)
