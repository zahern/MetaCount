"""Exact panel geometry, base rates and predictor integration."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from metacountregressor.sparse import (
    PanelGeometry,
    PanelVariantFactory,
    RiskPanel,
    RiskPredictor,
    VariantRunner,
)

from ._data import fixtures_df, future_fixture, posts


def test_swapped_post_bucket_shapes_cannot_both_pass():
    geometry = PanelGeometry(n_posts=3, n_buckets=4)
    accepted = []
    for shape in ((2, 3, 4), (2, 4, 3)):
        try:
            geometry.wrap(np.zeros(shape))
        except ValueError:
            pass
        else:
            accepted.append(shape)

    assert accepted == [(2, 3, 4)]
    assert geometry.n_panels == 12
    with pytest.raises(ValueError, match="risk_panel"):
        geometry.wrap(np.zeros((2, 4, 3)))
    with pytest.raises(ValueError, match="3-D"):
        geometry.wrap(np.zeros((2, 12)))


def test_panel_geometry_rejects_boolean_dimensions():
    with pytest.raises(ValueError, match="positive integer"):
        PanelGeometry(True, 4)
    with pytest.raises(ValueError, match="positive integer"):
        PanelGeometry(3, False)


def test_risk_panel_owns_its_values():
    source = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
    panel = RiskPanel(source, PanelGeometry(3, 4))

    source[0, 0, 0] = -1
    assert panel.values[0, 0, 0] == 0
    assert not panel.values.flags.writeable
    with pytest.raises(AttributeError):
        panel.values = np.zeros((2, 3, 4))


def test_wrap_revalidates_a_tampered_panel():
    panel = RiskPanel(np.zeros((2, 3, 4)), PanelGeometry(3, 4))
    object.__setattr__(panel, "_values", np.zeros((2, 3)))

    with pytest.raises(ValueError, match="3-D"):
        PanelGeometry(3, 4).wrap(panel)
    with pytest.raises(ValueError, match="3-D"):
        _ = panel.base_rates


def test_risk_panel_owns_base_rates_and_flatten_seam():
    values = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
    panel = RiskPanel(values, PanelGeometry(3, 4))

    assert panel.shape == (2, 3, 4)
    assert panel.base_rates.shape == (3, 4)
    assert np.allclose(panel.base_rates, values.mean(axis=0))

    flat = panel.flatten()
    assert flat.shape == (2, 12)
    assert np.array_equal(panel.unflatten(flat), values)
    with pytest.raises(ValueError, match="flattened"):
        panel.unflatten(np.zeros((2, 11)))


def test_risk_predictor_rejects_swapped_panel():
    predictor = RiskPredictor(posts_df=posts(3), n_buckets=4)

    with pytest.raises(ValueError, match="risk_panel"):
        predictor.fit(fixtures_df(), np.zeros((6, 4, 3)))

    predictor.fit(fixtures_df(), np.zeros((6, 3, 4)))
    prediction, _ = predictor.predict(fixtures_df().iloc[:1])
    assert prediction.shape == (1, 3, 4)


def test_predict_panel_returns_validated_panels():
    predictor = RiskPredictor(posts_df=posts(2), n_buckets=2)
    predictor.fit(fixtures_df(), np.zeros((6, 2, 2)))

    expected, expected_std = predictor.predict(future_fixture(), return_std=True)
    prediction, std = predictor.predict_panel(future_fixture(), return_std=True)
    assert isinstance(prediction, RiskPanel)
    assert isinstance(std, RiskPanel)
    assert prediction.shape == (1, 2, 2)
    assert std.shape == (1, 2, 2)
    assert np.allclose(prediction.values, expected)
    assert np.allclose(std.values, expected_std)


def test_risk_predictor_accepts_a_validated_risk_panel():
    predictor = RiskPredictor(posts_df=posts(2), n_buckets=2)
    panel = PanelGeometry(2, 2).wrap(np.zeros((6, 2, 2)))

    predictor.fit(fixtures_df(), panel)
    assert predictor.n_panels == 4
    prediction, _ = predictor.predict_panel(future_fixture())
    assert prediction.shape == (1, 2, 2)


def test_risk_panel_requires_a_declared_geometry():
    with pytest.raises(TypeError):
        RiskPanel(np.zeros((2, 3, 4)))
    with pytest.raises(TypeError, match="PanelGeometry"):
        RiskPanel(np.zeros((2, 4, 3)), None)


def test_pickled_panel_geometry_is_revalidated():
    geometry = pickle.loads(pickle.dumps(PanelGeometry(3, 4)))
    assert geometry == PanelGeometry(3, 4)

    corrupted = PanelGeometry.__new__(PanelGeometry)
    with pytest.raises(ValueError, match="positive integer"):
        corrupted.__setstate__({'n_posts': 0, 'n_buckets': 4})


def test_pickled_risk_panel_is_revalidated():
    values = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
    panel = RiskPanel(values, PanelGeometry(3, 4))

    restored = pickle.loads(pickle.dumps(panel))
    assert isinstance(restored, RiskPanel)
    assert restored.geometry == panel.geometry
    assert np.array_equal(restored.values, values)


def test_posterior_samples_use_the_panel_seam():
    predictor = RiskPredictor(posts_df=posts(2), n_buckets=2)
    predictor.fit(fixtures_df(), np.zeros((6, 2, 2)))

    samples = predictor.predict_posterior_samples(future_fixture(), n_samples=3)
    assert samples.shape == (1, 3, 2, 2)
    assert np.isfinite(samples).all()


def test_leave_one_out_uses_the_panel_seam():
    predictor = RiskPredictor(posts_df=posts(2), n_buckets=2)
    panel = np.zeros((6, 2, 2))
    panel[:, 0, 0] = 0.1
    panel[:, 0, 1] = 0.2
    panel[:, 1, 0] = 0.3
    panel[:, 1, 1] = 0.4

    result = predictor.leave_one_out_cv(fixtures_df(), panel)
    assert result["predictions"].shape == (6, 2, 2)
    assert result["pred_stds"].shape == (6, 2, 2)
    assert np.isfinite(result["predictions"]).all()


def test_panel_runner_accepts_a_raw_panel_and_delegates():
    predictor = RiskPredictor(posts_df=posts(2), n_buckets=2)
    report = VariantRunner().panel_leave_one_out(
        RiskPredictor,
        {
            "posts_df": predictor.posts_df,
            "n_buckets": predictor.n_buckets,
            "fixture_types": predictor.fixture_types,
            "sparsity_prior": predictor.sparsity_prior,
            "verbose": False,
        },
        fixtures_df(),
        np.zeros((6, 2, 2)),
    )
    assert report["predictions"].shape == (6, 2, 2)
    assert len(report["per_fixture"]) == 6


def test_panel_sweep_and_path_delegate_to_the_runner():
    predictor = RiskPredictor(posts_df=posts(2), n_buckets=2)
    panel = np.zeros((6, 2, 2))
    predictor.fit(fixtures_df(), panel)

    sweep = predictor.hyperparameter_sweep(
        fixtures_df(), panel, param_grid={"a0": [1e-2]}, n_jobs=1
    )
    assert len(sweep) == 1
    assert sweep[0]["params"]["a0"] == 1e-2

    path = predictor.sparsity_path(
        fixtures_df(), panel, alpha_grid=np.array([1e-2, 1e-3])
    )
    assert [entry["alpha_scale"] for entry in path] == [1e-2, 1e-3]


def _deprecated_panel_factory(n_jobs: int = 2) -> PanelVariantFactory:
    with pytest.warns(DeprecationWarning):
        return PanelVariantFactory(n_jobs=n_jobs, seed=4)


SENTINEL_PREDICTOR = object()
SENTINEL_KWARGS = {"n_buckets": 2}
SENTINEL_FIXTURES = object()
SENTINEL_PANEL = object()

PANEL_FORWARD_CASES = [
    (
        "panel_leave_one_out_variants",
        "panel_leave_one_out_variants",
        (
            SENTINEL_PREDICTOR,
            SENTINEL_KWARGS,
            SENTINEL_FIXTURES,
            SENTINEL_PANEL,
        ),
        {},
        2,
    ),
    (
        "panel_leave_one_out",
        "panel_leave_one_out",
        (
            SENTINEL_PREDICTOR,
            SENTINEL_KWARGS,
            SENTINEL_FIXTURES,
            SENTINEL_PANEL,
        ),
        {},
        2,
    ),
    (
        "hyperparameter_sweep",
        "panel_hyperparameter_sweep",
        (SENTINEL_PREDICTOR, SENTINEL_FIXTURES, SENTINEL_PANEL),
        {"param_grid": None},
        2,
    ),
    (
        "random_feature_sweep",
        "panel_random_feature_sweep",
        (SENTINEL_PREDICTOR, SENTINEL_FIXTURES, SENTINEL_PANEL),
        {"n_perturbations": 20, "noise_scale": 0.1},
        2,
    ),
    # A path is a warm-start chain, so the adapter has to run it sequentially.
    (
        "sparsity_path",
        "panel_sparsity_path",
        (SENTINEL_PREDICTOR, SENTINEL_FIXTURES, SENTINEL_PANEL),
        {"alpha_grid": None},
        1,
    ),
]


@pytest.mark.parametrize(
    "method_name, runner_name, args, kwargs, expected_jobs",
    PANEL_FORWARD_CASES,
)
def test_deprecated_panel_factory_forwards_each_method(
    monkeypatch, method_name, runner_name, args, kwargs, expected_jobs
):
    calls = []

    def recorder(self, *call_args, **call_kwargs):
        calls.append((self.n_jobs, call_args, call_kwargs))
        return "sentinel"

    monkeypatch.setattr(VariantRunner, runner_name, recorder)
    factory = _deprecated_panel_factory()

    assert getattr(factory, method_name)(*args, **kwargs) == "sentinel"
    assert len(calls) == 1
    n_jobs, call_args, call_kwargs = calls[0]
    assert n_jobs == expected_jobs
    assert call_args == args
    assert call_kwargs == kwargs


def test_deprecated_panel_factory_keeps_its_path_behavior():
    predictor = RiskPredictor(posts_df=posts(1), n_buckets=1)
    panel = np.zeros((6, 1, 1))
    predictor.fit(fixtures_df(), panel)
    factory = _deprecated_panel_factory()

    path = factory.sparsity_path(predictor, fixtures_df(), panel)
    assert [entry["alpha_scale"] for entry in path] == list(
        np.logspace(-6, 1, 20)
    )


def test_deprecated_panel_factory_runs_every_method_on_real_data():
    predictor = RiskPredictor(posts_df=posts(1), n_buckets=1)
    panel = np.zeros((6, 1, 1))
    predictor.fit(fixtures_df(), panel)
    factory = _deprecated_panel_factory(n_jobs=1)
    kwargs = {
        "posts_df": predictor.posts_df,
        "n_buckets": predictor.n_buckets,
        "fixture_types": predictor.fixture_types,
        "sparsity_prior": predictor.sparsity_prior,
        "verbose": False,
    }

    variants = factory.panel_leave_one_out_variants(
        RiskPredictor, kwargs, fixtures_df(), panel
    )
    assert len(variants) == 6
    report = factory.panel_leave_one_out(
        RiskPredictor, kwargs, fixtures_df(), panel
    )
    assert report["predictions"].shape == (6, 1, 1)

    sweep = factory.hyperparameter_sweep(
        predictor, fixtures_df(), panel, param_grid={"a0": [1e-2]}
    )
    assert sweep[0]["params"]["a0"] == 1e-2

    perturbed = factory.random_feature_sweep(
        predictor, fixtures_df(), panel, n_perturbations=2
    )
    assert all("feature_stability" in entry for entry in perturbed)

    path = factory.sparsity_path(
        predictor, fixtures_df(), panel, alpha_grid=np.array([1e-2])
    )
    assert [entry["alpha_scale"] for entry in path] == [1e-2]


def test_deprecated_panel_factory_reuses_its_seed():
    predictor = RiskPredictor(posts_df=posts(1), n_buckets=1)
    panel = np.zeros((6, 1, 1))
    predictor.fit(fixtures_df(), panel)
    factory = _deprecated_panel_factory(n_jobs=1)

    first = factory.random_feature_sweep(
        predictor, fixtures_df(), panel, n_perturbations=2
    )
    second = factory.random_feature_sweep(
        predictor, fixtures_df(), panel, n_perturbations=2
    )
    assert [entry["seed"] for entry in first] == [
        entry["seed"] for entry in second
    ]


def test_predictor_never_constructs_the_deprecated_factories(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("VariantRunner must own panel plans")

    monkeypatch.setattr(PanelVariantFactory, "__init__", forbidden)

    predictor = RiskPredictor(posts_df=posts(1), n_buckets=1)
    panel = np.zeros((6, 1, 1))
    predictor.fit(fixtures_df(), panel)

    predictor.leave_one_out_cv(fixtures_df(), panel)
    predictor.sparsity_path(
        fixtures_df(), panel, alpha_grid=np.array([1e-2])
    )
