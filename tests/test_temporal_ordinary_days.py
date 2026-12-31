"""Days without a game, segment-specific game effects, shares and the stepwise search.

All panels are synthetic with known effects.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from metacountregressor.temporal_families import (
    TemporalDesignConfig, TemporalModelHistory, TemporalSpec, build_temporal_design, export_segment_bin_predictions, fit_temporal_model,
    fit_temporal_search)
from metacountregressor.temporal_segments import _laplace, _Segments, fit_segment_model, segment_log_mean, segment_posteriors
from metacountregressor.temporal_shares import fit_share, share_interval, share_log_pmf

CFG = TemporalDesignConfig(day_col="day")
PHASES = TemporalSpec("fourier", order=1, calendar="none", event="phases")
CLOCK = (.5, .3)                                                    # sine and cosine of the ordinary day
GAME = {"pre_game": .4, "in_game": -.5, "post_game": .8}


def panel(days=24, segments=6, game=GAME, spread=0., seed=0, step=1., family="poisson", exposure=False):
    """Every other day has a game, kicking off at 14:00 or 19:00."""
    rng = np.random.default_rng(seed)
    f = pd.DataFrame([(d, s, h) for d in range(days) for s in range(segments) for h in np.arange(10, 24, step)], columns=["day", "segment_id", "hour_of_day"])
    f["weekday"] = f.day % 7
    has = (f.day % 2 == 0).to_numpy()
    kick = np.where(f.day % 4 == 0, 14., 19.)
    f["relative_hour"] = np.where(has, f.hour_of_day - kick, np.nan)
    f["fixture_id"] = np.where(has, f.day.astype(float), np.nan)
    f["bin"] = f.hour_of_day
    r = f.relative_hour.to_numpy()
    phase = {"pre_game": r < 0, "in_game": (r >= 0) & (r < 2), "post_game": r >= 2}
    own = rng.normal(0, spread, segments) if spread else np.zeros(segments)
    angle = 2 * np.pi * f.hour_of_day / 24
    f["ordinary"] = 1. + CLOCK[0] * np.sin(angle) + CLOCK[1] * np.cos(angle)
    f["effect"] = sum(game[k] * v for k, v in phase.items()) + own[f.segment_id] * phase["post_game"]
    f["y"] = rng.poisson(np.exp(f.ordinary + f.effect))
    return f, own


# ---------------------------------------------------------------- design
def test_no_game_is_the_reference_and_has_no_event_effect():
    f, _ = panel(4, 1)
    for event in ("phases", "relative_linear", "piecewise"):
        d = build_temporal_design(f, TemporalSpec("none", calendar="none", event=event))
        assert d.references["phase_reference"] == "no_game" and d.baseline.ordinary_days
        assert (d.features[f.relative_hour.isna().to_numpy()] == 0).all().all()
        assert (d.features[f.relative_hour.notna().to_numpy()] != 0).any(axis=1).all()


def test_clock_and_game_parts_are_separate():
    f = pd.DataFrame(dict(hour_of_day=[19., 19., 16., 19.], weekday=4, relative_hour=[0., 3., 0., np.nan]))
    x = build_temporal_design(f, PHASES, check_rank=False, drop_constant=False).features
    clock, game = ["clock_sin_1", "clock_cos_1"], ["pre_game", "in_game", "post_game"]
    assert np.allclose(x.loc[0, clock], x.loc[1, clock]) and np.allclose(x.loc[0, clock], x.loc[3, clock])
    assert not np.allclose(x.loc[0, game], x.loc[1, game])
    assert np.allclose(x.loc[0, game], x.loc[2, game]) and not np.allclose(x.loc[0, clock], x.loc[2, clock])


def test_event_column_window_and_bad_input():
    f = pd.DataFrame(dict(hour_of_day=[9., 13., 15., 15.], weekday=1, relative_hour=[-5., -1., 1., 0.], game=[1, 1, 1, 0]))
    spec = TemporalSpec("none", calendar="none", event="phases")
    x = build_temporal_design(f, spec, TemporalDesignConfig(event_col="game", event_window=(-2, 4)), check_rank=False, drop_constant=False).features
    assert x.to_numpy().tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]]
    with pytest.raises(ValueError, match="marks as a game"):
        build_temporal_design(f.assign(relative_hour=np.nan), spec, TemporalDesignConfig(event_col="game"))
    with pytest.raises(ValueError, match="non-finite"):
        build_temporal_design(f.assign(relative_hour=np.inf), spec)
    with pytest.raises(ValueError, match="first < last"):
        TemporalDesignConfig(event_window=(3, 1))
    with pytest.raises(ValueError, match="segment_event"):
        TemporalSpec(event="none", heterogeneity="segment_event")


def test_game_only_data_keep_their_design_and_hashes():
    f, _ = panel(4, 1)
    f = f[f.relative_hour.notna()]
    d = build_temporal_design(f, TemporalSpec("none", calendar="none", event="phases"))
    assert d.columns == ["pre_game", "post_game"] and d.references["phase_reference"] == "in_game"
    assert "ordinary_days" not in d.baseline.to_dict()
    assert set(TemporalDesignConfig().to_dict()) == {"hour_col", "weekday_col", "relative_hour_col", "distance_col", "lanes_col", "road_class_col",
                                                     "speed_limit_col", "post_start_hour"}


# ---------------------------------------------------------------- counts
@pytest.fixture(scope="module")
def fitted():
    f, _ = panel(40, 6)
    return f, fit_temporal_model(f, "y", PHASES, design_config=CFG)


def test_effects_are_recovered(fitted):
    _, m = fitted
    b = dict(zip(m.model_spec.fixed_names, m.params))
    for name, value in GAME.items():
        assert b[name] == pytest.approx(value, abs=.12)
    assert b["clock_sin_1"] == pytest.approx(CLOCK[0], abs=.12) and b["clock_cos_1"] == pytest.approx(CLOCK[1], abs=.12)


def test_a_day_without_a_game_gets_the_ordinary_day(fitted):
    f, m = fitted
    parts, none = m.predict_components(f), f.relative_hour.isna().to_numpy()
    assert np.array_equal(parts.predicted[none], parts.ordinary_day[none])
    assert (parts.game_extra[none] == 0).all() and (parts.game_multiplier[none] == 1).all()
    assert np.allclose(parts.ordinary_day + parts.game_extra, parts.predicted)
    # the ordinary part of a game day equals the prediction at the same clock time on a day without a game
    by_hour = parts.ordinary_day.groupby(f.hour_of_day)
    assert (by_hour.max() - by_hour.min()).max() < 1e-9
    assert parts.game_multiplier[f.relative_hour >= 2].mean() == pytest.approx(np.exp(.8), rel=.12)


def test_average_ordinary_day_is_the_mean_daily_total(fitted):
    f, m = fitted
    day = m.average_ordinary_day(f)
    assert list(day.segment_id) == list(range(6)) and (day.n_days == 40).all()
    none = f[f.relative_hour.isna()]
    assert day.predicted_per_day.sum() == pytest.approx(none.groupby("day").y.sum().mean(), rel=.05)
    assert day.predicted_per_day.sum() == pytest.approx(m.average_ordinary_day(f, by=()).predicted_per_day[0])
    assert m.average_ordinary_day(f[f.day == 0]).predicted_per_day.to_numpy() == pytest.approx(m.average_ordinary_day(f[f.day == 1]).predicted_per_day.to_numpy())


def test_a_model_without_ordinary_days_refuses_them():
    f, _ = panel(8, 3)
    m = fit_temporal_model(f[f.relative_hour.notna()], "y", TemporalSpec("none", calendar="none", event="phases"))
    with pytest.raises(ValueError, match="fitted on game days only"):
        m.predict(f)


# ---------------------------------------------------------------- segment-specific game effects
def test_segment_posterior_matches_quadrature():
    rng = np.random.default_rng(1)
    y, eta, Z = rng.poisson(3, 12), np.full(12, 1.), np.ones((12, 1))
    grid = np.linspace(-4, 4, 40001)
    for family, alpha in (("poisson", 0.), ("nb", .4), ("nb1", .7)):
        mu = np.exp(eta[0] + grid)[:, None]
        ll = {"poisson": lambda: stats.poisson.logpmf(y, mu), "nb": lambda: stats.nbinom.logpmf(y, 1 / alpha, 1 / (1 + alpha * mu)),
              "nb1": lambda: stats.nbinom.logpmf(y, mu / alpha, 1 / (1 + alpha))}[family]().sum(1)
        w = np.exp(ll - ll.max()) * stats.norm.pdf(grid, 0, .5)
        w /= w.sum()
        b, V = segment_posteriors(y, eta, Z, ["a"] * 12, [.5], family, alpha)["a"]
        assert b[0] == pytest.approx(grid[w.argmax()], abs=1e-3)
        assert V[0, 0] == pytest.approx(w @ (grid - w @ grid) ** 2, rel=.08)
        assert segment_log_mean([[1.]], ["a"], {"a": (b, V)}, [.5])[0] == pytest.approx(np.log(w @ np.exp(grid)), abs=.02)
    assert segment_log_mean([[1.]], ["new"], {}, [.5])[0] == pytest.approx(.125)


@pytest.mark.parametrize("family", ["poisson", "nb", "nb1"])
def test_segment_likelihood_matches_quadrature_and_its_gradient(family):
    rng = np.random.default_rng(0)
    s = np.repeat(np.arange(15), 20)
    x, z = rng.normal(size=300), rng.integers(0, 2, 300) * 1.
    mu = np.exp(.5 + .4 * x + (.3 + rng.normal(0, .6, 15)[s]) * z)
    y, X, zero = rng.negative_binomial(1 / .3, 1 / (1 + .3 * mu)), np.column_stack([np.ones(300), x]), np.zeros(300)
    fit = fit_segment_model(y, zero, X, z[:, None], s, family)
    t = fit["params"]
    sd, alpha = np.exp(t[3]), np.exp(t[-1])
    grid = np.linspace(-6 * sd, 6 * sd, 2001)
    m = np.exp(X @ t[:2] + z * t[2] + z * grid[:, None])
    ll = {"poisson": lambda: stats.poisson.logpmf(y, m), "nb": lambda: stats.nbinom.logpmf(y, 1 / alpha, 1 / (1 + alpha * m)),
          "nb1": lambda: stats.nbinom.logpmf(y, m / alpha, 1 / (1 + alpha))}[family]()
    by = np.array([ll[:, s == k].sum(1) for k in range(15)]).T
    top = by.max(0)
    exact = (top + np.log((np.exp(by - top) * stats.norm.pdf(grid, 0, sd)[:, None]).sum(0) * (grid[1] - grid[0]))).sum()
    assert fit["loglik"] == pytest.approx(exact, abs=.1)
    F, seg, at = np.column_stack([X, z]), _Segments(z[:, None], s), t + .05
    slope = [(_laplace(at + e, y, zero, F, seg, family, {})[0] - _laplace(at - e, y, zero, F, seg, family, {})[0]) / 2e-5 for e in np.eye(len(t)) * 1e-5]
    assert _laplace(at, y, zero, F, seg, family, {})[1] == pytest.approx(slope, abs=1e-3)


def test_segment_event_recovers_each_segments_game_effect():
    f, own = panel(30, 12, spread=.6, seed=3)
    spec = TemporalSpec("fourier", order=1, calendar="none", event="phases", heterogeneity="segment_event")
    m = fit_temporal_model(f, "y", spec, design_config=CFG)
    assert set(m.model_spec.grouped_names) == {"pre_game", "in_game", "post_game"} and "clock_sin_1" in m.model_spec.fixed_names
    parts = m.predict_components(f)
    none = f.relative_hour.isna().to_numpy()
    assert np.allclose(parts.game_extra[none], 0)
    post = parts[f.relative_hour >= 2].groupby(f.segment_id).segment_game_multiplier.mean()
    assert np.corrcoef(np.log(post), own)[0, 1] > .9
    # an unseen segment gets the average game effect, as in the integrated model
    new = m.predict_components(f[f.segment_id == 0].assign(segment_id=99))
    assert np.allclose(new.segment_game_multiplier, 1)
    common = fit_temporal_model(f, "y", PHASES, design_config=CFG)
    fresh = panel(30, 12, spread=.6, seed=3)[0]
    fresh["y"] = np.random.default_rng(9).poisson(np.exp(f.ordinary + f.effect))
    score = [stats.poisson.logpmf(fresh.y, k.predict(fresh)).sum() for k in (m, common)]
    assert score[0] > score[1] + 20


def test_segment_effects_survive_saving(tmp_path):
    f, _ = panel(12, 4, spread=.6)
    spec = TemporalSpec("none", calendar="none", event="phases", heterogeneity="segment_event")
    h = TemporalModelHistory()
    a = fit_temporal_model(f, "y", spec, design_config=CFG, history=h)
    b = fit_temporal_model(f, "y", spec, design_config=CFG, history=TemporalModelHistory.load(h.save(tmp_path / "h.json")))
    assert np.allclose(a.predict(f), b.predict(f), rtol=1e-12)


# ---------------------------------------------------------------- shares
def shares(over=None, seed=0, rows=3000):
    rng = np.random.default_rng(seed)
    x = rng.normal(2, 1.5, rows)
    n = rng.integers(0, 30, rows)
    p = 1 / (1 + np.exp(1.2 - .5 * x))
    return np.column_stack([np.ones(rows), x]), rng.binomial(n, p if over is None else rng.beta(p * over, (1 - p) * over)), n


def test_binomial_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    X, y, n = shares()
    keep = n > 0
    ref = sm.GLM(np.column_stack([y, n - y])[keep], X[keep], family=sm.families.Binomial()).fit()
    fit = fit_share(X, y, n)
    assert fit["params"] == pytest.approx(ref.params, abs=1e-5) and np.sqrt(np.diag(fit["cov"])) == pytest.approx(ref.bse, rel=1e-3)
    assert fit["loglik"] == pytest.approx(ref.llf, abs=1e-6) and fit["n_obs"] == keep.sum()


def test_beta_binomial_recovers_and_gives_calibrated_intervals():
    X, y, n = shares(over=6.)
    fit = fit_share(X, y, n, "beta_binomial")
    assert fit["params"][:2] == pytest.approx([-1.2, .5], abs=.1) and fit["precision"] == pytest.approx(6, rel=.2)
    p = 1 / (1 + np.exp(-X @ fit["params"][:2]))
    assert share_log_pmf(y, n, p, fit["precision"]) == pytest.approx(stats.betabinom.logpmf(y, n, p * fit["precision"], (1 - p) * fit["precision"]), abs=1e-8)
    lo, hi = share_interval(n, p, .9, fit["precision"])
    assert .88 < ((y >= lo) & (y <= hi))[n > 0].mean() < .97
    none = fit_share(*shares(), "beta_binomial")                       # no extra variation: as the binomial
    assert none["loglik"] == pytest.approx(fit_share(*shares())["loglik"], abs=3)


def test_share_model_end_to_end_and_errors():
    f, _ = panel(20, 4)
    rng = np.random.default_rng(5)
    f["n"] = rng.integers(0, 40, len(f))
    f["k"] = rng.binomial(f.n, 1 / (1 + np.exp(2 - f.effect)))
    m = fit_temporal_model(f, "k", PHASES, family="binomial", exposure_col="n", design_config=CFG)
    parts = m.predict_components(f)
    assert np.allclose(parts.predicted, f.n * parts.share) and parts.share.between(0, 1).all()
    assert parts.share_ordinary_day.mean() == pytest.approx(1 / (1 + np.exp(2)), abs=.02)
    assert (parts.predicted[f.n == 0] == 0).all() and (parts.share[f.n == 0] > 0).all()
    est, se = m.fit_summary["coefficients"]["post_game"]
    assert abs(est - GAME["post_game"]) < 4 * se
    with pytest.raises(ValueError, match="heterogeneity='none' only"):
        fit_temporal_model(f, "k", TemporalSpec(heterogeneity="segment_event"), family="binomial", exposure_col="n", design_config=CFG)
    with pytest.raises(ValueError, match="exceeds the trials"):
        fit_temporal_model(f.assign(k=f.n + 1), "k", PHASES, family="binomial", exposure_col="n", design_config=CFG)
    with pytest.raises(ValueError, match="number of trials"):
        fit_temporal_model(f, "k", PHASES, family="binomial", design_config=CFG)


# ---------------------------------------------------------------- search
def test_stepwise_finds_both_parts_and_folds_hold_out_whole_days():
    f, _ = panel(32, 4)
    r = fit_temporal_search(f, "y", strategy="stepwise", design_config=CFG, segment_col=None, group_col="weekday", n_splits=2)
    assert r.selected_spec.general == "fourier" and r.selected_spec.event in ("phases", "piecewise")
    assert {"held_out_log_score"} <= set(r.candidate_inventory)
    kind = f.relative_hour.isna().to_numpy()
    for fold in r.folds:
        assert not set(f.day.iloc[fold.train_positions]) & set(f.day.iloc[fold.test_positions])
        assert 0 < kind[fold.test_positions].mean() < 1 and 0 < kind[fold.train_positions].mean() < 1


def test_no_game_effect_is_not_selected():
    picked = 0
    for seed in range(4):
        f, _ = panel(32, 4, game=dict.fromkeys(GAME, 0.), seed=seed)
        r = fit_temporal_search(f, "y", design_config=CFG, segment_col=None, min_improvement=2., criterion="log_score", refit=False, specs=[
            TemporalSpec("fourier", order=1, calendar="none", event=e) for e in ("none", "phases", "piecewise")])
        picked += r.selected_spec.event != "none"
    assert picked <= 1


def test_search_needs_named_ordinary_days_and_valid_options():
    f, _ = panel(8, 2)
    with pytest.raises(ValueError, match="missing values"):
        fit_temporal_search(f, "y")
    with pytest.raises(ValueError, match="day_col"):
        fit_temporal_search(f.assign(fixture_id=f.fixture_id.fillna(-1)), "y")
    for bad in (dict(strategy="x"), dict(criterion="x")):
        with pytest.raises(ValueError):
            fit_temporal_search(f, "y", design_config=CFG, **bad)


def test_export_shows_the_two_parts():
    f, _ = panel(12, 3)
    f["z"] = np.random.default_rng(2).poisson(1., len(f))
    a, b = (fit_temporal_model(f, c, PHASES, design_config=CFG) for c in ("y", "z"))
    out = export_segment_bin_predictions(f, speeding_model=a, braking_model=b, include_components=True)
    assert np.allclose(out.pred_speeding_ordinary_day + out.pred_speeding_game_extra, out.pred_speeding)
    assert (out.pred_speeding_game_extra[f.relative_hour.isna()] == 0).all()
    assert "pred_speeding_ordinary_day" not in export_segment_bin_predictions(f, speeding_model=a, braking_model=b)
