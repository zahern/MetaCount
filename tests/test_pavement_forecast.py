"""Forecasts several inspections ahead and the choice of the number of clusters by them.  All panels are simulated."""
import numpy as np
import pandas as pd
import pytest

from metacountregressor import (
    PavementPanel, compare_clusters, fit_cluster_structure, forecast_future, forecast_known, future_rows)
from metacountregressor import pavement_joint as pj
from metacountregressor.pavement_forecast import _paths

LOOSE = dict(nur_min_rows=0, nur_min_length=0, nur_max_icc=1., rho_margin=0., drift_negative=False, cap=False, max_root=1.)
ARGS = dict(psi_col="psi", segment_col="sample_id", time_col="age", continuous=["age", "aadt"], categorical=["g"], blocks=10)


def simulate(structure="ar1", S=120, T=9, seed=0, noise=.02, slope=-.04, first=0):
    """Condition falls with age on the log scale (``exponential_age``); traffic and level 3 of g matter."""
    r, rows = np.random.default_rng(seed), []
    for s in range(S):
        age, g = np.arange(T) + float(r.integers(1, 6)), int(r.integers(1, 4))
        aadt = np.exp(r.normal(7, .8)) * np.ones(T)
        mean, e = 1.3 + slope * age - .05 * (np.log(aadt) - 7) + .08 * (g == 3), r.normal(0, noise, T + 40)
        if structure == "random_walk":
            y = mean[0] + np.cumsum(np.r_[0, slope + e[1:T]])
        elif structure == "nur":
            y = np.r_[mean[0], np.zeros(T - 1)]
            for t in range(1, T):
                y[t] = .93 * y[t - 1] + .07 * .3 + e[t]
        else:
            p1, p2 = dict(ols=(0, 0), ar1=(.7, 0), ar2=(1.1, -.4))[structure]
            u = np.zeros(T + 40)
            for t in range(2, T + 40):
                u[t] = e[t] + p1 * u[t - 1] + p2 * u[t - 2]
            y = mean + u[40:]
        rows.append(pd.DataFrame(dict(sample_id=first + s, age=age, psi=np.exp(y), aadt=aadt, g=g)))
    return pd.concat(rows, ignore_index=True)


def single(D, structure, form="exponential_age", variables=("age", "aadt", "g"), **limits):
    """The result of a search with one cluster, without searching."""
    limits = {**LOOSE, **limits}
    f = fit_cluster_structure(D, structure, None if variables is None else list(variables), form=form, **limits)
    return pj.PavementJointResult(D, np.zeros(D.S, int), [f], 0., [], {}, 1, pj._options(D, False, **limits))


@pytest.mark.parametrize("cap", [True, False, "dynamic"])
@pytest.mark.parametrize("structure", list(pj.STRUCTURES))
def test_paths_repeat_the_one_step_rule_for_every_form(structure, cap):
    df = simulate("ar1", S=25)
    D = PavementPanel(df, forms=pj.FORMS, **ARGS)
    for form in pj.FORMS:
        r = single(D, structure, form, None, cap=cap)
        # one step: every origin gives the prediction of the package
        want, got = r.predict_one_step(), np.full(D.n, np.nan)
        for h in range(1, 9):
            at = D.pos == h
            got[at] = _paths(r, D, r.labels, np.full(D.S, h))[at, 0]
        assert np.allclose(got[D.pos > 0], want[D.pos > 0], atol=1e-9)
        # several steps: put each forecast into the data and predict the next inspection
        now = df.sort_values(["sample_id", "age"], kind="stable").copy()
        for h in range(3, 9):
            now.loc[D.pos == h, "psi"] = np.exp(r.predict_one_step(PavementPanel(now, reference=D)))[D.pos == h]
        assert np.allclose(_paths(r, D, r.labels, np.full(D.S, 3))[:, 0], np.log(now.psi), atol=1e-9)


@pytest.mark.parametrize("structure", list(pj.STRUCTURES))
def test_ranges_hold_the_stated_share_at_every_step(structure):
    df = simulate(structure, S=400, seed=4)
    D = PavementPanel(df, forms=("exponential_age",), **ARGS)
    names = () if structure in ("random_walk", "nur") else ("age", "aadt", "g")
    d = forecast_known(single(D, structure, variables=names), D, 5, draws=400)
    inside = ((d.observed >= d.lower) & (d.observed <= d.upper)).groupby(d.step).mean()
    assert list(inside.index) == [1, 2, 3, 4] and inside.between(.85, .95).all()
    assert (d.lower < d.forecast).all() and (d.forecast < d.upper).all()
    spread = (np.log(d.upper / d.lower)).groupby(d.step).mean().to_numpy()
    assert spread[-1] > 1.5 * spread[0] if structure in ("random_walk", "nur") else spread[-1] >= .97 * spread[0]
    e = [np.sqrt(np.mean(np.log(d.observed / d[c]) ** 2)) for c in ("forecast", "no_change")]
    assert e[0] < .8 * e[1]


def test_later_outcomes_and_variables_do_not_reach_the_forecast():
    df = simulate("ar1", S=60)
    D = PavementPanel(df, forms=("exponential_age",), **ARGS)
    r = single(D, "ar1")
    late = df.groupby("sample_id").cumcount() >= 6
    changed = PavementPanel(df.assign(psi=np.where(late, 1.7, df.psi), aadt=np.where(late, 9e4, df.aadt)), reference=D)
    a, b = forecast_known(r, D, 6), forecast_known(r, changed, 6)
    assert np.array_equal(a[["forecast", "no_change", "lower", "upper"]], b[["forecast", "no_change", "lower", "upper"]])
    assert not np.allclose(a.forecast, forecast_known(r, changed, 6, covariates="observed").forecast)


def test_future_rows_and_forecast():
    df = simulate("ar1", S=40)
    D = PavementPanel(df, forms=("exponential_age",), **ARGS)
    r = single(D, "ar1", cap=True)
    rows = future_rows(D, 4, gap=2, growth={"aadt": .03})
    last = df.groupby("sample_id").last()
    assert rows[rows.sample_id == 7].age.tolist() == [last.age[7] + 2 * h for h in (1, 2, 3, 4)]
    assert rows[rows.sample_id == 7].aadt.to_numpy() == pytest.approx(last.aadt[7] * 1.03 ** np.array([2, 4, 6, 8]))
    out = forecast_future(r, 4, gap=2, growth={"aadt": .03})
    assert len(out) == 160 and "observed" not in out and (out.groupby("sample_id").forecast.diff().dropna() <= 1e-12).all()
    assert out.no_change.to_numpy()[::4] == pytest.approx(last.psi.to_numpy())
    assert np.allclose(out.forecast, forecast_future(r, future=rows.assign(psi=np.nan)).forecast)
    some = forecast_future(r, future=rows[rows.sample_id.isin([3, 9])])
    assert set(some.sample_id) == {3, 9} and np.allclose(some.forecast, out[out.sample_id.isin([3, 9])].forecast)
    heavier = forecast_future(r, 4, gap=2, growth={"aadt": .3})
    assert heavier.forecast.mean() < out.forecast.mean()
    for bad in (dict(steps=0), dict(gap=0), dict(growth={"age": .1}), dict(growth={"nope": .1})):
        with pytest.raises(ValueError):
            forecast_future(r, **bad)
    with pytest.raises(ValueError, match="later than"):
        forecast_future(r, future=rows.assign(age=0.))
    with pytest.raises(ValueError, match="not seen"):
        forecast_future(r, future=rows.assign(sample_id=999))


def test_inputs_are_checked():
    D = PavementPanel(simulate(S=30), forms=("exponential_age",), **ARGS)
    r = single(D, "ols")
    for bad in (dict(known=0), dict(known=3, covariates="x"), dict(known=3, level=1.), dict(known=3, labels=np.ones(D.S, int))):
        with pytest.raises(ValueError):
            forecast_known(r, D, **bad)
    other = PavementPanel(simulate(S=5, first=500), reference=D)
    with pytest.raises(ValueError, match="no cluster"):
        forecast_known(r, other, 3)
    assert len(forecast_known(r, other, 3, labels=np.zeros(5, int), draws=0)) == 5 * 6


SEARCH = dict(min_observations=200, cooling_rate=.8, cap=False, structures=["ols", "ar1"], merge_split=4)


def two_groups():
    return pd.concat([simulate("ols", S=90, seed=1, slope=-.01, noise=.01), simulate("ols", S=90, seed=2, slope=-.09, noise=.01, first=90)])


def test_held_back_inspections_choose_the_number_of_clusters():
    df = two_groups()
    c = compare_clusters(df, dict(ARGS, forms=("exponential_age",)), clusters=(1, 2), hold_back=2, draws=100, **SEARCH)
    assert c.best == 2 and c.beats_no_change and c.result.n_clusters == 2 and c.result.panel.n == len(df)
    t = c.table.set_index("clusters")
    assert list(t.index) == [1, 2, "no change"] and t.rmse_log[2] < t.rmse_log[1] and t.skill[2] > .8
    assert (c.by_step.n == 180).all() and set(c.by_cluster[c.by_cluster.clusters == 2].cluster) == {1, 2}
    # the searches do not see the held-back inspections
    late = df.groupby("sample_id").cumcount() >= 7
    other = compare_clusters(df.assign(psi=np.where(late, 1.23, df.psi)), dict(ARGS, forms=("exponential_age",)), clusters=(2,), refit=False, draws=0, **SEARCH)
    assert other.trained[2].bic == c.trained[2].bic and np.allclose(other.forecasts[2].forecast, c.forecasts[2].forecast)


def test_no_change_wins_when_condition_wanders():
    df = simulate("random_walk", S=150, slope=0., seed=6)
    with pytest.warns(UserWarning, match="better than no change"):
        c = compare_clusters(df.assign(psi=df.psi), dict(ARGS, forms=("power",)), clusters=(1,), refit=False, draws=0, min_observations=200, cooling_rate=.5,
                             structures=["ols"], significance=False)
    assert not c.beats_no_change and c.table.skill[0] < 0


def test_short_segments_are_used_for_training_only():
    df = simulate("ar1", S=60)
    df = df[(df.sample_id >= 10) | (df.groupby("sample_id").cumcount() < 3)]
    c = compare_clusters(df, dict(ARGS, forms=("exponential_age",)), clusters=(1,), refit=False, draws=0, min_observations=50, cooling_rate=.5)
    assert set(c.forecasts[1].sample_id) == set(range(10, 60)) and set(range(10)) <= set(c.trained[1].panel.ids)
    with pytest.raises(ValueError, match="hold back"):
        compare_clusters(df[df.sample_id < 10], ARGS, clusters=(1,))
