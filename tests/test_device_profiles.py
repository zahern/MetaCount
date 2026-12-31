"""Roadside device profiles.  All data are simulated."""
import warnings

import numpy as np
import pandas as pd
import pytest

from metacountregressor.device_profiles import (
    DeviceProfileSearch, ProfileRoles, _Mixed, device_kernel, grouped_folds, validate_profiles)

ROLES = ProfileRoles("speed", "distance", "treated", "site", segment=["width", "land"], device=["height", "kind"], time=["wet"], cycles={"hour": 24},
                     individual=["heavy", "noise_v"], individual_id="vehicle", trip_id="trip")
SD = dict(site=1.5, vehicle=3., trip=1.5, e=1.)


def simulate(sites=60, vehicles=250, trips=900, points=9, seed=0, effect=-10., reach=(25., 60.), height=-2., heavy=0., offset=0., slope=0., kernel="exponential", sd=SD):
    """Half of the sites, in matched pairs on common corridors, have a device; individuals drive several trips.  ``land`` and ``noise_v`` do nothing."""
    r = np.random.default_rng(seed)
    site = pd.DataFrame(dict(site=np.arange(sites), pair=np.arange(sites) // 2, corridor=np.arange(sites) // 4, treated=np.arange(sites) % 2, width=r.normal(3.5, .4, sites),
                             land=r.choice(["shops", "homes"], sites), height=r.normal(90, 10, sites), kind=r.choice(["flat", "round"], sites), u=r.normal(0, sd["site"], sites)))
    car = pd.DataFrame(dict(vehicle=np.arange(vehicles), heavy=r.integers(0, 2, vehicles), noise_v=r.normal(size=vehicles), v=r.normal(0, sd["vehicle"], vehicles)))
    trip = pd.DataFrame(dict(trip=np.arange(trips), site=r.integers(0, sites, trips), vehicle=r.integers(0, vehicles, trips), wet=r.integers(0, 2, trips), hour=r.uniform(0, 24, trips),
                             w=r.normal(0, sd["trip"], trips)))
    df = trip.merge(site, on="site").merge(car, on="vehicle")
    df = df.loc[df.index.repeat(points)].reset_index(drop=True)
    df["distance"] = r.uniform(-150, 150, len(df))
    size = effect + height * (df.height - 90) / 10 + heavy * df.heavy
    df["speed"] = (48 + 3 * (df.width - 3.5) - 2 * df.wet - 3 * df.heavy + slope * df.distance + df.u + df.v + df.w + r.normal(0, sd["e"], len(df))
                   + df.treated * (offset + size * device_kernel(kernel, df.distance, reach)))
    df.loc[df.treated == 0, ["height", "kind"]] = np.nan
    return df.drop(columns=["u", "v", "w"])


def search(df, roles=ROLES, **k):
    return DeviceProfileSearch(df, roles, **{"iterations": 100, **k})


def test_kernels():
    d = np.array([-40., -20, 0, 10, 30, 50])
    assert device_kernel("exponential", d, (20, 40)) == pytest.approx(np.exp([-2, -1, 0, -.25, -.75, -1.25]))
    assert device_kernel("triangular", d, (20, 40)) == pytest.approx([0, 0, 1, .75, .25, 0])
    assert device_kernel("plateau", d, (10, 20, 40)) == pytest.approx([0, .5, 1, 1, .5, 0])
    assert device_kernel("constant", d).tolist() == [1] * 6 and device_kernel("none", d).tolist() == [0] * 6
    for bad in (("exponential", (1,)), ("other", ()), ("triangular", (1, 0))):
        with pytest.raises(ValueError):
            device_kernel(bad[0], d, bad[1])


@pytest.mark.parametrize("trip_id", ["trip", None])
def test_fast_algebra_equals_the_dense_covariance(trip_id):
    df = simulate(sites=6, vehicles=12, trips=40, points=4)
    m = _Mixed(df, ProfileRoles("speed", "distance", "treated", "site", individual_id="vehicle", trip_id=trip_id))
    ratio = {"segment": .7, "individual": 2., "trip": .4 if trip_id else 0.}
    V = np.eye(len(df)) + sum(ratio[k] * (df[c].to_numpy()[:, None] == df[c].to_numpy()) for k, c in (("segment", "site"), ("individual", "vehicle"), ("trip", "trip")))
    X, f = np.random.default_rng(0).normal(size=(len(df), 5)), m.factor(ratio)
    assert np.allclose(m.whiten(f, X), np.linalg.solve(V, X)) and np.allclose(m.gram(f, X.T @ X, m.sum @ X), X.T @ np.linalg.solve(V, X))
    assert f["logdet"] == pytest.approx(np.linalg.slogdet(V)[1])
    blup = ratio["segment"] * (df.site.to_numpy() == 3) @ np.linalg.solve(V, X[:, 0])
    assert m.effects(f, ratio, X[:, 0])["segment"][3] == pytest.approx(blup)
    assert m.levels == (["segment", "individual", "trip"] if trip_id else ["segment", "individual"])


def test_recovers_effect_reach_and_variances_with_honest_errors():
    z, sds = [], []
    for seed in range(12):
        s = search(simulate(seed=seed, heavy=3.), kernels=["none", "exponential"], shapes=["flat"])
        f = s.fit(s.specification("flat", "exponential", ["width", "wet", "heavy", "height", ("device", "heavy")]))
        t = f.coefficients().set_index("term")
        truth = {"width": 3., "wet": -2., "heavy": -3., "device x height": -.2, "device x heavy": 3., "reach:upstream": 25., "reach:downstream": 60.}
        z.append([(t.estimate[k] - v) / t[c][k] for k, v in truth.items() for c in ("se", "se_cluster")])
        sds.append(f.variances().sd)
    z = np.array(z)
    assert abs(z.mean(0)).max() < 1.1 and .6 < z.std() < 1.4
    assert np.mean(sds, 0) == pytest.approx([1.5, 3., 1.5, 1.], rel=.12)


@pytest.mark.parametrize("kernel, reach", [("exponential", (25., 60.)), ("triangular", (50., 110.)), ("plateau", (30., 25., 80.))])
def test_search_finds_the_kernel_and_the_variables(kernel, reach):
    r = search(simulate(kernel=kernel, reach=reach, seed=3, heavy=4.)).run()
    assert r.spec.kernel == kernel and r.reach == pytest.approx(reach, rel=.2)
    t = set(r.coefficients().term)
    assert {"width", "wet", "heavy", "device", "device x height", "device x heavy"} <= t
    assert not t & {"land=shops", "noise_v", "device x kind=round", "treated"} and r.spec.shape == "flat"
    assert r.best_by_kernel["none"] > r.bic + 100 and r.candidates.bic.is_monotonic_increasing
    e = r.device_effect([0, -300, 300])
    assert abs(e.effect[0] + 8) < 1.5 and abs(e.effect[1]) < .2 and (e.lower <= e.effect).all() and (e.effect <= e.upper).all()
    heavier = r.device_effect([0], at={"height": 110})
    assert heavier.effect[0] - e.effect[0] == pytest.approx(20 * r.coefficients().set_index("term").estimate["device x height"], rel=.1)


@pytest.mark.parametrize("case", [dict(), dict(slope=.03), dict(offset=4.)])
def test_no_device_effect_is_not_found(case):
    """Neither a slope along the road nor treated sites that differ everywhere are an effect near the device."""
    found = [search(simulate(seed=s, effect=0., height=0., **case), kernels=["none", "exponential", "triangular"]).run() for s in range(6)]
    assert sum(r.spec.kernel != "none" for r in found) <= 1
    if case.get("slope"):
        assert all(r.spec.shape != "flat" for r in found)
    if case.get("offset"):
        assert sum(("offset",) in r.spec.terms for r in found) >= 5


def test_parts_add_up_and_follow_their_roles():
    df = simulate(seed=1)
    s = search(df)
    r = s.fit(s.specification("linear", "exponential", ["width", "wet", "hour", "heavy", "height", ("device", "height", "heavy"), ("device", "heavy")]))
    p = r.decompose(df)
    assert np.allclose(p.sum(axis=1), r.predict(df, known=True)) and np.allclose(p.drop(columns=["known_segment", "known_individual"]).sum(axis=1), r.predict(df))
    assert (p.device[df.treated == 0] == 0).all() and p.time.groupby(df.trip).nunique().max() == 1 and p.segment.groupby(df.site).nunique().max() == 1
    new = df.assign(site=-1, vehicle=-1)
    assert np.allclose(r.predict(new, known=True), r.predict(df))
    c = r.coefficients().set_index("term")
    by_hand = c.estimate["wet"] * (df.wet - df.wet.mean()) + c.estimate["hour:sin"] * np.sin(np.pi * df.hour / 12) + c.estimate["hour:cos"] * np.cos(np.pi * df.hour / 12)
    assert np.allclose(p.time, by_hand)
    assert np.allclose(p.distance, c.estimate["distance"] * df.distance)
    better = np.std(df.speed - r.predict(df, known=True)) / np.std(df.speed - r.predict(df))
    assert better < .7


def test_interactions_need_their_main_effects():
    s = search(simulate())
    empty = s.specification("flat", "exponential")
    full = s._toggle(empty, ("effect", "height", "wet"))
    assert full.terms == {("effect", "height", "wet"), ("effect", "height"), ("effect", "wet"), ("main", "wet")} and full.valid(ROLES)
    assert s._toggle(full, ("main", "wet")).terms == {("effect", "height")} and s._toggle(full, ("effect", "height")).terms == {("main", "wet"), ("effect", "wet")}
    with pytest.raises(ValueError, match="main effects"):
        s.fit(s.specification("flat", "exponential", [("device", "wet")]))
    r = s.run()
    assert r.spec.valid(ROLES) and all(k.valid(ROLES) for k, v in s.scores.items() if np.isfinite(v[0]))


def test_forced_variables_stay_and_runs_repeat():
    df = simulate(seed=5)
    a, b = (search(df, kernels=["none", "exponential"], force=["land", "kind"], seed=2).run() for _ in range(2))
    assert ("main", "land") in a.spec.terms and ("effect", "kind") in a.spec.terms and a.bic == b.bic and a.spec == b.spec
    shuffled = search(df.sample(frac=1, random_state=0), kernels=["none", "exponential"], force=["land", "kind"], seed=2).run()
    assert shuffled.spec == a.spec and shuffled.bic == pytest.approx(a.bic, abs=.01)


def test_a_missing_level_of_variation_is_zero_and_single_trips_do_not_claim_it():
    df = simulate(seed=2, sd=dict(SD, vehicle=0.))
    s = search(df, kernels=["exponential"], shapes=["flat"])
    assert s.fit(s.specification("flat", "exponential", ["width", "wet", "heavy", "height"])).variances().sd["individual"] < .5
    once = df[df.trip.isin(df.groupby("vehicle").trip.first())]
    assert "individual" not in search(once).mixed.levels
    few = search(df, ProfileRoles("speed", "distance", "treated", "site", segment="width"), kernels=["exponential"], shapes=["flat"])
    assert few.mixed.levels == ["segment"] and np.isnan(few.run().variances().sd["trip"])


def test_fits_reach_the_maximum_whatever_the_order_of_the_rows():
    bic = []
    for i in range(4):
        df = simulate(seed=5)
        s = search(df if i == 0 else df.sample(frac=1, random_state=i), kernels=["exponential"], shapes=["flat"])
        spec = s.specification("flat", "exponential", ["width", "wet", "heavy", "height"])
        bic += [s.fit(spec).bic, s.fit(spec, (10., 200.), {"segment": .01, "individual": 50., "trip": .01}).bic]
    assert np.ptp(bic) < 1e-3


def test_folds_keep_corridors_pairs_and_individuals_apart():
    df = simulate(trips=300)
    fold = grouped_folds(df, ["corridor", "pair", "site"], 5)
    assert set(fold) == set(range(5)) and all(pd.Series(fold).groupby(df[c].to_numpy()).nunique().max() == 1 for c in ("corridor", "pair", "site"))
    assert (fold == grouped_folds(df, ["corridor", "pair", "site"], 5)).all()
    linked = pd.DataFrame(dict(a=[0, 0, 1, 1, 2, 3], b=[0, 1, 1, 2, 3, 4]))
    g = grouped_folds(linked, ["a", "b"], 3)
    assert len(set(g[:4])) == 1 and len(set(g)) == 3
    with pytest.raises(ValueError, match="cannot fill"):
        grouped_folds(linked, ["a", "b"], 4)


def test_validation_repeats_the_search_without_the_held_out_groups():
    roles = ProfileRoles("speed", "distance", "treated", "site", segment="width", device="height", individual="heavy", individual_id="vehicle", trip_id="trip")
    df = simulate(vehicles=2000, trips=900, points=6)
    t = validate_profiles(df, roles, ["corridor", "pair"], folds=3, kernels=["none", "exponential"], shapes=["flat"], iterations=20)
    assert len(t) == 4 and (t.kernel[:3] == "exponential").all() and t.n_test[:3].sum() == len(df) and (t.n_train[:3] < len(df) - t.n_test[:3]).all()
    assert t.rmse_chosen.iloc[-1] < t.rmse_no_device.iloc[-1] - .3 and t.rmse_no_device.iloc[-1] < t.rmse_mean.iloc[-1]


def test_inputs_are_checked():
    df = simulate(sites=20, trips=100)
    with pytest.raises(ValueError, match="one role"):
        ProfileRoles("speed", "distance", "treated", "site", segment=["width"], time=["width"])
    with pytest.raises(ValueError, match="not in the data"):
        search(df.drop(columns="width"))
    with pytest.raises(ValueError, match="missing"):
        search(df.assign(width=np.where(df.site == 1, np.nan, df.width)))
    with pytest.raises(ValueError, match="treated rows"):
        search(df.assign(height=np.nan))
    with pytest.raises(ValueError, match="0 or 1"):
        search(df.assign(treated=2))
    with pytest.raises(ValueError, match="with and without"):
        search(df[df.treated == 1])
    with pytest.raises(ValueError, match="kernels must"):
        search(df, kernels=["spline"])
    with pytest.warns(UserWarning, match="both with and without"):
        search(df.assign(site=df.site // 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = search(df, kernels=["none"]).run()
    with pytest.raises(ValueError, match="not seen"):
        s = search(df, kernels=["none"])
        s.fit(s.specification("flat", "none", ["land"])).predict(df.assign(land="water"))
    assert r.device_effect([0.]).effect[0] == 0
