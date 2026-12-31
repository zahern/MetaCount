"""Joint pavement search and the inference of the temporal pavement models."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from metacountregressor import PavementJointSearch, PavementPanel, fit_cluster_structure
from metacountregressor import pavement_clr as clr
from metacountregressor import pavement_joint as pj

LOOSE = dict(nur_min_rows=0, nur_min_length=0, nur_max_icc=1., rho_margin=0., drift_negative=False, cap=False, max_root=1.)
OLD = {"ar1": clr.fit_cluster_ar1, "ar2": clr.fit_cluster_ar2, "nur": clr.fit_cluster_nur, "random_walk": clr.fit_cluster_random_walk}


def simulate(structure="ar1", S=300, T=6, seed=0, b=(-.2, .15), noise=.03, first=0, burn=0):
    """Logged panel; x1 and x2 matter, x3 does not, g has levels 1-3 of which 3 differs."""
    r, rows = np.random.default_rng(seed), []
    for s in range(S):
        g, x = int(r.integers(1, 4)), r.normal(size=3) + r.normal(0, .5, (T, 3)).cumsum(0)
        mean, e, u = 1 + x[:, 0] * b[0] + x[:, 1] * b[1] + .3 * (g == 3), r.normal(0, noise, T + burn), np.zeros(T + burn)
        if structure == "random_walk":
            y = 1 + .3 * (g == 3) + np.cumsum(np.r_[0, -.04 + e[1:]]) + (x[:, :2] - x[0, :2]) @ np.array(b)
        elif structure == "nur":
            y = np.zeros(T)
            for t in range(T):
                y[t] = 1.5 + mean[t] - 1 + e[t] / math.sqrt(1 - .92 ** 2) if t == 0 else .92 * y[t - 1] + .08 * 1.5 + mean[t] - 1 + e[t]
        else:
            p1, p2 = dict(ols=(0, 0), ar1=(.7, 0), ar2=(1.2, -.5))[structure]
            for t in range(T + burn):
                u[t] = e[t] + (p1 * u[t - 1] if t else 0) + (p2 * u[t - 2] if t > 1 else 0)
            y = mean + u[burn:]
        rows.append(pd.DataFrame(dict(sample_id=first + s, age=np.arange(T), psi=y, x1=x[:, 0], x2=x[:, 1], x3=x[:, 2], g=g)))
    return pd.concat(rows, ignore_index=True)


def panel(df, **k):
    return PavementPanel(df, "psi", "sample_id", "age", ["x1", "x2", "x3"], ["g"], log=False, **{"blocks": 10, **k})


@pytest.mark.parametrize("structure", list(pj.STRUCTURES))
def test_recovers_coefficients_with_honest_standard_errors(structure):
    z = []
    for seed in range(12):
        t = fit_cluster_structure(panel(simulate(structure, seed=seed, S=150)), structure, **LOOSE).coefficients().set_index("term")
        z.append([(t.coefficient[n] - v) / t[c][n] for n, v in (("x1", -.2), ("x2", .15), ("x3", 0)) for c in ("se_model", "se_block")])
    z = np.array(z)
    assert abs(z.mean(0)).max() < 1.1 and .5 < z.std() < 1.5


@pytest.mark.parametrize("structure", list(OLD))
def test_cluster_fitters_report_inference_and_agree_with_the_joint_module(structure):
    df = simulate(structure, seed=3)
    old = OLD[structure](df, "psi", ["x1", "x2", "x3"], set(), "sample_id")
    new = fit_cluster_structure(panel(df), structure, ["x1", "x2", "x3"], **LOOSE).coefficients().set_index("term")
    names = [n.replace("Δ", "") for n in old["col_names"]]
    assert np.isfinite(old["se"]).all() and np.isfinite(old["p_values"]).all()
    for i, n in enumerate(names):
        if n.startswith("x"):
            assert abs(old["coefficients"][i] - new.coefficient[n]) < .6 * new.se_model[n]
            assert old["se"][i] == pytest.approx(new.se_model[n], rel=.15)


def test_ar2_likelihood_uses_every_segment():
    df = simulate("ar2", seed=5, burn=30)
    f = clr.fit_cluster_ar2(df, "psi", ["x1", "x2", "x3", "g"], {"g"}, "sample_id")
    assert abs(f["rho_ar2_1"] - 1.2) < .1 and abs(f["rho_ar2_2"] + .5) < .1
    assert abs(f["coeff_dict"]["x1"] + .2) < .02


def test_conditional_rss_of_a_random_walk_is_one_step():
    df = simulate("random_walk", seed=1)
    f = clr.fit_cluster_random_walk(df, "psi", ["x1", "x2"], set(), "sample_id")
    rss, n = clr._conditional_rss(f, "random_walk", df, "sample_id")
    assert n == len(df) - df.sample_id.nunique() and rss / n == pytest.approx(.03 ** 2, rel=.1)


def test_near_unit_root_likelihood_counts_the_first_row_once():
    y, X, s2, rho = np.array([1.3, 1.2]), np.zeros((2, 1)), .04, .9
    raw = -math.log((1 - .85) / (rho - .85) - 1)
    got = clr._nur_neg_ll_kernel(np.array([0., raw, .5 * math.log(s2), 1.]), X, y, np.array([0]), np.array([1]), .85, 1.)
    v0 = s2 / (1 - rho ** 2)
    want = .5 * (math.log(2 * math.pi * v0) + .3 ** 2 / v0 + math.log(2 * math.pi * s2) + (1.2 - rho * 1.3 - .1) ** 2 / s2)
    assert got == pytest.approx(want)


def test_block_errors_match_a_direct_calculation():
    D = panel(simulate("ols", seed=2))
    f = fit_cluster_structure(D, "ols", **LOOSE)
    X, g = np.column_stack([np.ones(D.n), D.M[:, 1:-1][:, f.kept]]), D.block
    I = np.linalg.inv(X.T @ X)
    e = D.y - X @ (I @ X.T @ D.y)
    U = np.array([X[g == a].T @ e[g == a] for a in np.unique(g)])
    assert np.allclose(I @ U.T @ U @ I * len(U) / (len(U) - 1), f.V_block)


def test_significance_rule_drops_noise_and_merges_levels():
    D = panel(simulate("ar1", seed=4))
    f = fit_cluster_structure(D, "ar1", significance=True, alpha=.01)
    assert f.terms == ["x1", "x2", "g_3"]
    t = f.coefficients()[1:]
    assert (t[["p_model", "p_block"]] <= .01).all().all()


@pytest.mark.parametrize("change", [dict(cap=True), dict(cap="dynamic"), dict(cap=False)])
def test_predictions_give_the_reported_error_and_respect_the_cap(change):
    D = panel(simulate("random_walk", seed=6))
    s = PavementJointSearch(D, 2, seed=0, min_observations=100, cooling_rate=.6, nur_min_rows=0, **change)
    r = s.run()
    p = r.predict_one_step()
    w = np.isfinite(p)
    assert w.sum() == D.N and np.sum((D.y[w] - p[w]) ** 2) == pytest.approx(r.rss)
    bound = np.isin(r.labels[D.seg[w]], [k for k, f in enumerate(r.fits) if change["cap"] is True or (change["cap"] and f.structure != "ols")])
    assert (p[w] <= D.y[np.flatnonzero(w) - 1] + 1e-12)[bound].all()
    assert r.bic == pytest.approx(PavementJointSearch.bic(r.fits, D.N))


def test_updated_cross_products_equal_fresh_ones():
    D, r = panel(simulate(seed=7)), np.random.default_rng(0)
    a = r.random(D.S) < .5
    b = a ^ (r.random(D.S) < .1)
    old, new = pj._Cluster(D, b, pj._Cluster(D, a)), pj._Cluster(D, b)
    assert np.allclose(old.G, new.G) and (old.S, old.m) == (new.S, new.m) and np.allclose(old.nz, new.nz)


def test_search_finds_two_different_clusters():
    a, b = simulate("ar1", S=200, seed=8, b=(-.4, 0), noise=.01), simulate("random_walk", S=200, seed=9, b=(0, .4), noise=.01, first=200)
    D = panel(pd.concat([a, b]))
    r = PavementJointSearch(D, 2, seed=1, min_observations=200, cooling_rate=.9, cap=False, drift_negative=False).run()
    truth = D.ids >= 200
    share = max(np.mean((r.labels == 1) == truth), np.mean((r.labels == 0) == truth))
    assert share > .95
    names = {f.structure: set(f.terms) for f in r.fits}
    assert set(names) == {"ar1", "random_walk"} and "x1" in names["ar1"] and "x2" in names["random_walk"]
    again = PavementJointSearch(D, 2, seed=1, min_observations=200, cooling_rate=.9, cap=False, drift_negative=False).run()
    assert again.bic == r.bic and (again.labels == r.labels).all()


def test_bic_only_search_and_inputs():
    df = simulate(seed=1, S=80)
    r = PavementJointSearch(panel(df), 1, significance=False, structures=["ols", "ar1"], min_observations=50, cooling_rate=.5, cap=False).run()
    assert r.fits[0].structure == "ar1" and {"x1", "x2", "g_3"} <= set(r.fits[0].terms)
    test = PavementPanel(df[df.sample_id < 10], reference=panel(df))
    assert np.allclose(test.M, panel(df).M[: test.n])
    with pytest.raises(ValueError):
        PavementJointSearch(panel(df), 5, min_observations=400)
    with pytest.raises(ValueError):
        PavementPanel(df.assign(x1=np.nan), "psi", "sample_id", "age", ["x1"], log=False)
    with pytest.raises(ValueError):
        fit_cluster_structure(panel(df), "ar1", ["nope"])


def test_null_data_has_no_covariate_effect():
    D = panel(simulate("ar1", seed=2))
    N = PavementJointSearch(D, 2, min_observations=100).null_data(1)
    assert np.allclose(N.y[N.start], D.y[D.start]) and not np.allclose(N.y, D.y)
    assert len(fit_cluster_structure(N, "random_walk", significance=True, alpha=.001, drift_negative=False).terms) == 0


def test_merge_and_split_never_raises_the_bic():
    D = panel(pd.concat([simulate("ar1", S=120, seed=8), simulate("random_walk", S=120, seed=9, b=(0, .4), first=120)]))
    k = dict(seed=2, min_observations=100, cooling_rate=.5, structures=["ols", "ar1", "random_walk"])
    a, b = PavementJointSearch(D, 3, **k).run(), PavementJointSearch(D, 3, merge_split=6, **k).run()
    assert b.bic <= a.bic + 1e-6 and np.bincount(b.labels, D.nobs).min() >= 100
    assert b.bic == pytest.approx(PavementJointSearch.bic(b.fits, D.N)) and (np.diff(b.trace) <= 1e-9).all()


@pytest.mark.parametrize("cap, capped", [(True, True), ("dynamic", False), (False, False)])
def test_cap_applies_to_independent_errors_unless_exempt(cap, capped):
    D = panel(simulate("ols", noise=.1))
    f = fit_cluster_structure(D, "ols", **{**LOOSE, "cap": cap, "psi_range": (1e-6, 1e6)})
    t = np.flatnonzero(D.pos > 0)
    e = D.M[t][:, np.append(0, f.kept + 1)] @ f.b
    e = np.minimum(e, D.y[t - 1]) if capped else e
    assert f.rss == pytest.approx(np.sum((D.y[t] - e) ** 2))


def test_autoregression_at_a_unit_root_is_not_admissible():
    walk, ar2 = panel(simulate("random_walk", T=8)), panel(simulate("ar2", T=8))
    loose = {**LOOSE, "max_root": 1.}
    f = fit_cluster_structure(walk, "ar2", **loose)
    assert np.abs(np.roots([1, -f.rho1, -f.rho2])).max() > .98 and fit_cluster_structure(walk, "ar2", **{**loose, "max_root": .98}) is None
    g = fit_cluster_structure(ar2, "ar2", **{**loose, "max_root": .98})
    assert np.abs(np.roots([1, -g.rho1, -g.rho2])).max() == pytest.approx(math.sqrt(.5), abs=.05)


# ---------------------------------------------------------------- functional forms
def raw_panel(form="power", structure="ols", S=250, T=7, seed=0, noise=.01, first=0):
    """Untransformed panel whose response follows one functional form."""
    r, rows = np.random.default_rng(seed), []
    for s in range(S):
        age = np.arange(T) + float(r.integers(0, 6))
        aadt, rain = np.exp(r.normal(7, .8) + r.normal(0, .15, T)), np.exp(r.normal(2, .4) + r.normal(0, .1, T))
        la, lt, e = np.log(np.where(age == 0, 1, age)), np.log(aadt), r.normal(0, noise, T)
        if structure == "ar1":
            for t in range(1, T):
                e[t] += .6 * e[t - 1]
        level = {"power": 1.4 - .15 * la - .04 * (lt - 7), "linear": 4.4 - .13 * age - .0002 * aadt, "exponential_age": 1.4 - .05 * age - .04 * (lt - 7),
                 "reciprocal": 1.0 + .3 * np.where(age > 0, 1 / np.maximum(age, 1), 0) + 60 / aadt, "quadratic_age": 1.4 - .006 * age ** 2 - .04 * (lt - 7),
                 "age_traffic": 1.4 - .03 * la * lt}[form]
        rows.append(pd.DataFrame(dict(sample_id=first + s, age=age, psi=level + 4 * e if form == "linear" else np.exp(level + e), aadt=aadt, rain=rain, g=int(r.integers(1, 4)))))
    return pd.concat(rows, ignore_index=True)


def forms_panel(df, forms=pj.FORMS, **k):
    return PavementPanel(df, "psi", "sample_id", "age", ["age", "aadt", "rain"], ["g"], forms=forms, **{"blocks": 10, **k})


def test_default_panel_has_the_power_form_only():
    df = raw_panel()
    a, b = forms_panel(df, ("power",)), PavementPanel(df, "psi", "sample_id", "age", ["age", "aadt", "rain"], ["g"], blocks=10)
    assert b.forms == ("power",) and np.array_equal(a.M, b.M) and a.terms == ["age", "aadt", "rain", "g_2", "g_3"]
    assert set(PavementJointSearch(b, 1).cand) == set(pj.STRUCTURES.values())


def test_forms_transform_the_variables_as_documented():
    df = raw_panel(S=30)
    D, f = forms_panel(df), forms_panel(df).frame
    assert D.terms == ["age", "aadt", "rain", "age_squared", "age_x_aadt", "g_2", "g_3"]
    col = {form: dict(zip(D.terms, (D.designs[i][:, 1:-1] * D.sds[i] + D.means[i]).T)) for i, form in enumerate(D.forms)}
    la, inv = np.log(f.age.where(f.age > 0, 1)), np.where(f.age > 0, 1 / f.age.where(f.age > 0, 1), 0)
    assert np.allclose(col["power"]["age"], la) and np.allclose(col["linear"]["age"], f.age) and np.allclose(col["reciprocal"]["age"], inv)
    assert np.allclose(col["exponential_age"]["age"], f.age) and np.allclose(col["exponential_age"]["aadt"], np.log(f.aadt))
    lt = np.log(f.aadt)
    assert np.allclose(col["quadratic_age"]["age_squared"], (f.age - f.age.mean()) ** 2) and np.allclose(col["age_traffic"]["age_x_aadt"], (la - la.mean()) * (lt - lt.mean()))
    assert not col["power"]["age_squared"].any() and not col["quadratic_age"]["age_x_aadt"].any()
    assert np.allclose(D.designs[1][:, -1], f.psi) and np.allclose(D.designs[2][:, -1], np.log(f.psi)) and np.allclose(D.y, np.log(f.psi))
    part = PavementPanel(df[df.sample_id < 10], reference=D)
    assert part.forms == D.forms and all(np.allclose(a, b[: part.n]) for a, b in zip(part.designs, D.designs))


@pytest.mark.parametrize("form", pj.FORMS)
@pytest.mark.parametrize("structure", ["ols", "ar1"])
def test_search_recovers_the_form_and_the_error_structure(form, structure):
    D = forms_panel(raw_panel(form, structure, noise=.008, seed=3))
    r = PavementJointSearch(D, 1, seed=1, cap=False, cooling_rate=.5, min_observations=50).run()
    assert (r.fits[0].form, r.fits[0].structure) == (form, structure)
    assert set(r.coefficients().form) == {form} and ("age_squared" in r.fits[0].terms) == (form == "quadratic_age") and ("age_x_aadt" in r.fits[0].terms) == (form == "age_traffic")


def test_a_form_without_its_own_term_is_reported_as_the_simpler_one():
    D = forms_panel(raw_panel("power", S=60))
    assert fit_cluster_structure(D, "ols", ["age", "aadt"], form="quadratic_age", **LOOSE).form == "exponential_age"
    assert fit_cluster_structure(D, "ols", ["age", "aadt"], form="age_traffic", **LOOSE).form == "power"
    assert fit_cluster_structure(D, "ols", ["age", "age_squared"], form="quadratic_age", **LOOSE).form == "quadratic_age"


@pytest.mark.parametrize("form", pj.FORMS)
@pytest.mark.parametrize("structure", list(pj.STRUCTURES))
def test_reported_coefficients_give_the_predictions_of_every_form(form, structure):
    D = forms_panel(raw_panel(form, "ar1", seed=5))
    f = fit_cluster_structure(D, structure, form=form, **{**LOOSE, "cap": True})
    i, c = D.forms.index(form), f.coefficients()
    X = (D.designs[i][:, 1:-1] * D.sds[i] + D.means[i])[:, f.kept]
    y = D.frame.psi.to_numpy() if form == "linear" else D.y
    b = c.coefficient.to_numpy()
    xb, want = X @ b[1:1 + len(f.kept)] + (0 if structure == "random_walk" else b[0]), np.full(D.n, np.nan)
    for t in np.flatnonzero(D.pos > 0):
        u = y[t - 1] - xb[t - 1]
        v = y[t - 2] - xb[t - 2] if D.pos[t] > 1 else 0
        want[t] = {"ols": xb[t], "ar1": xb[t] + f.rho1 * u, "ar2": xb[t] + f.rho1 * u + f.rho2 * v, "random_walk": y[t - 1] + b[0] + xb[t] - xb[t - 1],
                   "nur": xb[t] + f.rho1 * y[t - 1] + (1 - f.rho1) * b[-1]}[structure]
    want = np.log(np.maximum(want, 1e-6)) if form == "linear" else want
    w = D.pos > 0
    want[w] = np.minimum(np.minimum(want[w], D.y[np.flatnonzero(w) - 1]), math.log(5))
    got = pj._predict(D, f, np.arange(D.n), pj._options(D, **{**LOOSE, "cap": True}))
    assert np.allclose(got[w], want[w], atol=1e-8) and f.rss == pytest.approx(np.sum((D.y[w] - want[w]) ** 2))


def test_search_gives_clusters_their_own_forms():
    D = forms_panel(pd.concat([raw_panel("linear", S=150, seed=1), raw_panel("reciprocal", S=150, seed=2, first=150)]), blocks=5)
    k = dict(seed=2, min_observations=200, cooling_rate=.8, structures=["ols", "ar1"], cap=False, merge_split=4)
    r = PavementJointSearch(D, 2, **k).run()
    truth = D.ids >= 150
    assert max(np.mean((r.labels == 1) == truth), np.mean((r.labels == 0) == truth)) > .95 and {f.form for f in r.fits} == {"linear", "reciprocal"}
    assert r.bic == pytest.approx(PavementJointSearch.bic(r.fits, D.N)) and (np.diff(r.trace) <= 1e-9).all()
    p, w = r.predict_one_step(), D.pos > 0
    assert np.sum((D.y[w] - p[w]) ** 2) == pytest.approx(r.rss)
    assert PavementJointSearch(D, 2, forms=["power"], **k).run().bic > r.bic


def test_cross_products_of_every_form_are_updated():
    D, r = forms_panel(raw_panel(S=60)), np.random.default_rng(0)
    a = r.random(D.S) < .5
    b = a ^ (r.random(D.S) < .1)
    for i in range(len(D.forms)):
        old, new = pj._Cluster(D, b, pj._Cluster(D, a, form=i), form=i), pj._Cluster(D, b)
        assert np.allclose(old.of(i)[0], new.of(i)[0]) and np.allclose(old.of(i)[1], new.of(i)[1])


def test_null_data_keeps_the_scale_of_every_form():
    N = PavementJointSearch(forms_panel(raw_panel(S=60)), 1, min_observations=50).null_data(1)
    assert np.allclose(N.designs[N.forms.index("linear")][:, -1], np.exp(N.y)) and np.allclose(N.designs[N.forms.index("reciprocal")][:, -1], N.y)


def test_unusable_forms_are_refused():
    df = raw_panel(S=30)
    for bad in (dict(forms=("nope",)), dict(forms=()), dict(log=False), dict(traffic="nope")):
        with pytest.raises(ValueError):
            forms_panel(df, **bad)
    with pytest.raises(ValueError):
        PavementJointSearch(forms_panel(df, ("power",)), 1, forms=["linear"], min_observations=50)


def test_no_other_form_or_structure_beats_the_result_when_terms_are_dropped_from_the_full_set():
    D = forms_panel(pd.concat([raw_panel("age_traffic", S=60, seed=4, noise=.05), raw_panel("reciprocal", S=60, seed=5, noise=.05, first=60)]))
    s = PavementJointSearch(D, 2, seed=0, min_observations=100, cooling_rate=.5)
    r, eye = s.run(), np.eye(D.Q, dtype=bool)
    for k in range(2):
        C, others = pj._Cluster(D, r.labels == k), r.fits[:k] + r.fits[k + 1:]
        for code in s.cand:
            f, last = C.fit(code, np.ones(D.Q, bool), s.o), np.inf
            while f is not None and s.bic(others + [f], D.N) < last - 1e-7:
                last = s.bic(others + [f], D.N)
                assert last >= r.bic - 1e-6
                near = [g for g in (C.fit(code, np.isin(np.arange(D.Q), f.kept) & ~e, s.o) for e in eye[f.kept]) if g is not None]
                f = min(near, key=lambda g: s.bic(others + [g], D.N), default=None)
