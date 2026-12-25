"""Every random-coefficient distribution, in estimation and in prediction.

The references are SciPy's distributions and quadrature, not this package's
transforms.
"""
import contextlib
import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import gammaln, logsumexp

from metacountregressor import CMFExperimentBuilder, ExperimentBuilder, ModelConstraints
from metacountregressor import main_hpc as hpc
from metacountregressor import main_hpc_lc_patch as lc
from metacountregressor import parameter_report, random_distributions as rd
from metacountregressor import random_parameter_structure as structure

jnp = hpc.jnp
MEAN, SD = -0.3, 0.5
KINDS = list(rd.DIST_CODES)


def reference(kind, mean=MEAN, sd=SD):
    """The distribution of the coefficient, from SciPy.

    ``ppf(cdf(z))`` is the coefficient for the standard normal ``z``.
    """
    if kind == "normal":
        return stats.norm(mean, sd)
    if kind == "lognormal":
        return stats.lognorm(sd, scale=np.exp(mean))
    if kind == "triangular":
        return stats.triang(0.5, loc=mean - sd, scale=2 * sd)
    if kind == "uniform":
        return stats.uniform(mean - sd, 2 * sd)
    if kind == "truncated_normal":
        return stats.truncnorm(-mean / sd, np.inf, loc=mean, scale=sd)
    size = stats.lognorm(sd, scale=np.exp(mean))
    return SimpleNamespace(ppf=lambda u: -size.ppf(u), std=size.std,
                           mean=lambda: -size.mean())


@pytest.mark.parametrize("kind", KINDS)
def test_draws_follow_the_named_distribution(kind):
    z = np.random.default_rng(1).normal(size=(4, 2, 25))
    expected = reference(kind).ppf(stats.norm.cdf(z[:, :1]))
    code = np.array([rd.DIST_CODES[kind]])
    args = jnp.array([MEAN]), jnp.log(jnp.array([SD])), jnp.asarray(z[:, :1])
    assert np.asarray(hpc.random_independent(*args, code)) == pytest.approx(
        expected, rel=1e-9)
    # Codes that are not known until run time work too.
    assert np.asarray(hpc.jax.jit(hpc.random_independent)(
        *args, jnp.asarray(code))) == pytest.approx(expected, rel=1e-9)
    assert structure.rp_draws_independent(
        [MEAN], [np.log(SD)], z[:, :1], [kind]) == pytest.approx(expected, rel=1e-9)

    # Second of two correlated coefficients: its marginal is the same.
    lower = np.array([[0.5, 0.0], [0.3, 0.4]])
    chol = np.array([np.log(0.5), 0.3, np.log(0.4)])
    v = np.einsum("ij,njr->nir", lower, z)[:, 1] / SD
    expected = reference(kind).ppf(stats.norm.cdf(v))
    got = hpc.random_correlated(jnp.array([0.0, MEAN]), jnp.asarray(chol),
                                jnp.asarray(z), 2, np.array([0, code[0]]))
    assert np.asarray(got)[:, 1] == pytest.approx(expected, rel=1e-9)
    logged = np.diag(np.log(np.diag(lower))) + np.tril(lower, -1)
    assert structure.rp_draws_correlated(
        np.array([0.0, MEAN]), logged, z, ["normal", kind])[:, 1] == pytest.approx(
        expected, rel=1e-9)


@pytest.mark.parametrize("mean,sd", [(2.0, 0.5), (-1.0, 1.0), (-15.0, 1.0),
                                     (-21.0, 1.0), (-300.0, 2.0), (5.0, 0.01)])
def test_truncated_normal_is_accurate_and_smooth_far_from_zero(mean, sd):
    z = np.linspace(-9, 9, 6001)
    weight = stats.norm.pdf(z) / stats.norm.pdf(z).sum()
    draws = rd.truncated_normal(mean, sd, z)
    assert (draws >= 0).all() and np.isfinite(draws).all()
    centre, spread = rd.coefficient_moments("truncated_normal", mean, sd)
    assert weight @ draws == pytest.approx(centre, rel=1e-6)
    assert np.sqrt(weight @ (draws - centre) ** 2) == pytest.approx(spread, rel=1e-5)
    slope = hpc.jax.grad(lambda m: jnp.sum(
        weight * rd.truncated_normal(m, sd, jnp.asarray(z), xp=jnp)))(mean)
    step = 1e-4
    numeric = (rd.coefficient_moments("tn", mean + step, sd)[0]
               - rd.coefficient_moments("tn", mean - step, sd)[0]) / (2 * step)
    assert float(slope) == pytest.approx(numeric, rel=1e-4)


@pytest.mark.parametrize("kind", KINDS)
def test_moments_and_average_effect(kind):
    target = reference(kind)
    centre, spread = rd.coefficient_moments(kind, MEAN, SD)
    assert (centre, spread) == pytest.approx((target.mean(), target.std()), rel=1e-9)
    if kind == "lognormal":
        assert rd.mean_exponential(kind, MEAN, SD) == np.inf
    else:
        u = (np.arange(200_000) + 0.5) / 200_000
        assert rd.mean_exponential(kind, MEAN, SD) == pytest.approx(
            np.exp(target.ppf(u)).mean(), rel=1e-4)


# --- names --------------------------------------------------------------------

def _manual(**changes):
    base = dict(fixed_terms=[], rdm_terms=[], rdm_cor_terms=[], grouped_terms=[],
                hetro_in_means=[], hetro_in_variances=[], zi_terms=[],
                membership_terms=[], dispersion=0, latent_classes=1)
    return {**base, **changes}


def _panel(kind, role, n=300, years=3, seed=3):
    r = np.random.default_rng(seed)
    row = np.repeat(np.arange(n), years)
    group = row // 10
    unit = {"grouped": group, "site": row}[role]
    z = r.normal(size=unit.max() + 1)[unit]
    x = r.uniform(0.0, 1.0, len(row))
    mu = np.exp(1.0 + reference(kind).ppf(stats.norm.cdf(z)) * x)
    return pd.DataFrame({"id": row, "g": group, "x": x, "y": r.poisson(mu)})


ALIASES = [("negative_lognormal", "neglognormal"), ("tn_normal", "truncated_normal"),
           ("Truncated Normal", "truncated_normal"), ("ln_normal", "lognormal")]


@pytest.mark.parametrize("alias,name", ALIASES)
def test_other_spellings_give_the_same_model(alias, name):
    d = _panel("normal", "site", n=20)
    theta = jnp.array([0.5, MEAN, np.log(SD)])
    values = []
    for spelling in (alias, name):
        data, spec = lc.build_model_from_manual_spec(
            df=d, manual_spec=_manual(rdm_terms=[f"x:{spelling}"]), id_col="id",
            y_col="y", R=10)
        assert spec.random_ind_dists == (name,)
        values.append(float(lc.mixed_model_loglik(theta, data, spec)))
    assert values[0] == values[1]


def test_unknown_names_are_refused_instead_of_becoming_normal():
    d = _panel("normal", "site", n=10)
    manual = _manual(rdm_terms=["x:lognorml"])
    with pytest.raises(ValueError, match="lognorml"):
        lc.build_model_from_manual_spec(df=d, manual_spec=manual, id_col="id",
                                        y_col="y", R=4)
    with pytest.raises(ValueError, match="lognorml"):
        ModelConstraints().allow_random("x", distributions=["lognorml"])
    pytest.importorskip("numba")
    from metacountregressor.numba_rp import NumbaRandomCountEvaluator
    engine = NumbaRandomCountEvaluator(d, "id", "y", ["x"], {}, {}, R=4)
    with pytest.raises(ValueError, match="lognorml"):
        engine.fit_manual(manual)


@pytest.mark.parametrize("engine", ["jax", "numba-rp"])
def test_search_uses_the_distributions_that_were_asked_for(engine):
    if engine == "numba-rp":
        pytest.importorskip("numba")
    d = _panel("normal", "site", n=20).assign(w=1.0)
    constraints = ModelConstraints().allow_random(
        "x", distributions=["negative_lognormal", "truncated_normal"])
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator = ExperimentBuilder(d, id_col="id", y_col="y").build_evaluator(
            variables=["x", "w"], constraints=constraints, R=4, engine=engine,
            max_latent_classes=1)
    assert evaluator.allowed_distributions["x"] == ["neglognormal", "truncated_normal"]
    # The default list, and so the meaning of saved decisions, is unchanged.
    assert evaluator.allowed_distributions["w"] == [
        "normal", "uniform", "lognormal", "triangular", "neglognormal"]
    terms = {evaluator.build_spec(np.array([2, 0, code, 0, 0]))["rdm_terms"][0]
             for code in range(5)}
    assert terms == {"x:neglognormal", "x:truncated_normal"}


def test_cmf_search_uses_the_distributions_that_were_asked_for():
    d = _panel("normal", "site", n=20).assign(aadt=500.0, w=1.0)
    d["aadt"] += np.arange(len(d))
    constraints = ModelConstraints().allow_random("w", distributions=["lognormal"])
    with contextlib.redirect_stdout(io.StringIO()):
        _, evaluator, _ = CMFExperimentBuilder(
            d, "y", "aadt", ["x"], ["w"]).build_jax_count_evaluator(
            id_col="id", constraints=constraints, R=4)
    assert evaluator.allowed_distributions["__cmf_local__w"] == ["lognormal"]
    assert len(evaluator.allowed_distributions["x"]) == 5


# --- likelihood and prediction --------------------------------------------------

def _quadrature(d, kind, role):
    """Exact log-likelihood and mean of each row."""
    z = np.linspace(-6, 6, 601)
    log_weight = stats.norm.logpdf(z)
    log_weight -= logsumexp(log_weight)
    eta = 1.0 + np.outer(d["x"], reference(kind).ppf(stats.norm.cdf(z)))
    y = d["y"].to_numpy()[:, None]
    unit = d[{"grouped": "g", "site": "id"}[role]].to_numpy()
    ll = np.zeros((unit.max() + 1, len(z)))
    np.add.at(ll, unit, y * eta - np.exp(eta) - gammaln(y + 1))
    return logsumexp(ll + log_weight, axis=1).sum(), np.exp(eta) @ np.exp(log_weight)


@pytest.mark.parametrize("role", ["site", "grouped"])
@pytest.mark.parametrize("kind", KINDS)
def test_likelihood_and_prediction_match_quadrature(kind, role):
    d = _panel(kind, role)
    key = {"grouped": "grouped_terms", "site": "rdm_terms"}[role]
    manual = _manual(group_id_col="g", **{key: [f"x:{kind}"]})
    exact, mean = _quadrature(d, kind, role)
    data, spec = lc.build_model_from_manual_spec(
        df=d, manual_spec=manual, id_col="id", y_col="y", R=1000, standardize=False)
    theta = np.array([1.0, MEAN, np.log(SD)])
    value = -float(lc.mixed_model_loglik(
        jnp.asarray(theta), data, lc.replace(spec, variance_reg=0.0)))
    assert value == pytest.approx(exact, abs=2.5)
    if kind == "lognormal":     # E[exp(x b)] is infinite for a positive x
        with pytest.warns(RuntimeWarning, match="does not exist"):
            hpc.predict_model(theta, data, spec)
        middle = np.asarray(hpc.predict_model(theta, data, spec, level="median"))
        assert np.isfinite(middle).all()
    else:
        got = np.asarray(hpc.predict_model(theta, data, spec, n_draws=2000)).ravel()
        assert got == pytest.approx(mean, rel=0.06)
        assert got.mean() == pytest.approx(mean.mean(), rel=0.01)


def _at(fit, raw):
    """The fit evaluated at given parameters instead of the optimum."""
    return {**fit, "params": np.asarray(raw), "nll": fit["objective"](raw)}


@pytest.mark.parametrize("role", ["site", "grouped"])
@pytest.mark.parametrize("kind", KINDS)
def test_numba_engine_matches_quadrature_and_the_main_engine(kind, role):
    pytest.importorskip("numba")
    from metacountregressor.numba_rp import NumbaRandomCountEvaluator

    d = _panel(kind, role).sample(frac=1, random_state=0)
    key = {"grouped": "grouped_terms", "site": "rdm_terms"}[role]
    engine = NumbaRandomCountEvaluator(d, "id", "y", ["x"], {}, {}, R=1024,
                                       group_id_col="g", draw_method="sobol")
    fit = _at(engine.fit_manual(_manual(**{key: [f"x:{kind}"]}), maxiter=1),
              np.array([1.0, MEAN, np.log(np.expm1(SD))]))
    exact, mean = _quadrature(d, kind, role)
    assert -fit["nll"] == pytest.approx(exact, abs=2.5)
    params, data, spec = engine.to_main_engine(fit)
    assert params == pytest.approx([1.0, MEAN, np.log(SD)])
    assert float(lc.mixed_model_loglik(
        jnp.asarray(params), data, lc.replace(spec, variance_reg=0.0))
    ) == pytest.approx(fit["nll"], rel=1e-9)
    if kind != "lognormal":
        # Rows of shuffled and of new data come back in their own order.
        got = engine.predict(fit, n_draws=2000)
        assert got.index.equals(d.index)
        assert got.to_numpy() == pytest.approx(mean, rel=0.06)
        some = d.drop(columns="y").iloc[::7]
        got = engine.predict(fit, some, n_draws=2000)
        assert got.to_numpy() == pytest.approx(mean[::7], rel=0.06)


def test_numba_correlated_and_latent_class_models_match_the_main_engine():
    pytest.importorskip("numba")
    from metacountregressor.numba_rp import NumbaRandomCountEvaluator

    r = np.random.default_rng(0)
    d = _panel("normal", "grouped", n=120)
    for name in ("x2", "x3", "x4", "w", "m"):
        d[name] = r.normal(size=len(d))
    d[["w", "m"]] = d.groupby("id")[["w", "m"]].transform("first")
    engine = NumbaRandomCountEvaluator(d, "id", "y", list(d), {}, {}, R=30,
                                       group_id_col="g")
    manual = _manual(
        fixed_terms=["x4"], rdm_cor_terms=["x:truncated_normal", "x2:neglognormal"],
        grouped_terms=["x3:triangular"], hetro_in_means=["w"],
        hetro_in_variances=["m"], dispersion=1)
    width = engine._layout(manual)["total"]
    one = engine.fit_manual(manual, maxiter=0, init=r.normal(-0.5, 0.2, width))
    mixture = {**manual, "latent_classes": 2, "membership_terms": ["m"],
               "class_fixed": [["x4"], []], "hetro_in_variances": []}
    two = engine.fit_lc(mixture, maxiter=0,
                        init=r.normal(-0.5, 0.2, 2 * (width - 2) - 1 + 2))
    for fit in (one, two):
        params, data, spec = engine.to_main_engine(fit)
        assert float(lc.mixed_model_loglik(
            jnp.asarray(params), data, lc.replace(spec, variance_reg=0.0))
        ) == pytest.approx(fit["nll"], rel=1e-9)


@pytest.mark.parametrize("engine", ["jax", "numba-rp"])
@pytest.mark.parametrize("kind", ["neglognormal", "truncated_normal"])
def test_fit_recovers_the_coefficient(kind, engine):
    d = _panel(kind, "site", n=900, years=5, seed=8)
    manual = _manual(rdm_terms=[f"x:{kind}"])
    if engine == "jax":
        with contextlib.redirect_stdout(io.StringIO()):
            fit = ExperimentBuilder(d, id_col="id", y_col="y").fit_manual_model(
                manual_spec=manual, model="poisson", R=150)
        table = fit["random_effects"]
    else:
        pytest.importorskip("numba")
        from metacountregressor.numba_rp import NumbaRandomCountEvaluator
        fitter = NumbaRandomCountEvaluator(d, "id", "y", ["x"], {}, {}, R=150)
        table = fitter.summary(fitter.fit_manual(manual)).attrs["random_effects"]
    table = table.set_index("Parameter")
    target = reference(kind)
    for name, truth in (("E(x)", target.mean()), ("SD(x)", target.std())):
        row = table.loc[name]
        assert row["Std.Err"] < 0.2
        assert abs(row["Estimate"] - truth) < 3.5 * row["Std.Err"]


def test_bayesian_draws_follow_the_named_distribution():
    pm = pytest.importorskip("pymc")
    import pytensor.tensor as pt
    from metacountregressor.bayesian_model import (
        BayesianModelError, _as_term_dist, _random_draw)

    z = np.array([-2.0, -0.4, 0.0, 0.7, 2.5])
    for kind in ("lognormal", "triangular", "uniform", "neglognormal"):
        with pm.Model() as model:
            draw = _random_draw(pm, pt, "b", MEAN, SD, kind, len(z))
        got = draw.eval({model["b_latent"]: z})
        assert got == pytest.approx(reference(kind).ppf(stats.norm.cdf(z)), rel=1e-6)
    with pm.Model() as model:
        _random_draw(pm, pt, "b", MEAN, SD, _as_term_dist("x:tn_normal")[1], 2)
        value = np.array([0.2, 1.1])
        logp = pm.logp(model["b"], value).eval()
    assert logp == pytest.approx(reference("truncated_normal").logpdf(value))
    with pytest.raises(BayesianModelError, match="nrmal"):
        _as_term_dist("x:nrmal")


@pytest.mark.parametrize("role", ["ind", "cor", "group"])
@pytest.mark.parametrize("kind", KINDS)
def test_reported_mean_and_sd_use_the_units_of_the_data(kind, role):
    """Fitted on x / 4, reported for x."""
    terms = {"ind": "random_ind", "cor": "random_cor", "group": "grouped"}[role]
    spec = SimpleNamespace(**{f"{terms}_names": ("x",), f"{terms}_dists": (kind,)},
                           model="poisson")
    keys = {"ind": ("ind_mean", "ind_sd"), "cor": ("cor_mean", "chol"),
            "group": ("group_mean", "group_sd")}[role]
    index = {keys[0]: (0, 1), keys[1]: (1, 2)}
    _, kinds, values = parameter_report.random_effect_quantities(
        np.array([MEAN, np.log(SD)]), spec, index, {"x": (0.0, 4.0)})
    target = reference(kind)
    assert kinds[0] == kind
    assert np.asarray(values)[:2] == pytest.approx(
        [target.mean() / 4, target.std() / 4], rel=1e-9)
