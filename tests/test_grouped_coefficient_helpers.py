"""Helpers (``hetro_in_means``) shift the mean of a grouped coefficient.

    b_g = mean + loading * (average helper of the group) + SD * u_g

The references are quadrature over u_g (and each site's own effect), not this
package's likelihood.
"""
import contextlib
import importlib.util
import io
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import gammaln, logsumexp

from metacountregressor import ExperimentBuilder, main_hpc as hpc
from metacountregressor import main_hpc_lc_patch as lc
from metacountregressor import parameter_report
from metacountregressor.panel_means import group_mean

jnp = hpc.jnp
MEAN, SD, LOAD, SITE_SD = 0.4, 0.3, 0.5, 0.4
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
LOG_WEIGHTS = np.log(WEIGHTS / WEIGHTS.sum())


def _panel(groups=40, seed=0, site_sd=0.0):
    """Sites with 1 to 4 years; the helper varies within a group."""
    r = np.random.default_rng(seed)
    n = groups * 5
    row = np.repeat(np.arange(n), r.integers(1, 5, n))
    g = row % groups
    d = pd.DataFrame({"id": row, "g": g, "x": r.uniform(0, 1.5, len(row)),
                      "f": r.normal(size=len(row)),
                      "z": r.normal(size=groups)[g] + 0.5 * r.normal(size=len(row))})
    b = MEAN + LOAD * _average(d) + SD * r.normal(size=groups)[g]
    b = b + site_sd * r.normal(size=n)[row]
    d["y"] = r.poisson(np.exp(0.8 + b * d["x"]))
    return d.sample(frac=1, random_state=1).reset_index(drop=True)


def _average(d):
    return d.groupby("g")["z"].transform("mean").to_numpy()


def _manual(**changes):
    base = dict(fixed_terms=[], rdm_terms=[], rdm_cor_terms=[],
                grouped_terms=["x:normal"], hetro_in_means=["z"],
                hetro_in_variances=[], zi_terms=[], membership_terms=[],
                dispersion=0, latent_classes=1, group_id_col="g")
    return {**base, **changes}


def _build(d, manual, R=1500, **options):
    data, spec = lc.build_model_from_manual_spec(
        df=d, manual_spec=manual, id_col="id", y_col="y", R=R,
        **{"standardize": False, **options})
    return data, hpc.replace(spec, variance_reg=0.0)


def _exact(d, load, site_sd=None):
    """Log-likelihood, and the mean of each row."""
    u = NODES if site_sd is None else NODES[:, None] * SD + NODES * site_sd
    shift = SD * NODES[:, None] if site_sd is None else u
    base = 0.8 + (MEAN + load * _average(d)) * d["x"].to_numpy()
    eta = base[:, None, None] + d["x"].to_numpy()[:, None, None] * shift
    y = d["y"].to_numpy()[:, None, None]
    ll = np.zeros((d["id"].max() + 1, *eta.shape[1:]))
    np.add.at(ll, d["id"].to_numpy(), y * eta - np.exp(eta) - gammaln(y + 1))
    site = ll[..., 0] if site_sd is None else logsumexp(ll + LOG_WEIGHTS, axis=2)
    group = np.zeros((d["g"].max() + 1, len(NODES)))
    np.add.at(group, np.arange(len(site)) % len(group), site)
    mean = np.exp(eta[..., 0]) @ np.exp(LOG_WEIGHTS) if site_sd is None else None
    return logsumexp(group + LOG_WEIGHTS, axis=1).sum(), mean


def _standalone():
    """``main_hpc`` without the functions the patch module installs."""
    name = "metacountregressor._grouped_helper_copy"
    if name not in sys.modules:
        found = importlib.util.spec_from_file_location(name, hpc.__file__)
        sys.modules[name] = importlib.util.module_from_spec(found)
        found.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def test_group_mean_ignores_padding():
    values = np.array([[[1.0], [3.0]], [[5.0], [0.0]], [[7.0], [9.0]]])
    mask = np.array([[1, 1], [1, 0], [1, 1]])
    got = group_mean(values, mask, np.array([1, 1, 0]))
    assert got.tolist() == [[8.0], [3.0]]


@pytest.mark.parametrize("load", [0.0, LOAD])
def test_likelihood_matches_quadrature(load):
    d = _panel()
    exact, _ = _exact(d, load)
    theta = jnp.array([0.8, MEAN, np.log(SD), load])
    data, spec = _build(d, _manual())
    assert parameter_report.parameter_names(spec) == [
        "__INTERCEPT__", "group_mean(x)", "group_sd(x)", "hetro_group(x|z)"]
    assert -float(lc.mixed_model_loglik(theta, data, spec)) == pytest.approx(
        exact, abs=0.5)

    alone = _standalone()
    data, spec = alone.build_model_from_manual_spec(
        df=d, manual_spec=_manual(), id_col="id", y_col="y", R=1500,
        standardize=False)
    spec = alone.replace(spec, variance_reg=0.0)
    assert -float(alone.mixed_model_loglik(theta, data, spec)) == pytest.approx(
        exact, abs=0.5)


def test_likelihood_with_site_effects_matches_quadrature():
    d = _panel(site_sd=SITE_SD).assign(x_site=lambda t: t["x"])
    exact, _ = _exact(d, LOAD, SITE_SD)
    data, spec = _build(d, _manual(rdm_terms=["x_site:normal"]), R=800)
    names = parameter_report.parameter_names(spec)
    values = {"__INTERCEPT__": 0.8, "sd(x_site)": np.log(SITE_SD),
              "group_mean(x)": MEAN, "group_sd(x)": np.log(SD),
              "hetro_group(x|z)": LOAD}
    theta = jnp.array([values.get(n, 0.0) for n in names])
    assert -float(lc.mixed_model_loglik(theta, data, spec)) == pytest.approx(
        exact, abs=2.0)


def test_prediction_uses_the_helper():
    d = _panel()
    _, mean = _exact(d, LOAD)
    data, spec = _build(d, _manual())
    got = np.asarray(hpc.predict_model(
        np.array([0.8, MEAN, np.log(SD), LOAD]), data, spec, n_draws=2000))
    order = np.argsort(d["id"].to_numpy(), kind="stable")
    assert got[np.asarray(data["mask"]).reshape(got.shape) > 0] == pytest.approx(
        mean[order], rel=0.03)


def test_fit_recovers_the_loading_in_raw_units():
    d = _panel(groups=150, seed=5)
    d["z"] = 20 + 4 * d["z"]                 # loading per raw unit: LOAD / 4
    builder = ExperimentBuilder(d, id_col="id", y_col="y", group_id_col="g")
    fits = {}
    for helpers in ([], ["z"]):
        with contextlib.redirect_stdout(io.StringIO()):
            fits[len(helpers)] = builder.fit_manual_model(
                manual_spec=_manual(hetro_in_means=helpers), model="poisson", R=150)
    fit = fits[1]
    value, se = (fit[k]["hetro_group(x|z)"] for k in ("params", "bse"))
    assert se < 0.03 and abs(value - LOAD / 4) < 3.5 * se
    # Without its helper the model must explain the same spread by the SD.
    assert fits[0]["params"]["group_sd(x)"] > fit["params"]["group_sd(x)"] + 0.1
    assert fit["summary"]["bic"] < fits[0]["summary"]["bic"] - 20
    # E(x) is at the average helper over the observed rows.
    table = fit["random_effects"].set_index("Parameter")
    expected = fit["params"]["group_mean(x)"] + value * d["z"].mean()
    assert table.loc["E(x) by group", "Estimate"] == pytest.approx(expected, rel=1e-6)


def test_missing_group_averages_are_an_error():
    data, spec = _build(_panel(groups=6), _manual(), R=4)
    del data["Xh_group"]
    with pytest.raises(ValueError, match="Xh_group"):
        lc.mixed_model_loglik(jnp.zeros(4), data, spec)


# --- numba-rp ------------------------------------------------------------------

def _numba(d, R):
    pytest.importorskip("numba")
    from metacountregressor.numba_rp import NumbaRandomCountEvaluator
    return NumbaRandomCountEvaluator(d, "id", "y", list(d), {}, {}, R=R,
                                     group_id_col="g", draw_method="sobol")


def _same_likelihood(engine, fit):
    params, data, spec = engine.to_main_engine(fit)
    assert float(lc.mixed_model_loglik(
        jnp.asarray(params), data, hpc.replace(spec, variance_reg=0.0))
    ) == pytest.approx(fit["nll"], rel=1e-9)


def test_numba_engine_matches_quadrature_and_the_main_engine():
    d = _panel()
    engine = _numba(d, 1024)
    fit = engine.fit_manual(_manual(), maxiter=1)
    assert fit["param_names"][-1] == "gamma_g_zxx"
    raw = np.array([0.8, MEAN, np.log(np.expm1(SD)), LOAD])
    fit = {**fit, "params": raw, "nll": fit["objective"](raw)}
    exact, mean = _exact(d, LOAD)
    assert -fit["nll"] == pytest.approx(exact, abs=0.5)
    _same_likelihood(engine, fit)
    assert engine.predict(fit, n_draws=2000).to_numpy() == pytest.approx(
        mean, rel=0.03)
    table = engine.summary({**fit, "cov": np.eye(4)})
    assert table["Parameter"].tolist()[-1] == "hetro_group(x|z)"
    random = table.attrs["random_effects"].set_index("Parameter")["Estimate"]
    assert random["E(x) by group"] == pytest.approx(MEAN + LOAD * d["z"].mean())


def test_numba_engine_matches_with_every_block_and_latent_classes():
    d = _panel(groups=20).assign(
        w=lambda t: t["f"] ** 2, x2=lambda t: t["x"] ** 2, x3=lambda t: t["x"] - 1,
        v=lambda t: t["z"] * t["f"], m=lambda t: t["z"] - t["f"])
    engine = _numba(d, 24)
    manual = _manual(
        fixed_terms=["f"], rdm_terms=["x2:normal"], hetro_in_means=["z", "w"],
        grouped_terms=["x:normal", "x3:truncated_normal"],
        hetro_in_variances=["v"], dispersion=1)
    r = np.random.default_rng(3)
    total = engine._layout(manual)["total"]
    _same_likelihood(engine, engine.fit_manual(
        manual, maxiter=1, init=r.normal(-0.3, 0.2, total)))
    mixture = {**manual, "latent_classes": 2, "membership_terms": ["m"]}
    _same_likelihood(engine, engine.fit_lc(
        mixture, maxiter=1, init=r.normal(-0.3, 0.2, 2 * total + 2)))


# --- other users of the loadings ---------------------------------------------------

def test_bayesian_model_shifts_grouped_means_and_sds():
    pytest.importorskip("pymc")
    from metacountregressor.bayesian_model import build_bayesian_model

    d = _panel(groups=12).assign(w=lambda t: t["f"])
    spec = _manual(model="poisson", hetro_in_variances=["w"])
    model = build_bayesian_model(
        {"family": "count", "model_spec": spec}, df=d, id_col="id", y_col="y",
        group_id_col="g").model
    b = np.random.default_rng(1).normal(size=12)
    load, spread = 0.7, -0.4
    sizes = {"random_mean": [MEAN], "random_sd": [SD],
             "random_mean_heterogeneity": [[load]],
             "random_var_heterogeneity": [[spread]], "random_group_x": b}
    given = {model[k]: np.asarray(v, dtype=float) for k, v in sizes.items()}
    inputs = {v: given[v] for v in given}
    logp = model.logp(vars=model["random_group_x"], sum=True, jacobian=False)
    replace = {model.rvs_to_values[v]: (np.log(x) if v is model["random_sd"] else x)
               for v, x in inputs.items()}
    averages = d.groupby("g")[["z", "w"]].mean()
    expected = stats.norm.logpdf(
        b, MEAN + load * averages["z"], SD * np.exp(spread * averages["w"])).sum()
    assert float(logp.eval(replace)) == pytest.approx(expected)


def test_parameter_names_stay_aligned_in_diagnostics():
    from metacountregressor.experiment_package import _var_of_param

    assert _var_of_param("hetro_group(x|z)") == "x"
    assert _var_of_param("hetro_var(x|z)") == "x"

    from metacountregressor.adaptive_search import IdentifiabilityChecker

    _, spec = _build(_panel(groups=6), _manual(dispersion=1), R=4)
    spec = hpc.replace(spec, model="nb")
    theta = np.arange(1.0, 6.0) / 10
    checked = IdentifiabilityChecker().check(
        theta, lambda p: jnp.sum((p - theta) ** 2), spec)
    estimates = {d.name: d.estimate for d in checked["diagnostics"]}
    assert estimates["x:heterogeneity_group_mean(z)"] == pytest.approx(0.4)
    assert estimates["dispersion"] == pytest.approx(0.5)
