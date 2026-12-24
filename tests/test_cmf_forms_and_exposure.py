"""Functional forms, exposure and CMFs of the two-tier model (FF01-06, EXP01-06).

The production fit is ``refit_and_report``.  Its reference is a statsmodels
Poisson GLM on a design matrix written out by hand, or numerical integration,
so an error shared by the package's own modules cannot pass.
"""
import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.integrate import quad
from scipy.stats import norm, poisson

from metacountregressor import GA_CMF_AADT_JAX as G
from metacountregressor import counterfactual_cmf, expand_forms, fit_forms
from metacountregressor import predict_cmf_mean
from metacountregressor.cmf_agds_search import (
    aadt_elasticity, refit_and_report, with_free_length)
from metacountregressor.cmf_catalogue import derive_cmf


def _spec(upper=(), lower=(), rand_upper=None, rand_lower=None,
          dist_upper=None, dist_lower=None, rho=0.0):
    upper, lower = list(upper), list(lower)
    return {
        "upper": upper, "lower": lower,
        "rand_upper": list(rand_upper or [False] * len(upper)),
        "rand_lower": list(rand_lower or [False] * len(lower)),
        "dist_upper": list(dist_upper or ["normal"] * len(upper)),
        "dist_lower": list(dist_lower or ["normal"] * len(lower)),
        "model": "poisson", "rho": rho, "group": None}


@pytest.fixture(scope="module")
def roads():
    rng = np.random.default_rng(20261224)
    n = 700
    frame = pd.DataFrame({
        "AADT": np.exp(rng.normal(8.3, 0.7, n)),
        "LENGTH": rng.uniform(0.4, 2.5, n),
        "width": rng.uniform(9.0, 13.0, n),
        "curve": rng.uniform(0.2, 6.0, n),
        "lit": rng.integers(0, 2, n).astype(float),
    })
    w = frame["width"] - 11.0
    log_mu = (-4.6 + 0.35 * w - 0.12 * w ** 2 - 0.3 * frame["lit"]
              + (0.62 + 0.03 * np.log(frame["curve"])) * np.log(frame["AADT"])
              + np.log(frame["LENGTH"]))
    frame["FREQ"] = rng.poisson(np.exp(log_mu)).astype(float)
    return frame


def _glm(frame, columns):
    """Independent maximum-likelihood fit on a hand-written design."""
    design = np.column_stack([np.ones(len(frame)), *columns])
    return sm.GLM(frame["FREQ"].to_numpy(), design, family=sm.families.Poisson(),
                  offset=np.log(frame["LENGTH"]).to_numpy()).fit(tol=1e-12)


def _fit(frame, spec, **kwargs):
    return refit_and_report(frame, spec, R=50, **kwargs)


def _assert_same_fit(report, spec, frame, reference):
    assert report.ll == pytest.approx(reference.llf, abs=1e-5)
    np.testing.assert_allclose(
        predict_cmf_mean(report, spec, frame), reference.fittedvalues, rtol=1e-4)


# --- functional forms -------------------------------------------------------

def test_ff01_linear_direct_effect(roads):
    spec = _spec(upper=["width", "lit"])
    report = _fit(roads, spec)
    log_a = np.log(roads["AADT"])
    reference = _glm(roads, [roads["width"], roads["lit"], log_a])
    _assert_same_fit(report, spec, roads, reference)
    cmf = counterfactual_cmf(report, spec, roads,
                             roads.assign(width=roads["width"] + 1.5))
    np.testing.assert_allclose(
        cmf["cmf_typical"], np.exp(1.5 * reference.params[1]), rtol=1e-4)
    # Nothing is random, so the three readings coincide.
    np.testing.assert_allclose(cmf["cmf_mean"], cmf["cmf_typical"])
    np.testing.assert_allclose(cmf["cmf_marginal"], cmf["cmf_typical"])


def test_ff02_quadratic_direct_effect_depends_on_the_starting_value(roads):
    forms = fit_forms(roads, ["width"], forms=("square",))
    data = forms.transform(roads)
    spec = _spec(upper=["width", "width__square"])
    report = _fit(data, spec)
    x = roads["width"]
    reference = _glm(roads, [x, x ** 2, np.log(roads["AADT"])])
    _assert_same_fit(report, spec, data, reference)

    wider = roads.assign(width=x + 1.0)
    cmf = counterfactual_cmf(report, spec, data, forms.transform(wider))
    b1, b2 = reference.params[1:3]
    expected = np.exp(b1 + b2 * ((x + 1.0) ** 2 - x ** 2))
    np.testing.assert_allclose(cmf["cmf_typical"], expected, rtol=1e-3)
    assert cmf["cmf_typical"].max() > 1.0 > cmf["cmf_typical"].min()


def test_ff03_logarithmic_effect_is_a_power_of_the_ratio(roads):
    forms = fit_forms(roads, ["curve"], forms=("log",))
    data = forms.transform(roads)
    spec = _spec(upper=["curve__log"])
    report = _fit(data, spec)
    reference = _glm(roads, [np.log(roads["curve"]), np.log(roads["AADT"])])
    _assert_same_fit(report, spec, data, reference)
    cmf = counterfactual_cmf(
        report, spec, data, forms.transform(roads.assign(curve=2 * roads["curve"])))
    np.testing.assert_allclose(
        cmf["cmf_typical"], 2.0 ** reference.params[1], rtol=1e-4)


def test_ff04_nonlinear_elasticity_modifier(roads):
    forms = fit_forms(roads, ["curve"], forms=("square",))
    data = forms.transform(roads)
    spec = _spec(lower=["curve", "curve__square"])
    report = _fit(data, spec)
    x, log_a = roads["curve"], np.log(roads["AADT"])
    reference = _glm(roads, [log_a, x * log_a, x ** 2 * log_a])
    _assert_same_fit(report, spec, data, reference)
    b0, b1, b2 = reference.params[1:]
    elasticity = aadt_elasticity(
        report.result.params, [], spec["lower"], [], [False, False], data)
    np.testing.assert_allclose(elasticity, b0 + b1 * x + b2 * x ** 2, rtol=1e-3)
    cmf = counterfactual_cmf(
        report, spec, data, forms.transform(roads.assign(curve=x + 0.5)))
    delta = b1 * 0.5 + b2 * ((x + 0.5) ** 2 - x ** 2)
    np.testing.assert_allclose(
        cmf["cmf_typical"], np.exp(delta * log_a), rtol=1e-3)


def test_ff05_direct_and_interaction_effect_of_one_covariate(roads):
    spec = _spec(upper=["width"], lower=["width"])
    report = _fit(roads, spec)
    log_a = np.log(roads["AADT"])
    reference = _glm(
        roads, [roads["width"], log_a, roads["width"] * log_a])
    _assert_same_fit(report, spec, roads, reference)
    delta, gamma = reference.params[1], reference.params[3]
    cmf = counterfactual_cmf(report, spec, roads,
                             roads.assign(width=roads["width"] + 1.0))
    np.testing.assert_allclose(
        cmf["cmf_typical"], np.exp(delta + gamma * log_a), rtol=1e-3)


def test_two_tier_nb2_fit_matches_an_independent_estimator(roads):
    rng = np.random.default_rng(8)
    noisy = roads.assign(FREQ=rng.poisson(
        roads["FREQ"].mean() * rng.gamma(2.0, 0.5, len(roads))
        * (roads["AADT"] / roads["AADT"].mean()) ** 0.7
        * roads["LENGTH"]).astype(float))
    spec = {**_spec(upper=["lit"], lower=["curve"]), "model": "nb"}
    report = _fit(noisy, spec)
    log_a = np.log(noisy["AADT"])
    design = np.column_stack([np.ones(len(noisy)), noisy["lit"], log_a,
                              noisy["curve"] * log_a])
    reference = sm.NegativeBinomial(
        noisy["FREQ"].to_numpy(), design,
        offset=np.log(noisy["LENGTH"]).to_numpy()).fit(
            disp=0, maxiter=2000, method="bfgs", gtol=1e-7)
    assert report.ll == pytest.approx(reference.llf, abs=1e-3)
    assert report.n_params == 5
    np.testing.assert_allclose(
        predict_cmf_mean(report, spec, noisy),
        np.exp(design @ reference.params[:4]) * noisy["LENGTH"], rtol=2e-3)


def test_ff05_derive_cmf_uses_both_tiers():
    # alpha0, alpha[x], beta0, beta[x]
    params = np.array([-5.0, 0.10, 0.70, 0.02])
    cov = np.array([[1e-2, 0, 0, 0], [0, 4e-4, 0, -4e-5],
                    [0, 0, 1e-4, 0], [0, -4e-5, 0, 9e-6]])
    args = (params, cov, ["x"], ["x"], [False], [False])
    out = derive_cmf(*args, changes={"x": 2.0}, aadt=5000.0)
    log_a = np.log(5000.0)
    assert out["cmf"] == pytest.approx(np.exp(2 * (0.10 + 0.02 * log_a)))
    variance = 4 * (4e-4 + log_a ** 2 * 9e-6 - 2 * log_a * 4e-5)
    assert out["se_log_cmf"] == pytest.approx(np.sqrt(variance))
    # The CMF depends on traffic, so leaving AADT out must not give a number.
    with pytest.raises(ValueError, match="aadt is required"):
        derive_cmf(*args, changes={"x": 2.0})
    with pytest.raises(KeyError, match="not in the fitted model"):
        derive_cmf(*args, changes={"other": 1.0}, aadt=5000.0)


def test_ff06_predictions_do_not_depend_on_standardisation(roads):
    spec = _spec(upper=["width", "lit"], lower=["curve"])
    base = _fit(roads, spec)
    # The search fits standardised columns, the refit original units.
    names = ["width", "lit", "curve"]
    _, info = G.evaluate_model(
        np.array([1, 1, 0, 0, 0, 1]), roads, names, names)
    assert info["bic"] == pytest.approx(base.bic, abs=1e-3)
    # Any change of units and origin is absorbed by the coefficients.
    rescaled = roads.assign(width=1000 * roads["width"] - 77,
                            curve=0.01 * roads["curve"] + 3)
    other = _fit(rescaled, spec)
    assert other.bic == pytest.approx(base.bic, abs=1e-3)
    np.testing.assert_allclose(predict_cmf_mean(other, spec, rescaled),
                               predict_cmf_mean(base, spec, roads), rtol=1e-3)


def test_ff06_frozen_forms_keep_the_training_constants(roads):
    options = dict(forms=("log", "square", "log1p"), include_hinge=True,
                   include_interactions=True)
    for standardise in (True, False):
        forms = fit_forms(roads, ["width", "curve"], standardise=standardise,
                          **options)
        expanded, names = expand_forms(
            roads, ["width", "curve"], standardise=standardise, **options)
        assert forms.names == names
        # Same columns as expand_forms on the training frame ...
        pd.testing.assert_frame_equal(forms.transform(roads), expanded)
        # ... the same value for a row whatever frame it arrives in ...
        pd.testing.assert_frame_equal(
            forms.transform(roads.iloc[:7]), expanded.iloc[:7])
        # ... and after a JSON round trip.
        restored = type(forms).from_dict(json.loads(json.dumps(forms.to_dict())))
        pd.testing.assert_frame_equal(restored.transform(roads), expanded)
    # Why it matters: re-expanding a scenario re-centres it, which hides the
    # shift entirely for the average site.
    shifted = roads.assign(width=roads["width"] + 1.0)
    again, _ = expand_forms(shifted, ["width"], forms=("square",))
    first, _ = expand_forms(roads, ["width"], forms=("square",))
    assert (again["width__square"] - first["width__square"]).mean() == (
        pytest.approx(0.0, abs=1e-9))
    frozen = fit_forms(roads, ["width"], forms=("square",))
    x = roads["width"]
    assert (frozen.transform(shifted)["width__square"]
            - first["width__square"]).mean() == pytest.approx(
                (2 * x.mean() + 1) / (x ** 2).std(ddof=0))
    with pytest.raises(ValueError, match="not in the dataframe"):
        frozen.transform(roads.drop(columns="width"))
    with pytest.raises(ValueError, match="not in the dataframe"):
        fit_forms(roads, ["absent"])


# --- exposure ---------------------------------------------------------------

def test_exp01_length_offset_is_applied_exactly_once(roads):
    spec = _spec(upper=["lit"])
    report = _fit(roads, spec)
    # The production likelihood equals a scipy Poisson likelihood whose mean
    # contains the length once.
    params = np.asarray(report.result.params)
    mu = roads["LENGTH"] * np.exp(
        params[0] + params[1] * roads["lit"] + params[2] * np.log(roads["AADT"]))
    assert report.ll == pytest.approx(
        poisson.logpmf(roads["FREQ"], mu).sum(), abs=1e-6)
    np.testing.assert_allclose(predict_cmf_mean(report, spec, roads), mu)
    # Restating the length unit moves the intercept and nothing else.
    metres = _fit(roads.assign(LENGTH=1000 * roads["LENGTH"]), spec)
    assert metres.ll == pytest.approx(report.ll, abs=1e-6)
    np.testing.assert_allclose(
        np.asarray(metres.result.params) - params,
        [-np.log(1000.0), 0.0, 0.0], atol=1e-4)


def test_exp02_aadt_elasticity_is_estimated_not_imposed(roads):
    spec = _spec(upper=["lit"])
    report = _fit(roads, spec)
    index = report.labels.index("beta0")
    estimate, se = report.result.params[index], report.se[index]
    truth = 0.62 + 0.03 * np.log(roads["curve"]).mean()
    assert abs(estimate - truth) < 4 * se
    assert abs(estimate - 1.0) > 6 * se      # an AADT offset would impose 1


def test_exp03_segment_length_scaling(roads):
    spec = _spec(upper=["lit"])
    report = _fit(roads, spec)
    longer = roads.assign(LENGTH=3 * roads["LENGTH"])
    np.testing.assert_allclose(
        predict_cmf_mean(report, spec, longer),
        3 * predict_cmf_mean(report, spec, roads))
    # With a free exponent the length enters as a covariate, not an offset.
    free, _ = with_free_length(roads, ["lit"])
    free_spec = _spec(upper=["lit", G.EXPOSURE_LOG_VAR])
    freed = _fit(free, free_spec)
    name = f"alpha[{G.EXPOSURE_LOG_VAR}]"
    exponent = freed.result.params[freed.labels.index(name)]
    assert abs(exponent - 1.0) < 4 * freed.se[freed.labels.index(name)]
    free_longer, _ = with_free_length(longer, ["lit"])
    np.testing.assert_allclose(
        predict_cmf_mean(freed, free_spec, free_longer),
        3 ** float(exponent) * predict_cmf_mean(freed, free_spec, free))
    with pytest.raises(ValueError, match="enters twice"):
        predict_cmf_mean(freed, free_spec, free, offset_mode="log_length")
    with pytest.raises(ValueError, match="LENGTH"):
        predict_cmf_mean(report, spec, roads.drop(columns="LENGTH"))


def _random_case():
    """A specification with random terms in both tiers, and its parameters."""
    spec = _spec(upper=["x"], lower=["z"], rand_upper=[True], rand_lower=[True])
    # alpha0, alpha[x], sigma_alpha[x], beta0, beta[z], sigma_beta[z]
    params = np.array([-4.0, -0.25, 0.4, 0.65, 0.04, 0.03])
    frame = pd.DataFrame({
        "AADT": [900.0, 4000.0, 15000.0], "LENGTH": [1.0, 0.5, 2.0],
        "x": [0.0, 1.0, 2.5], "z": [1.0, -0.5, 2.0]})
    return spec, params, frame


@pytest.mark.parametrize("level", ["typical", "population"])
def test_exp04_analytic_and_numerical_elasticity_agree(level):
    spec, params, frame = _random_case()
    step = 1e-5
    up = predict_cmf_mean(params, spec, level=level, data=frame.assign(
        AADT=frame["AADT"] * np.exp(step)))
    down = predict_cmf_mean(params, spec, level=level, data=frame.assign(
        AADT=frame["AADT"] * np.exp(-step)))
    numerical = (np.log(up) - np.log(down)) / (2 * step)
    analytic = aadt_elasticity(
        params, ["x"], ["z"], [True], [True], frame)
    np.testing.assert_allclose(analytic, 0.65 + 0.04 * frame["z"])
    if level == "population":
        # A random elasticity adds sigma^2 z^2 log(AADT) to the marginal one.
        analytic = analytic + (0.03 * frame["z"]) ** 2 * np.log(frame["AADT"])
    np.testing.assert_allclose(numerical, analytic, rtol=1e-7)


def test_exp05_cmf_is_in_physical_units(roads):
    """One lane-width change is one CMF, whether recorded in metres or feet."""
    results = []
    for unit in (1.0, 3.28084):
        frame = roads.assign(width=unit * roads["width"])
        forms = fit_forms(frame, ["width"], forms=("square",))
        spec = _spec(upper=["width", "width__square"], lower=["curve"])
        data = forms.transform(frame)
        report = _fit(data, spec)
        after = forms.transform(frame.assign(
            width=frame["width"] + 0.5 * unit, AADT=1.2 * frame["AADT"]))
        out = counterfactual_cmf(report, spec, data, after)
        np.testing.assert_allclose(
            out["crashes_after"] / out["crashes_before"], out["cmf_marginal"])
        assert out.attrs["network_cmf"] == pytest.approx(
            out["crashes_after"].sum() / out["crashes_before"].sum())
        results.append(out)
    np.testing.assert_allclose(
        results[0]["cmf_marginal"], results[1]["cmf_marginal"], rtol=1e-3)


def _shaped(z, dist):
    """The search's mixing transform, written out independently."""
    p = norm.cdf(z)
    if dist == "uniform":
        return np.sqrt(3) * (2 * p - 1)
    if dist == "triangular":
        return np.sqrt(6) * (np.sqrt(2 * p) - 1 if p < 0.5
                             else 1 - np.sqrt(2 * (1 - p)))
    return z


@pytest.mark.parametrize("dist", ["normal", "uniform", "triangular"])
def test_exp06_marginal_cmf_matches_quadrature(dist):
    spec, params, frame = _random_case()
    spec["dist_upper"] = spec["dist_lower"] = [dist]
    after = frame.assign(x=frame["x"] + 1.0)
    out = counterfactual_cmf(params, spec, frame, after)

    def expect(f):
        return quad(lambda z: f(_shaped(z, dist)) * norm.pdf(z), -9, 9,
                    points=[0.0], epsabs=1e-13, limit=200)[0]

    for i, row in frame.iterrows():
        log_a = np.log(row["AADT"])

        def mean(x):
            fixed = (-4.0 - 0.25 * x + (0.65 + 0.04 * row["z"]) * log_a
                     + np.log(row["LENGTH"]))
            return (np.exp(fixed) * expect(lambda u: np.exp(0.4 * u * x))
                    * expect(lambda u: np.exp(0.03 * u * row["z"] * log_a)))

        before_mean, after_mean = mean(row["x"]), mean(row["x"] + 1.0)
        assert out.loc[i, "crashes_before"] == pytest.approx(before_mean, rel=1e-8)
        assert out.loc[i, "cmf_marginal"] == pytest.approx(
            after_mean / before_mean, rel=1e-8)
        assert out.loc[i, "cmf_mean"] == pytest.approx(
            expect(lambda u: np.exp(-0.25 + 0.4 * u)), rel=1e-8)
    np.testing.assert_allclose(out["cmf_typical"], np.exp(-0.25))
    # Same one-unit change, different starting value: only the marginal CMF
    # moves, and the readings agree where the treatment was absent before.
    assert out["cmf_marginal"].is_monotonic_increasing
    assert out.loc[0, "cmf_marginal"] == pytest.approx(out.loc[0, "cmf_mean"])
    assert out.loc[2, "cmf_marginal"] > 1.2 * out.loc[2, "cmf_mean"]


def test_exp06_correlated_normal_coefficients_and_unsupported_cases():
    spec, params, frame = _random_case()
    spec["rho"] = 0.6
    row = frame.iloc[2]
    log_a = np.log(row["AADT"])

    grid = np.linspace(-10, 10, 2001)
    u, v = np.meshgrid(grid, grid)
    w = 0.6 * u + 0.8 * v
    factor = (np.exp(0.4 * u * row["x"] + 0.03 * w * row["z"] * log_a)
              * norm.pdf(u) * norm.pdf(v)).sum() * (grid[1] - grid[0]) ** 2
    typical = predict_cmf_mean(params, spec, frame, level="typical")
    assert predict_cmf_mean(params, spec, frame)[2] == pytest.approx(
        typical[2] * factor, rel=1e-6)

    # Correlated non-normal pairs: see test_cmf_random_and_correlated.py.  Three
    # or more have no one-factor form when the correlation is negative.
    three = _spec(upper=["x", "z", "x2"], rand_upper=[True] * 3,
                  dist_upper=["uniform"] * 3, rho=-0.3)
    with pytest.raises(NotImplementedError, match="negative correlation"):
        predict_cmf_mean([-4, 0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.6], three,
                         frame.assign(x2=1.0))
    spec["dist_upper"] = ["lognormal"]
    with pytest.raises(ValueError, match="no finite expected"):
        predict_cmf_mean(params, spec, frame)


def test_population_mean_matches_the_draws_the_likelihood_uses():
    spec, params, frame = _random_case()
    z = np.random.default_rng(5).normal(size=(400_000, 1, 2))
    u = np.asarray(G.shape_draws(z, ["normal", "normal"], 0.0))[:, 0, :]
    for i, row in frame.iterrows():
        eta = (-4.0 + (-0.25 + 0.4 * u[:, 0]) * row["x"]
               + (0.65 + (0.04 + 0.03 * u[:, 1]) * row["z"]) * np.log(row["AADT"])
               + np.log(row["LENGTH"]))
        draws = np.exp(eta)
        error = draws.std() / np.sqrt(len(draws))
        assert predict_cmf_mean(params, spec, frame)[i] == pytest.approx(
            draws.mean(), abs=5 * error + 1e-12)


def test_counterfactual_rejects_inputs_it_cannot_interpret():
    spec, params, frame = _random_case()
    with pytest.raises(ValueError, match="same rows"):
        counterfactual_cmf(params, spec, frame, frame.iloc[::-1])
    with pytest.raises(ValueError, match="parameters"):
        predict_cmf_mean(params[:-1], spec, frame)
    with pytest.raises(ValueError, match="AADT must be positive"):
        predict_cmf_mean(params, spec, frame.assign(AADT=0.0))
    with pytest.raises(ValueError, match="missing or non-finite"):
        predict_cmf_mean(params, spec, frame.assign(x=np.nan))
    with pytest.raises(ValueError, match="level"):
        predict_cmf_mean(params, spec, frame, level="average")
