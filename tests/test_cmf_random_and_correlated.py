"""Random and correlated coefficients in both production engines (RP, CR).

Likelihoods are checked against tensor quadrature written out here, with its own
version of the mixing transforms, and fits against known simulated truths.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import nbinom, norm, poisson

from metacountregressor import ExperimentBuilder, predict_cmf_mean
from metacountregressor import GA_CMF_AADT_JAX as G
from metacountregressor import main_hpc as hpc
from metacountregressor.cmf_agds_search import (
    CMFAGDSObjective, refit_and_report)
from metacountregressor.cmf_catalogue import conditional_cmf_from_fit
from metacountregressor.random_parameter_structure import rp_draws_correlated
from metacountregressor.search_errors import InvalidSpecificationError

DISTS = ("normal", "triangular", "uniform")


def _unit(z, dist):
    """Mixing transform of a standard normal, scaled to unit variance."""
    p = norm.cdf(z)
    if dist == "uniform":
        return np.sqrt(3) * (2 * p - 1)
    if dist == "triangular":
        return np.sqrt(6) * np.where(
            p < 0.5, np.sqrt(2 * p) - 1, 1 - np.sqrt(2 * (1 - p)))
    return z


def _grid(rho, points=81):
    """Nodes of a correlated standard-normal pair, and their probabilities."""
    axis = np.linspace(-7, 7, points)
    a, b = (m.ravel() for m in np.meshgrid(axis, axis, indexing="ij"))
    weight = norm.pdf(a) * norm.pdf(b)
    return a, rho * a + np.sqrt(1 - rho ** 2) * b, weight / weight.sum()


def _spec(upper=(), lower=(), dist="normal", rho=0.0, model="poisson",
          random=True):
    upper, lower = list(upper), list(lower)
    return {"upper": upper, "lower": lower,
            "rand_upper": [random] * len(upper),
            "rand_lower": [random] * len(lower),
            "dist_upper": [dist] * len(upper),
            "dist_lower": [dist] * len(lower),
            "model": model, "rho": rho, "group": None}


# --- two-tier engine --------------------------------------------------------

@pytest.mark.parametrize("dist, rho, model", [
    ("normal", 0.0, "poisson"), ("normal", 0.6, "nb"),
    ("normal", -0.5, "poisson"), ("triangular", 0.6, "poisson"),
    ("uniform", -0.5, "nb")])
def test_two_term_likelihood_matches_quadrature(dist, rho, model):
    x = np.array([0.5, -1.0, 1.5, 0.8, -0.3, 1.0])
    z = np.array([1.0, 0.7, -1.2, 0.4, 1.4, -0.6])
    aadt = np.array([900.0, 2500, 6000, 1500, 12000, 4000])
    y = np.array([1.0, 0, 7, 2, 5, 3])
    # alpha0, alpha[x], sigma_alpha[x], beta0, beta[z], sigma_beta[z]
    params = [-4.2, 0.2, 0.5, 0.6, 0.03, 0.05]
    theta = 0.4
    first, second, weight = _grid(rho)
    u, v = _unit(first, dist), _unit(second, dist)
    eta = (-4.2 + (0.2 + 0.5 * u[:, None]) * x
           + (0.6 + (0.03 + 0.05 * v[:, None]) * z) * np.log(aadt))
    if model == "poisson":
        density = poisson.pmf(y, np.exp(eta))
    else:
        density = nbinom.pmf(y, 1 / theta, 1 / (1 + theta * np.exp(eta)))
        params = [*params, np.log(theta)]
    expected = np.log(weight @ density).sum()

    draws = G.shape_draws(
        G.generate_draws(len(y), 20_000, 2, seed=1), [dist] * 2, rho)
    simulated = -float(G._mixed_ll(
        np.array(params), y, aadt, x[:, None], z[:, None],
        (True,), (True,), draws, model))
    assert simulated == pytest.approx(expected, abs=0.01)


def _two_random_terms(rho, n=2500, seed=2):
    """About two crashes a site: large counts need far more than 200 draws."""
    rng = np.random.default_rng(seed)
    u, e = rng.normal(size=(2, n))
    v = rho * u + np.sqrt(1 - rho ** 2) * e
    frame = pd.DataFrame({
        "AADT": np.exp(rng.normal(8.4, 0.5, n)), "LENGTH": 1.0,
        "x": rng.uniform(-1.7, 1.7, n), "w": rng.uniform(-1.7, 1.7, n)})
    eta = (-5.6 + 0.7 * np.log(frame["AADT"]) + (0.3 + 0.6 * u) * frame["x"]
           + (-0.2 + 0.5 * v) * frame["w"])
    frame["FREQ"] = rng.poisson(np.exp(eta)).astype(float)
    return frame


def test_independent_random_parameters_are_recovered():
    spec = _spec(upper=["x", "w"])
    # 200 draws overstate the first sigma here (0.70); exact integration gives
    # 0.61 and 1000 draws agree with it.
    report = refit_and_report(_two_random_terms(0.0), spec, R=1000)
    truth = {"alpha[x]": 0.3, "sigma_alpha[x]": 0.6, "alpha[w]": -0.2,
             "sigma_alpha[w]": 0.5, "beta0": 0.7}
    for name, value in truth.items():
        i = report.labels.index(name)
        estimate = float(report.result.params[i])
        if name.startswith("sigma"):
            estimate = abs(estimate)
        assert estimate == pytest.approx(value, abs=4 * report.se[i]), name
        assert report.se[i] < 0.08, name


def test_correlation_grid_finds_the_sign_and_charges_one_parameter():
    """The default grid is non-negative; a sigma's sign supplies the rest."""
    frame = _two_random_terms(-0.6, n=1500)
    objective = CMFAGDSObjective(
        frame, ["x", "w"], max_terms=2, R=80, n_hops=0, seed=0,
        allow_models=("poisson",), allow_dists=("normal",),
        allow_rho=(0.0, 0.6))
    # include x2, upper slot x2 (2 = random normal), lower x2, model, rho
    layouts = [[1, 1, 2, 2, 0, 0, 1, i] for i in range(2)]
    spec = objective.spec(layouts[1])
    assert spec["rand_upper"] == [True, True] and spec["rho"] == 0.6
    independent, correlated = (
        objective.get_fitness(v)["bic_raw"] for v in layouts)
    assert correlated < independent - 10

    report = refit_and_report(frame, spec, R=80)
    pair = ("sigma_alpha[x]", "sigma_alpha[w]")
    assert report.correlation.loc[pair] == -0.6
    # The final report counts the correlation as the search does.
    assert report.n_params == len(report.labels) + 1
    # The two fits may stop at different, nearly equal sign patterns, so allow
    # less than the 7.3 points one parameter costs here.
    assert report.bic == pytest.approx(correlated, abs=2)
    alone = refit_and_report(frame, _spec(upper=["x"]), R=20)
    assert alone.n_params == len(alone.labels)


def test_simulated_likelihood_converges_with_the_number_of_draws():
    """The error at few draws is large when counts are, and then vanishes."""
    y = np.array([60.0, 25.0, 110.0, 40.0])
    x = np.array([1.0, -1.5, 1.6, 0.7])
    params = np.array([3.6, 0.3, 0.6, 0.0])          # beta0 = 0
    u = np.linspace(-7, 7, 4001)
    eta = 3.6 + (0.3 + 0.6 * u[:, None]) * x
    weight = norm.pdf(u) / norm.pdf(u).sum()
    expected = -np.log(weight @ poisson.pmf(y, np.exp(eta))).sum()
    error = []
    for draws in (60, 20_000):
        value = float(G._mixed_ll(
            params, y, np.full(4, 5000.0), x[:, None], np.zeros((4, 0)),
            (True,), (), G.generate_draws(4, draws, 1), "poisson"))
        error.append(abs(value - expected))
    assert error[1] < 0.02 < error[0]


def test_impossible_common_correlation_is_rejected():
    z = np.random.default_rng(0).normal(size=(50_000, 1, 3))
    sample = np.corrcoef(np.asarray(G.shape_draws(z, None, -0.45))[:, 0].T)
    assert np.linalg.eigvalsh(sample).min() > 0
    np.testing.assert_allclose(sample[np.triu_indices(3, 1)], -0.45, atol=0.02)
    for rho in (-0.5, 1.0):
        with pytest.raises(InvalidSpecificationError, match="not possible"):
            G.shape_draws(z, None, rho)


def test_quadrature_report_uses_its_weights():
    frame = _two_random_terms(0.0, n=150)
    spec = _spec(upper=["x", "w"])
    report = refit_and_report(frame, spec, R=50, integration="ghq")
    p = dict(zip(report.labels, np.asarray(report.result.params)))
    first, second, weight = _grid(0.0)
    eta = (p["alpha0"] + p["beta0"] * np.log(frame["AADT"].to_numpy())
           + (p["alpha[x]"] + p["sigma_alpha[x]"] * first[:, None])
           * frame["x"].to_numpy()
           + (p["alpha[w]"] + p["sigma_alpha[w]"] * second[:, None])
           * frame["w"].to_numpy())
    expected = np.log(
        weight @ poisson.pmf(frame["FREQ"].to_numpy(), np.exp(eta))).sum()
    # Seven nodes per term, so agreement is close rather than exact.
    assert report.ll == pytest.approx(expected, abs=0.5)


@pytest.mark.parametrize("integration", ["ghq", "aghq"])
@pytest.mark.parametrize("change, reason", [
    ({"rho": 0.6}, "correlated"), ({"dist": "uniform"}, "non-normal"),
    ({"group": "region"}, "pooling group")])
def test_quadrature_refuses_what_it_would_ignore(integration, change, reason):
    frame = _two_random_terms(0.0, n=60)
    frame["region"] = np.arange(60) % 6
    group = change.get("group")
    spec = _spec(upper=["x", "w"],
                 **{k: v for k, v in change.items() if k != "group"})
    spec["group"] = group
    with pytest.raises(InvalidSpecificationError, match=reason):
        refit_and_report(frame, spec, integration=integration)


@pytest.mark.parametrize("dist", ["triangular", "uniform"])
@pytest.mark.parametrize("rho", [0.6, -0.5])
def test_expected_crashes_with_correlated_non_normal_terms(dist, rho):
    spec = _spec(upper=["x"], lower=["z"], dist=dist, rho=rho)
    params = np.array([-4.0, -0.25, 0.6, 0.65, 0.04, 0.06])
    frame = pd.DataFrame({"AADT": [900.0, 15000.0], "LENGTH": 1.0,
                          "x": [1.0, 2.0], "z": [-1.5, 2.0]})
    first, second, weight = _grid(rho, points=401)
    for i, row in frame.iterrows():
        log_a = np.log(row["AADT"])
        eta = (-4.0 + (-0.25 + 0.6 * _unit(first, dist)) * row["x"]
               + (0.65 + (0.04 + 0.06 * _unit(second, dist)) * row["z"]) * log_a)
        assert predict_cmf_mean(params, spec, frame)[i] == pytest.approx(
            weight @ np.exp(eta), rel=1e-4)


# --- mixed engine -----------------------------------------------------------

def _cholesky(sd, rho):
    return np.array([[sd[0], 0.0],
                     [rho * sd[1], sd[1] * np.sqrt(1 - rho ** 2)]])


def _packed(chol):
    """Engine layout: lower triangle by rows, diagonal on the log scale."""
    return np.array([np.log(chol[0, 0]), chol[1, 0], np.log(chol[1, 1])])


@pytest.mark.parametrize("dist, half_width", [
    ("triangular", np.sqrt(6)), ("uniform", np.sqrt(3))])
def test_correlated_marginals_do_not_depend_on_variable_order(dist, half_width):
    """Equal marginal SDs must give equal marginals, first term or second."""
    chol = _cholesky((0.8, 0.8), 0.8)
    v = np.random.default_rng(0).standard_normal((1, 2, 200_000))
    code = hpc.DIST_MAP[dist]
    engine = np.asarray(hpc.random_correlated(
        hpc.jnp.zeros(2), hpc.jnp.asarray(_packed(chol)), hpc.jnp.asarray(v),
        2, hpc.jnp.asarray([code, code])))[0]
    logged = chol.copy()
    np.fill_diagonal(logged, np.log(np.diag(chol)))
    module = rp_draws_correlated(np.zeros(2), logged, v, [dist, dist])[0]
    np.testing.assert_allclose(engine, module, atol=1e-5)
    # The engine's scale is the half-width of a bounded distribution.
    np.testing.assert_allclose(engine.std(axis=1), 0.8 / half_width, rtol=0.01)
    np.testing.assert_allclose(np.abs(engine).max(axis=1), 0.8, rtol=0.01)


@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("rho", [0.7, -0.7])
def test_mixed_engine_correlated_likelihood_matches_quadrature(dist, rho):
    frame = pd.DataFrame({
        "site": [0, 0, 1, 1, 2, 2], "y": [1, 3, 0, 2, 6, 4],
        "a": [0.5, 1.0, -1.0, 0.3, 1.2, 0.8],
        "b": [1.0, -0.4, 0.6, 1.1, 0.9, -1.0]})
    nodes = hpc.generate_halton_normal(1, 2, 40_000)[0]
    data, spec = hpc.build_model_from_manual_spec(
        frame, {"rdm_cor_terms": [f"a:{dist}", f"b:{dist}"],
                "model": "poisson"},
        id_col="site", y_col="y", standardize=False, R=nodes.shape[1],
        draws_cor=np.broadcast_to(nodes, (3, *nodes.shape)))
    spec = replace(spec, variance_reg=0.0)
    index = hpc.build_base_index(spec)
    # Two means and the three free entries of a 2 x 2 covariance matrix.
    assert np.diff(index["cor_mean"])[0] == 2 and np.diff(index["chol"])[0] == 3
    params = np.zeros(index["total_params"])
    params[index["fixed"][0]] = 0.4
    params[slice(*index["cor_mean"])] = [0.3, -0.2]
    params[slice(*index["chol"])] = _packed(_cholesky((0.6, 0.5), rho))

    half_width = {"normal": 1.0, "triangular": np.sqrt(6),
                  "uniform": np.sqrt(3)}[dist]
    first, second, weight = _grid(rho, points=161)
    u = 0.6 * _unit(first, dist) / half_width
    v = 0.5 * _unit(second, dist) / half_width
    expected = 0.0
    for _, site in frame.groupby("site"):
        eta = (0.4 + (0.3 + u[:, None]) * site["a"].to_numpy()
               + (-0.2 + v[:, None]) * site["b"].to_numpy())
        expected -= np.log(weight @ poisson.pmf(
            site["y"].to_numpy(), np.exp(eta)).prod(axis=1))
    value = float(hpc.mixed_model_loglik(hpc.jnp.asarray(params), data, spec))
    assert value == pytest.approx(expected, abs=5e-3)


@pytest.mark.parametrize("rho", [0.6, -0.6])
def test_mixed_engine_recovers_the_correlation(rho):
    rng = np.random.default_rng(17)
    sites, years = 300, 5
    effects = (_cholesky((0.6, 0.5), rho) @ rng.normal(size=(2, sites))).T
    site = np.repeat(np.arange(sites), years)
    frame = pd.DataFrame({
        "site": site, "a": rng.uniform(-1.7, 1.7, sites * years),
        "b": rng.uniform(-1.7, 1.7, sites * years)})
    frame["y"] = rng.poisson(np.exp(
        0.3 + (0.3 + effects[site, 0]) * frame["a"]
        + (-0.2 + effects[site, 1]) * frame["b"]))
    fit = ExperimentBuilder(
        df=frame, id_col="site", y_col="y").fit_manual_model(
            manual_spec={"fixed_terms": [], "rdm_terms": [],
                         "rdm_cor_terms": ["a:normal", "b:normal"],
                         "hetro_in_means": [], "dispersion": 0},
            model="poisson", R=400)
    index = fit["param_index"]
    raw = np.asarray(fit["result"].params)[slice(*index["chol"])]
    chol = np.array([[np.exp(raw[0]), 0.0], [raw[1], np.exp(raw[2])]])
    covariance = chol @ chol.T
    sd = np.sqrt(np.diag(covariance))
    assert np.linalg.eigvalsh(covariance).min() > 0
    np.testing.assert_allclose(sd, [0.6, 0.5], atol=0.12)
    assert covariance[0, 1] / sd.prod() == pytest.approx(rho, abs=0.2)


def test_reported_spread_under_a_variance_helper_is_the_engines():
    frame = pd.DataFrame({
        "ID": np.arange(12), "Y": np.arange(12) % 4,
        "a": np.linspace(-1, 1, 12), "b": np.linspace(2, 0, 12) ** 2,
        "h": np.arange(12) % 3})
    _, spec = hpc.build_model_from_manual_spec(
        frame, {"rdm_cor_terms": ["a:normal", "b:normal"],
                "hetro_in_variances": ["h"], "model": "poisson"},
        id_col="ID", y_col="Y", R=4)
    index = hpc.build_base_index(spec)
    params = np.zeros(index["total_params"])
    packed = np.array([np.log(0.4), 0.3, np.log(0.4)])
    params[slice(*index["chol"])] = packed
    params[index["hetro_var"][0] + 1] = -0.5            # loading on ``b``
    cmf = conditional_cmf_from_fit(params, spec, index, "b", "upper")
    v = np.random.default_rng(0).standard_normal((1, 2, 100_000))
    for h in (0.0, 1.5, 4.0):
        engine = np.asarray(hpc.random_correlated(
            hpc.jnp.zeros(2), hpc.jnp.asarray(packed), hpc.jnp.asarray(v), 2,
            hpc.jnp.asarray([0, 0]),
            row_log_scale=hpc.jnp.asarray([[0.0, -0.5 * h]])))
        assert cmf.sigma_at({"h": h}) == pytest.approx(
            engine[0, 1].std(), rel=0.01)
