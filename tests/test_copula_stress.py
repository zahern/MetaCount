"""High-precision and stress tests for bivariate copula NB (issue #29).

Documented tolerances
---------------------
* Log-CDF against mpmath (60 decimal digits): absolute error <= 1e-8 on
  the tested grid, including rare negative Gaussian lower tails.
* Joint cell log-probabilities against mpmath: absolute error <= 1e-8 on
  moderate and large-count cells.
* Normalization over a truncated NB support: ``|sum p - 1| <= 1e-8``.
  The omitted marginal tail is below 1e-12 for the chosen parameters.
* NB tail log-CDF against mpmath: absolute error <= 1e-10.
* IFM vs joint MLE: the joint maximized log-likelihood must be at least
  the IFM log-likelihood minus 1e-6 on identical samples and margins.
* A valid fit has zero floored cell masses, zero non-positive masses and
  zero interior CDF underflows. Unrepresentable tails must be flagged
  invalid instead of silently accepted.

All fixtures are synthetic and make no empirical claim.
"""
import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")
mp = pytest.importorskip("mpmath")

import jax

from metacountregressor import bivariate_copula as bc
from metacountregressor import compare_ifm_vs_joint_mle


# ---------------------------------------------------------------------------
# High-precision references (mpmath)
# ---------------------------------------------------------------------------

def _nb_cdf_ref(y, mu, alpha):
    y = mp.mpf(y)
    if y < 0:
        return mp.mpf(0)
    mu = mp.mpf(mu)
    alpha = mp.mpf(alpha)
    r = 1 / alpha
    p = r / (r + mu)
    return mp.betainc(r, y + 1, 0, p, regularized=True)


def _normal_cdf_ref(u, v, rho):
    u = mp.mpf(u)
    v = mp.mpf(v)
    rho = mp.mpf(rho)
    if abs(rho) < mp.mpf("1e-50"):
        return u * v
    x = mp.sqrt(2) * mp.erfinv(2 * u - 1)
    y = mp.sqrt(2) * mp.erfinv(2 * v - 1)
    root = mp.sqrt(1 - rho * rho)
    lower = min(mp.mpf(-40), x - 40)
    pts = [lower]
    for d in (20, 10, 5, 2, 1, 0.5, 0.2, 0.05, 0.01):
        q = x - d
        if lower < q < x:
            pts.append(q)
    q = mp.mpf(0)
    if lower < q < x:
        pts.append(q)
    pts = sorted(set(pts))
    if not pts or pts[-1] < x:
        pts.append(x)

    def integrand(t):
        return mp.npdf(t) * mp.ncdf((y - rho * t) / root)

    return mp.quad(integrand, pts)


def _copula_cdf_ref(copula, u, v, param):
    u = mp.mpf(u)
    v = mp.mpf(v)
    th = mp.mpf(param)
    if copula == "frank":
        if abs(th) < mp.mpf("1e-50"):
            return u * v
        return -mp.log1p(
            mp.expm1(-th * u) * mp.expm1(-th * v) / mp.expm1(-th)
        ) / th
    if copula == "normal":
        return _normal_cdf_ref(u, v, th)
    if copula == "kimeldorf":
        if abs(th) < mp.mpf("1e-50"):
            return u * v
        return (u ** (-th) + v ** (-th) - 1) ** (-1 / th)
    if copula == "joe":
        if abs(th - 1) < mp.mpf("1e-50"):
            return u * v
        a = (1 - u) ** th
        b = (1 - v) ** th
        return 1 - (a + b - a * b) ** (1 / th)
    if copula == "gumbel":
        if abs(th - 1) < mp.mpf("1e-50"):
            return u * v
        a = (-mp.log(u)) ** th
        b = (-mp.log(v)) ** th
        return mp.exp(-(a + b) ** (1 / th))
    raise ValueError(copula)


def _model_param(copula, rho_u):
    rho_u = float(rho_u)
    if copula == "frank":
        return rho_u
    if copula == "normal":
        return np.tanh(rho_u)
    if copula == "kimeldorf":
        return max(np.exp(rho_u) - 1.0, -0.999)
    return 1.0 + np.exp(rho_u)


def _cell_logp_ref(y1, y2, mu1, mu2, alpha1, alpha2, copula, param):
    f1 = _nb_cdf_ref(y1, mu1, alpha1)
    f1m = _nb_cdf_ref(y1 - 1, mu1, alpha1)
    f2 = _nb_cdf_ref(y2, mu2, alpha2)
    f2m = _nb_cdf_ref(y2 - 1, mu2, alpha2)
    c = lambda u, v: _copula_cdf_ref(copula, u, v, param)
    mass = c(f1, f2) - c(f1m, f2) - c(f1, f2m) + c(f1m, f2m)
    return mp.log(mass)


def _package_cell_logp(y1, y2, mu1, mu2, alpha1, alpha2, copula, rho_u):
    params = jnp.array([np.log(mu1), np.log(mu2), rho_u], dtype=jnp.float64)
    return float(bc.bivariate_copula_loglik(
        jnp.array([float(y1)]), jnp.array([float(y2)]),
        jnp.ones((1, 1)), jnp.ones((1, 1)),
        jnp.zeros(1), jnp.zeros(1), params,
        copula=copula, alpha_1=alpha1, alpha_2=alpha2,
    ))


# ---------------------------------------------------------------------------
# High-precision reference checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "copula,param,pairs",
    [
        ("frank", 1.5, [(1e-4, 0.3), (0.2, 0.7), (0.5, 0.5), (0.999, 0.999)]),
        ("frank", -2.0, [(0.001, 0.001), (0.05, 0.6), (0.8, 0.4)]),
        ("normal", 0.6, [(1e-4, 0.3), (0.2, 0.7), (0.5, 0.5), (0.999, 0.999)]),
        ("normal", -0.9, [(1e-6, 1e-6), (1e-4, 0.2), (0.3, 0.9), (0.999, 0.999)]),
        ("kimeldorf", 0.8, [(1e-4, 0.3), (0.2, 0.7), (0.5, 0.5), (0.999, 0.999)]),
        ("kimeldorf", -0.5, [(0.5, 0.5), (0.8, 0.4), (0.9, 0.9), (0.999, 0.999)]),
        ("kimeldorf", 1e-7, [(0.1, 0.2), (0.5, 0.9)]),
        ("joe", 1.8, [(1e-4, 0.3), (0.2, 0.7), (0.5, 0.5), (0.999, 0.999)]),
        ("joe", 6.0, [(0.01, 0.02), (0.1, 0.4), (0.8, 0.9)]),
        ("gumbel", 1.7, [(1e-4, 0.3), (0.2, 0.7), (0.5, 0.5), (0.999, 0.999)]),
        ("gumbel", 5.0, [(0.01, 0.02), (0.1, 0.4), (0.8, 0.9)]),
    ],
)
def test_high_precision_log_cdf_all_families(copula, param, pairs):
    fn = bc.COPULA_LOGS[copula]
    for u, v in pairs:
        got = float(fn(jnp.asarray(u), jnp.asarray(v), jnp.asarray(param)))
        c_ref = _copula_cdf_ref(copula, u, v, param)
        expected = float(mp.log(c_ref))
        assert abs(got - expected) <= 1e-8, (
            f"{copula} param={param} u={u} v={v}: {got} vs {expected}"
        )


@pytest.mark.parametrize(
    "y,mu,alpha",
    [(5000, 5000, 0.1), (20000, 5000, 0.1), (20000, 5000, 0.2)],
)
def test_high_precision_nb_tail_log_cdf(y, mu, alpha):
    got = float(bc.nb_log_cdf(
        jnp.asarray(float(y)), jnp.asarray(float(mu)), jnp.asarray(alpha)
    ))
    expected = float(mp.log(_nb_cdf_ref(y, mu, alpha)))
    assert abs(got - expected) <= 1e-10


@pytest.mark.parametrize("copula", ["frank", "normal", "kimeldorf"])
def test_high_precision_cell_log_probabilities_negative_dependence(copula):
    rho_u = -0.6
    param = _model_param(copula, rho_u)
    cells = [
        (1, 2, 2.0, 1.5, 0.5, 0.6),
        (3, 2, 2.0, 1.5, 0.5, 0.6),
    ]
    for y1, y2, mu1, mu2, alpha1, alpha2 in cells:
        got = _package_cell_logp(
            y1, y2, mu1, mu2, alpha1, alpha2, copula, rho_u
        )
        expected = float(_cell_logp_ref(
            y1, y2, mu1, mu2, alpha1, alpha2, copula, param
        ))
        assert abs(got - expected) <= 1e-8, (
            f"{copula} negative rho cell=({y1},{y2}): {got} vs {expected}"
        )


@pytest.mark.parametrize("copula", bc.SUPPORTED_COPULAS)
def test_high_precision_cell_log_probabilities(copula):
    rho_u = 0.6
    param = _model_param(copula, rho_u)
    cells = [
        (0, 0, 1.2, 0.9, 0.15, 0.2),
        (2, 3, 1.2, 0.9, 0.15, 0.2),
        (5000, 4000, 5000, 4000, 0.1, 0.15),
    ]
    for y1, y2, mu1, mu2, alpha1, alpha2 in cells:
        got = _package_cell_logp(
            y1, y2, mu1, mu2, alpha1, alpha2, copula, rho_u
        )
        expected = float(_cell_logp_ref(
            y1, y2, mu1, mu2, alpha1, alpha2, copula, param
        ))
        assert abs(got - expected) <= 1e-8, (
            f"{copula} cell=({y1},{y2}): {got} vs {expected}"
        )


def _normalization_sum(copula, rho_u, mu1=1.2, mu2=0.9,
                       alpha1=0.15, alpha2=0.2, kmax=26):
    p = jnp.array([np.log(mu1), np.log(mu2), rho_u], dtype=jnp.float64)
    ones = jnp.ones((1, 1))
    zero = jnp.zeros(1)
    grid = np.arange(kmax, dtype=float)
    Y1, Y2 = np.meshgrid(grid, grid, indexing="ij")
    Y1f = jnp.asarray(Y1.ravel())
    Y2f = jnp.asarray(Y2.ravel())

    def cell_logp(y1, y2):
        return bc.bivariate_copula_loglik(
            jnp.array([y1]), jnp.array([y2]),
            ones, ones, zero, zero, p,
            copula=copula, alpha_1=alpha1, alpha_2=alpha2,
        )

    logp = jax.vmap(cell_logp)(Y1f, Y2f)
    return float(jnp.sum(jnp.exp(logp)))


@pytest.mark.parametrize("copula", bc.SUPPORTED_COPULAS)
def test_cell_probabilities_normalize_to_one(copula):
    total = _normalization_sum(copula, 0.6)
    assert abs(total - 1.0) <= 1e-8, f"{copula}: normalization sum {total}"


# ---------------------------------------------------------------------------
# IFM vs joint MLE on identical samples and margins
# ---------------------------------------------------------------------------

def _normal_copula_nb_sample(seed=42, n=240, rho=0.55,
                             beta1=(0.3, 0.4), beta2=(0.2, -0.25),
                             alpha1=0.6, alpha2=0.8):
    from scipy.stats import nbinom, norm

    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    z1 = rng.standard_normal(n)
    z2 = rho * z1 + np.sqrt(1.0 - rho**2) * rng.standard_normal(n)
    u1 = norm.cdf(z1)
    u2 = norm.cdf(z2)
    mu1 = np.exp(x @ np.asarray(beta1))
    mu2 = np.exp(x @ np.asarray(beta2))
    p1 = 1.0 / (1.0 + alpha1 * mu1)
    p2 = 1.0 / (1.0 + alpha2 * mu2)
    y1 = nbinom.ppf(u1, 1.0 / alpha1, p1).astype(float)
    y2 = nbinom.ppf(u2, 1.0 / alpha2, p2).astype(float)
    return y1, y2, x, np.zeros(n)


def test_ifm_vs_joint_mle_on_identical_margins():
    y1, y2, x, off = _normal_copula_nb_sample()
    df, fits = compare_ifm_vs_joint_mle(
        y1, y2, x, x, off, off,
        copula="normal",
        feature_names_1=["const", "x"],
        feature_names_2=["const", "x"],
        n_iter=150, n_starts=1, on_failure="raise",
    )
    ifm, joint = fits["ifm"], fits["joint"]
    assert list(df["estimator"]) == ["IFM (margins fixed)", "Joint MLE"]
    assert set(fits) == {"ifm", "joint"}
    assert df.loc[0, "loglik_gain_vs_ifm"] == 0.0
    assert df.loc[1, "loglik_gain_vs_ifm"] == pytest.approx(
        joint.loglik - ifm.loglik, rel=1e-12, abs=1e-10
    )
    assert ifm.converged and joint.converged
    assert ifm.numerical_health["valid"]
    assert joint.numerical_health["valid"]
    assert ifm.loglik == pytest.approx(
        ifm.numerical_health["loglik"], rel=1e-9, abs=1e-6
    )
    assert joint.loglik >= ifm.loglik - 1e-6
    assert ifm.k == joint.k == 2 + 2 + 3
    assert df["k"].tolist() == [7, 7]

    # IFM holds the univariate NB margins fixed.
    margin1 = bc.fit_univariate_nb(y1, x, off)
    margin2 = bc.fit_univariate_nb(y2, x, off)
    assert np.allclose(ifm.coef_1, margin1["coef"], rtol=0.0, atol=1e-10)
    assert np.allclose(ifm.coef_2, margin2["coef"], rtol=0.0, atol=1e-10)
    assert ifm.alpha_1 == pytest.approx(margin1["alpha"], rel=1e-10)
    assert ifm.alpha_2 == pytest.approx(margin2["alpha"], rel=1e-10)
    assert ifm.extra["estimator"] == "ifm"
    assert joint.extra["estimator"] == "joint"

    # Both recover positive dependence and finite standard errors.
    assert 0.25 < ifm.rho < 0.8
    assert 0.25 < joint.rho < 0.8
    assert np.isfinite(ifm.se_rho) and ifm.se_rho > 0.0
    assert np.isfinite(joint.se_rho) and joint.se_rho > 0.0
    assert all(np.isfinite(v) for v in ifm.se_1)
    assert all(np.isfinite(v) for v in joint.se_2)
    assert np.isfinite(ifm.extra["se_log_alpha_1"])
    assert np.isfinite(joint.extra["se_log_alpha_2"])


def test_estimation_option_validation():
    y1, y2, x, off = _normal_copula_nb_sample(n=20)
    with pytest.raises(ValueError, match="estimation"):
        bc.fit_copula_bivariate_nb(
            y1, y2, x, x, off, off, estimation="bogus",
        )
    with pytest.raises(ValueError, match="marginal alphas"):
        bc.fit_copula_bivariate_nb(
            y1, y2, x, x, off, off, estimation="ifm", alpha_1=0.5,
        )
    with pytest.raises(ValueError, match="requires method='scipy-lbfgsb'"):
        bc.fit_copula_bivariate_nb(
            y1, y2, x, x, off, off, estimation="joint",
            method="jax-bfgs",
        )
    with pytest.raises(ValueError, match="requires method='scipy-lbfgsb'"):
        compare_ifm_vs_joint_mle(
            y1, y2, x, x, off, off, method="jax-bfgs",
        )
    with pytest.raises(ValueError, match="marginal alphas"):
        bc.BivariateCopulaNB("normal").fit(
            y1, y2, x, x, off, off, estimation="joint", alpha_2=0.5,
        )


# ---------------------------------------------------------------------------
# Zero inflation, large counts and extreme tails
# ---------------------------------------------------------------------------

def _copula_sample(seed, n, mu1, mu2, alpha1, alpha2, rho,
                   zero_prob=0.0):
    from scipy.stats import nbinom, norm

    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal(n)
    z2 = rho * z1 + np.sqrt(1.0 - rho**2) * rng.standard_normal(n)
    u1 = norm.cdf(z1)
    u2 = norm.cdf(z2)
    p1 = 1.0 / (1.0 + alpha1 * mu1)
    p2 = 1.0 / (1.0 + alpha2 * mu2)
    y1 = nbinom.ppf(u1, 1.0 / alpha1, p1).astype(float)
    y2 = nbinom.ppf(u2, 1.0 / alpha2, p2).astype(float)
    if zero_prob:
        mask = rng.random(n) < zero_prob
        y1[mask] = 0.0
        y2[mask] = 0.0
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    return y1, y2, x, np.zeros(n)


def _positive_dependence(copula, rho):
    if copula in ("joe", "gumbel"):
        return rho > 1.0
    return rho > 0.0


@pytest.mark.parametrize("copula", bc.SUPPORTED_COPULAS)
def test_zero_inflated_copula_fits_are_valid(copula):
    y1, y2, x, off = _copula_sample(
        seed=101, n=200, mu1=0.8, mu2=0.6,
        alpha1=0.8, alpha2=0.8, rho=0.5, zero_prob=0.45,
    )
    fit = bc.fit_copula_bivariate_nb(
        y1, y2, x, x, off, off, copula=copula,
        n_iter=80, n_starts=1, on_failure="ignore",
    )
    health = fit.numerical_health
    assert fit.converged
    assert health["valid"] is True
    assert health["floored_cell_mass"] == 0
    assert health["nonpositive_cell_mass"] == 0
    assert health["cdf_underflow_cells"] == 0
    assert health["cdf_overflow_cells"] == 0
    assert health["min_cell_mass"] > 0.0
    assert _positive_dependence(copula, fit.rho)


@pytest.mark.parametrize("copula", bc.SUPPORTED_COPULAS)
def test_large_count_tail_fits_are_valid(copula):
    y1, y2, x, off = _copula_sample(
        seed=4, n=200, mu1=5000.0, mu2=4000.0,
        alpha1=0.1, alpha2=0.15, rho=0.6,
    )
    fit = bc.fit_copula_bivariate_nb(
        y1, y2, x, x, off, off, copula=copula,
        n_iter=80, n_starts=1, on_failure="ignore",
    )
    health = fit.numerical_health
    assert fit.converged
    assert health["valid"] is True
    assert health["floored_cell_mass"] == 0
    assert health["nonpositive_cell_mass"] == 0
    assert health["cdf_underflow_cells"] == 0
    assert health["cdf_overflow_cells"] == 0
    assert health["min_cell_mass"] > 0.0
    assert _positive_dependence(copula, fit.rho)


@pytest.mark.parametrize("copula", bc.SUPPORTED_COPULAS)
def test_extreme_large_count_tail_is_flagged_invalid(copula):
    n = 8
    y = np.full(n, 50000.0)
    x = np.ones((n, 1))
    off = np.zeros(n)
    params = np.array([np.log(5000.0), np.log(5000.0), 0.5])
    health = bc.copula_cell_health(
        y, y, x, x, off, off, params,
        copula=copula, alpha_1=0.2, alpha_2=0.2,
    )
    assert health["cdf_overflow_cells"] > 0
    assert health["floored_cell_mass"] > 0
    assert health["valid"] is False


def test_converged_extreme_tail_fit_raises():
    rng = np.random.default_rng(7)
    n = 30
    x = np.column_stack([np.ones(n), rng.standard_normal(n)])
    y1 = rng.poisson(2.0, n).astype(float)
    y2 = rng.poisson(1.5, n).astype(float)
    y1[-1] = 50000.0
    y2[-1] = 50000.0
    off = np.zeros(n)
    with pytest.raises(RuntimeError, match="numerically invalid"):
        bc.fit_copula_bivariate_nb(
            y1, y2, x, x, off, off,
            copula="frank", alpha_1=0.2, alpha_2=0.2,
            n_iter=80, n_starts=1, on_failure="raise",
        )
