"""Group-level and site-level random coefficients in the same count model.

The simulated likelihood is compared with quadrature of the two-level integral

    L_j = int prod_{i in j} [ int f(y_i | u, v) phi(v) dv ] phi(u) du

which needs no simulation, so an error in the simulator cannot hide.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln, logsumexp

jax = pytest.importorskip("jax")

from metacountregressor import main_hpc as hpc
from metacountregressor import main_hpc_lc_patch as lc

B0, B1, B2, SD_SITE, B3, SD_GROUP = -0.5, 0.3, 0.2, 0.5, 0.4, 0.4
ALPHA = 0.5


def _panel(rows_per_group, groups=30, seed=5, model="poisson"):
    r = np.random.default_rng(seed)
    n = groups * rows_per_group
    g = np.repeat(np.arange(groups), rows_per_group)
    u, v = r.normal(size=groups), r.normal(size=n)
    d = pd.DataFrame({"id": np.arange(n), "g": g, "x1": r.uniform(-1, 1, n),
                      "x2": r.uniform(-1, 1, n), "x3": r.uniform(-1, 1, n)})
    mu = np.exp(B0 + B1 * d.x1 + (B2 + SD_SITE * v) * d.x2
                + (B3 + SD_GROUP * u[g]) * d.x3)
    if model == "nb":
        mu = mu * r.gamma(1 / ALPHA, ALPHA, n)
    d["y"] = r.poisson(mu)
    return d


def _logpmf(y, eta, model):
    if model == "poisson":
        return y * eta - np.exp(eta) - gammaln(y + 1)
    k, mu = 1 / ALPHA, np.exp(eta)
    return (gammaln(y + k) - gammaln(k) - gammaln(y + 1)
            + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu)))


def _exact(d, sd_site=SD_SITE, model="poisson"):
    x, w = np.polynomial.hermite_e.hermegauss(30)
    w = w / w.sum()
    u = np.linspace(-7, 7, 561)
    log_u = -0.5 * u ** 2 - 0.5 * np.log(2 * np.pi) + np.log(u[1] - u[0])
    total = 0.0
    for _, k in d.groupby("g"):
        base = (B0 + B1 * k.x1 + B2 * k.x2 + B3 * k.x3).to_numpy()
        s = np.zeros(len(u))
        for e, x2, x3, y in zip(base, k.x2, k.x3, k.y):
            eta = e + SD_GROUP * x3 * u[:, None] + sd_site * x2 * x[None, :]
            s += logsumexp(_logpmf(y, eta, model), b=w, axis=1)
        total += logsumexp(s + log_u)
    return total


def _build(d, R, site_role="rdm_terms", model="poisson"):
    ms = dict(fixed_terms=["x1"], rdm_terms=[], rdm_cor_terms=[],
              grouped_terms=["x3:normal"], hetro_in_means=[],
              hetro_in_variances=[], zi_terms=[], membership_terms=[],
              dispersion=int(model == "nb"), latent_classes=1, group_id_col="g")
    ms[site_role] = ["x2:normal"]
    return lc.build_model_from_manual_spec(
        df=d, manual_spec=ms, id_col="id", y_col="y", offset_col=None, R=R,
        standardize=False)


def _theta(spec, sd_site=SD_SITE):
    ix = hpc.build_param_index(spec)
    p = np.zeros(ix["total_params"])

    def put(key, value):
        p[ix[key][0]:ix[key][1]] = value

    put("fixed", [B0, B1])
    if spec.Kr_cor:
        put("cor_mean", B2)
        put("chol", np.log(sd_site))
    else:
        put("ind_mean", B2)
        put("ind_sd", np.log(sd_site))
    put("group_mean", B3)
    put("group_sd", np.log(SD_GROUP))
    if spec.model == "nb":
        p[-1] = np.log(ALPHA)
    return jax.numpy.asarray(p)


def _ll(d, R, sd_site=SD_SITE, **kw):
    data, spec = _build(d, R, **kw)
    return -float(hpc.mixed_model_loglik(_theta(spec, sd_site), data, spec))


@pytest.mark.parametrize("site_role", ["rdm_terms", "rdm_cor_terms"])
@pytest.mark.parametrize("model", ["poisson", "nb"])
def test_matches_quadrature_with_large_groups(site_role, model):
    d = _panel(100, model=model)
    # 3,000 sites: the per-site and joint-draw simulators miss by 20 or more.
    assert _ll(d, 64, site_role=site_role, model=model) == pytest.approx(
        _exact(d, model=model), abs=4.0)


def test_site_sd_is_not_pushed_to_zero():
    """The likelihood must still prefer the true site SD over none."""
    d = _panel(200)
    exact = _exact(d) - _exact(d, 1e-6)
    simulated = _ll(d, 64) - _ll(d, 64, sd_site=1e-5)
    assert exact > 5
    assert simulated == pytest.approx(exact, abs=4.0)


def test_gradient_is_finite_and_matches_differences():
    data, spec = _build(_panel(20), 32)
    f = lambda p: hpc.mixed_model_loglik(p, data, spec)
    p = _theta(spec)
    g = np.asarray(jax.grad(f)(p), dtype=float)
    assert np.isfinite(g).all()
    if p.dtype == jax.numpy.float64:
        step = 1e-5
        for i in range(len(p)):
            e = np.zeros(len(p)); e[i] = step
            fd = (float(f(p + e)) - float(f(p - e))) / (2 * step)
            assert g[i] == pytest.approx(fd, abs=1e-3 * max(1.0, abs(fd)))
