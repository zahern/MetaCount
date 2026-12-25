"""``main_hpc`` used on its own, and per-site variances in ``numba-rp``.

``main_hpc_lc_patch`` replaces ``main_hpc.mixed_model_loglik`` when
``ExperimentBuilder`` is loaded, so these tests load ``main_hpc`` without it.
Both engines are compared with quadrature, which uses no simulation.
"""
import importlib.util
import sys

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm

import test_shared_group_effects as shared
from metacountregressor import main_hpc as patched


@pytest.fixture(scope="module")
def direct():
    """A copy of ``main_hpc`` that the latent-class module never touches."""
    name = "metacountregressor._main_hpc_on_its_own"
    found = importlib.util.spec_from_file_location(name, patched.__file__)
    module = importlib.util.module_from_spec(found)
    sys.modules[name] = module
    try:
        found.loader.exec_module(module)
        assert module.mixed_model_loglik.__module__ == name
        yield module
    finally:
        del sys.modules[name]


def _direct_model(direct, d, site_term, classes, R=300):
    data, spec = shared._build(d, site_term, classes, R=R)
    names = direct.ModelSpec.__dataclass_fields__
    return data, direct.ModelSpec(
        **{k: getattr(spec, k) for k in names if hasattr(spec, k)})


def _direct_theta(site_term, classes, share=None):
    theta = shared._theta(site_term, 2)
    width = (len(theta) - 2) // 2
    if classes == 1:
        return theta[:width]
    return np.append(theta[:-2], np.log(share / (1 - share)))


@pytest.mark.parametrize("site_term,classes", [(True, 1), (False, 2), (True, 2)])
def test_direct_likelihood_matches_quadrature(direct, monkeypatch, site_term, classes):
    d = shared._panel(classes=classes)
    data, spec = _direct_model(direct, d, site_term, classes)
    # The engine on its own has constant class shares.
    monkeypatch.setattr(shared, "GAMMA", np.array([0.4, 0.0]))
    share = 1 / (1 + np.exp(-0.4))
    theta = direct.jnp.asarray(_direct_theta(site_term, classes, share))
    exact, posterior = shared._exact(d, site_term, classes)
    assert exact - shared._exact(d, site_term, classes, per_site=True) > 15
    value = -float(direct.mixed_model_loglik(theta, data, spec))
    assert value == pytest.approx(exact, abs=2.5)
    if classes == 2:
        weights, pi = direct.e_step(theta, data, spec)
        assert pi[1] == pytest.approx(share)
        shared._assert_close_shares(weights[:, 1], posterior)


def test_direct_and_experiment_builder_likelihoods_agree(direct):
    """Same draws and parameters, so the two must match exactly."""
    d = shared._panel(classes=1)
    data, spec = _direct_model(direct, d, True, 1, R=40)
    _, full_spec = shared._build(d, True, 1, R=40)
    theta = direct.jnp.asarray(_direct_theta(True, 1))
    assert float(direct.mixed_model_loglik(theta, data, spec)) == pytest.approx(
        float(shared.lc.mixed_model_loglik(theta, data, full_spec)), rel=1e-12)


def test_direct_em_climbs_the_shared_effect_likelihood(direct):
    d = shared._panel()
    d = d[d["id"] < 300]
    data, spec = _direct_model(direct, d, False, 2, R=15)
    start = _direct_theta(False, 2, 0.5) * 0.8
    values = [float(direct.mixed_model_loglik(direct.jnp.asarray(p), data, spec))
              for p in (start, direct.fit_em(start, data, spec, max_iter=1,
                                             verbose=False),
                        direct.fit_em(start, data, spec, max_iter=2,
                                      verbose=False))]
    assert values[1] < values[0] - 1 and values[2] < values[1]


# --- numba-rp: variance heterogeneity on correlated coefficients --------------

LOWER = np.array([[0.5, 0.0], [0.3, 0.4]])
MEANS = np.array([0.3, -0.2])
OMEGA = np.array([0.4, -0.3])


def _correlated_panel(kinds):
    r = np.random.default_rng(5)
    n, years = 400, 3
    row = np.repeat(np.arange(n), years)
    w = r.normal(size=n)
    x = r.uniform(-1, 1, (2, len(row)))
    scale = np.exp(np.outer(w, OMEGA))
    z = (r.normal(size=(n, 2)) @ LOWER.T) * scale
    sd = np.linalg.norm(LOWER, axis=1) * scale
    b = np.stack([_coefficient(kind, z[:, k], MEANS[k], sd[:, k])
                  for k, kind in enumerate(kinds)], axis=1)
    mu = np.exp(1.0 + b[row, 0] * x[0] + b[row, 1] * x[1])
    return shared.pd.DataFrame({"id": row, "x1": x[0], "x2": x[1], "w": w[row],
                                "y": r.poisson(mu)})


def _coefficient(kind, z, mean, sd):
    """Coefficient from a normal ``z`` with standard deviation ``sd``."""
    if kind == "normal":
        return mean + z
    if kind == "lognormal":
        return np.exp(mean + z)
    u = norm.cdf(z / sd)
    if kind == "uniform":
        return mean + sd * (2 * u - 1)
    return mean + sd * np.where(u < 0.5, np.sqrt(2 * u) - 1,
                                1 - np.sqrt(2 * (1 - u)))


def _exact_correlated(d, kinds, omega=OMEGA):
    # An even grid stays accurate for the skewed coefficients.
    v = np.linspace(-5.5, 5.5, 111)
    grid = np.stack(np.meshgrid(v, v, indexing="ij")).reshape(2, -1)
    log_weight = -0.5 * (grid ** 2).sum(axis=0)
    log_weight -= logsumexp(log_weight)
    w = d.drop_duplicates("id")["w"].to_numpy()
    scale = np.exp(np.outer(w, omega))[:, :, None]
    z = (LOWER @ grid)[None] * scale
    sd = np.linalg.norm(LOWER, axis=1)[None, :, None] * scale
    site = d["id"].to_numpy()
    eta = 1.0
    for k, kind in enumerate(kinds):
        b = _coefficient(kind, z[:, k], MEANS[k], sd[:, k])
        eta = eta + d[f"x{k + 1}"].to_numpy()[:, None] * b[site]
    eta = np.clip(eta, -25, 25)
    y = d["y"].to_numpy()[:, None]
    ll = np.zeros((len(w), grid.shape[1]))
    np.add.at(ll, site, y * eta - np.exp(eta) - shared.gammaln(y + 1))
    return logsumexp(ll + log_weight, axis=1).sum()


@pytest.mark.parametrize("kinds", [("normal", "normal"), ("lognormal", "normal"),
                                   ("uniform", "triangular")])
def test_numba_correlated_variances_differ_by_site(kinds):
    pytest.importorskip("numba")
    from metacountregressor import numba_rp

    d = _correlated_panel(kinds)
    engine = numba_rp.NumbaRandomCountEvaluator(
        d, "id", "y", ["x1", "x2", "w"], {}, {}, R=2000)
    manual = dict(fixed_terms=[], rdm_terms=[], grouped_terms=[], zi_terms=[],
                  rdm_cor_terms=[f"x{k + 1}:{kind}" for k, kind in enumerate(kinds)],
                  hetro_in_means=[], hetro_in_variances=["w"], dispersion=0,
                  latent_classes=1, membership_terms=[])
    arrays = engine._build_arrays(manual)
    # The engine stores the Cholesky factor in units of ln 2.
    unit = np.log(2.0)
    theta = np.array([1.0, *MEANS, np.log(LOWER[0, 0] / unit), LOWER[1, 0] / unit,
                      np.log(LOWER[1, 1] / unit), *OMEGA])
    exact = _exact_correlated(d, kinds)
    # One variance for every site is clearly different.
    pooled = OMEGA * d.drop_duplicates("id")["w"].mean()
    assert exact - _exact_correlated(d.assign(w=1.0), kinds, pooled) > 3
    value = -engine._objective_fn(arrays, arrays[-1])(theta)
    assert value == pytest.approx(exact, abs=2.5)

    # The main engine gives the same number from the same draws.
    data, spec = shared.lc.build_model_from_manual_spec(
        df=d, manual_spec=manual, id_col="id", y_col="y", R=4, standardize=False)
    data = {**data, "draws_cor": patched.jnp.asarray(arrays[12])}
    theta = np.array([1.0, *MEANS, np.log(LOWER[0, 0]), LOWER[1, 0],
                      np.log(LOWER[1, 1]), *OMEGA])
    assert -float(shared.lc.mixed_model_loglik(
        patched.jnp.asarray(theta), data, spec)) == pytest.approx(value, rel=1e-9)
