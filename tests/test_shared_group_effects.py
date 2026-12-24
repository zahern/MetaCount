"""Grouped random coefficients are shared by every site in the group.

Latent-class models and the ``numba-rp`` engine are compared with quadrature of

    L_j = int prod_{i in j} sum_c pi_ic [ int f_c(y_i | u, v) phi(v) dv ] phi(u) du

which uses no simulation.  Averaging over the group draws site by site gives
each site its own group effect, and misses by far more than the tolerance.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, gammaln, log_expit, logsumexp

from metacountregressor import experiment_package as ep
from metacountregressor import main_hpc as hpc
from metacountregressor import main_hpc_lc_patch as lc

jnp = hpc.jnp
GROUPS, SITES = 25, 60
ALPHA = 0.5
# intercept, slope of x1, mean and SD of the site term, mean and SD of the group term
CLASSES = np.array([[-0.8, 0.4, 0.2, 0.5, 0.5, 0.6],
                    [1.0, -0.3, -0.2, 0.3, 0.2, 0.4]])
GAMMA = np.array([-0.3, 0.9])


def _panel(seed=2, classes=2):
    r = np.random.default_rng(seed)
    n = GROUPS * SITES
    group = np.arange(n) % GROUPS
    years = 1 + np.arange(n) % 2
    m = r.normal(size=n)
    k = (r.random(n) < expit(GAMMA[0] + GAMMA[1] * m)) * (classes - 1)
    u, v = r.normal(size=GROUPS), r.normal(size=n)
    row = np.repeat(np.arange(n), years)
    x = r.uniform(-1, 1, (3, len(row)))
    p = CLASSES[k[row]].T
    mu = np.exp(p[0] + p[1] * x[0] + (p[2] + p[3] * v[row]) * x[1]
                + (p[4] + p[5] * u[group[row]]) * x[2])
    y = r.poisson(mu * r.gamma(1 / ALPHA, ALPHA, len(row)))
    return pd.DataFrame({"id": row, "g": group[row], "x1": x[0], "x2": x[1],
                         "x3": x[2], "m": m[row], "y": y})


def _log_nb2(y, eta):
    k, mu = 1 / ALPHA, np.exp(eta)
    return (gammaln(y + k) - gammaln(k) - gammaln(y + 1)
            + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu)))


def _exact(d, site_term, classes, per_site=False):
    """Log-likelihood by quadrature, and posterior P(class 2) of each site."""
    v, wv = np.polynomial.hermite_e.hermegauss(24)
    wv = wv / wv.sum()
    if not site_term:
        v, wv = np.zeros(1), np.ones(1)
    u = np.linspace(-6, 6, 201)
    log_u = -0.5 * u ** 2 - logsumexp(-0.5 * u ** 2)
    n = d["id"].nunique()
    first = d.drop_duplicates("id")
    group, m = first["g"].to_numpy(), first["m"].to_numpy()
    ll = np.empty((n, classes, len(u)))
    for c in range(classes):
        p = CLASSES[c]
        eta = (p[0] + p[1] * d.x1.to_numpy()[:, None, None]
               + (p[2] + p[3] * v[None, None, :]) * d.x2.to_numpy()[:, None, None]
               + (p[4] + p[5] * u[None, :, None]) * d.x3.to_numpy()[:, None, None])
        if not site_term:
            eta = eta - p[2] * d.x2.to_numpy()[:, None, None]
        rows = _log_nb2(d.y.to_numpy()[:, None, None], eta)
        by_site = np.zeros((n, len(u), len(v)))
        np.add.at(by_site, d["id"].to_numpy(), rows)
        ll[:, c] = logsumexp(by_site, b=wv, axis=2)
    if classes == 2:
        logit = (GAMMA[0] + GAMMA[1] * m)[:, None]
        ll[:, 0] += log_expit(-logit)
        ll[:, 1] += log_expit(logit)
    site = logsumexp(ll, axis=1)
    if per_site:
        return logsumexp(site + log_u, axis=1).sum()
    joint = np.zeros((GROUPS, len(u)))
    np.add.at(joint, group, site)
    joint += log_u
    draw = joint - logsumexp(joint, axis=1, keepdims=True)
    share = np.exp(ll[:, -1] - site + draw[group]).sum(axis=1)
    return logsumexp(joint, axis=1).sum(), share


def _assert_close_shares(actual, exact):
    # Simulation error at 300 draws; it falls to 0.013 at most with 4,000.
    error = np.abs(actual - exact)
    assert error.mean() < 0.003 and error.max() < 0.1


def _manual(site_term, classes):
    return dict(fixed_terms=["x1"],
                rdm_terms=["x2:normal"] if site_term else [], rdm_cor_terms=[],
                grouped_terms=["x3:normal"], hetro_in_means=[],
                hetro_in_variances=[], zi_terms=[],
                membership_terms=["m"] if classes == 2 else [], dispersion=1,
                latent_classes=classes, group_id_col="g")


def _theta(site_term, classes, inverse=np.log):
    parts = []
    for b0, b1, mean, sd, group_mean, group_sd in CLASSES[:classes]:
        site = [mean, inverse(sd)] if site_term else []
        parts += [b0, b1, *site, group_mean, inverse(group_sd), np.log(ALPHA)]
    return np.array(parts + list(GAMMA if classes == 2 else []))


def _build(d, site_term, classes, R=300):
    data, spec = lc.build_model_from_manual_spec(
        df=d, manual_spec=_manual(site_term, classes), id_col="id", y_col="y",
        R=R, standardize=False)
    return data, hpc.replace(spec, model="nb")


@pytest.mark.parametrize("site_term", [False, True])
def test_latent_class_likelihood_matches_quadrature(site_term):
    d = _panel()
    data, spec = _build(d, site_term, 2)
    theta = jnp.asarray(_theta(site_term, 2))
    exact, share = _exact(d, site_term, 2)
    # The model with one group effect per site is clearly different.
    assert exact - _exact(d, site_term, 2, per_site=True) > 15
    assert -float(lc.mixed_model_loglik(theta, data, spec)) == pytest.approx(
        exact, abs=2.5)
    posterior = lc.compute_lc_posteriors(theta, data, spec)[0]
    np.testing.assert_allclose(posterior.sum(axis=1), 1.0)
    _assert_close_shares(posterior[:, 1], share)


def _em_target(theta, data, spec):
    """Expected complete-data log-likelihood at ``theta``, weights fixed."""
    size = lc.build_param_index(spec)
    one = hpc.replace(spec, latent_classes=1, membership_names=())
    offsets, sizes = size["class_offsets"], size["class_K_base"]

    def joint(p):
        z = jnp.asarray(np.asarray(lc.panel_mean(data["Xmem"], data["mask"])))
        logit = p[-2] + z[:, 0] * p[-1]
        log_pi = hpc.jax.nn.log_softmax(
            jnp.stack([jnp.zeros_like(logit), logit], axis=1), axis=1)
        ll = jnp.stack([lc._loglik_by_group_draw(p[o:o + k], data, one)
                        for o, k in zip(offsets, sizes)], axis=1)
        return ll + log_pi[:, :, None]

    weights = lc._class_weights(joint(theta), data, spec)
    return weights, lambda p: -jnp.sum(weights * joint(p))


def test_em_weights_point_in_the_direction_of_the_likelihood():
    """Fisher's identity: both gradients agree only if the E-step is right."""
    data, spec = _build(_panel(), True, 2, R=40)
    theta = jnp.asarray(_theta(True, 2) + 0.1)
    weights, target = _em_target(theta, data, spec)
    np.testing.assert_allclose(weights.sum(axis=(1, 2)), 1.0, rtol=1e-6)
    grad = hpc.jax.grad(lambda p: lc.mixed_model_loglik(p, data, spec))(theta)
    np.testing.assert_allclose(hpc.jax.grad(target)(theta), grad, rtol=1e-5,
                               atol=1e-5)


@pytest.mark.parametrize("algorithm", [lc.fit_em, lc.fit_em_squarem])
def test_em_reaches_the_maximum_of_the_shared_effect_likelihood(algorithm):
    d = _panel()
    data, spec = _build(d, False, 2, R=60)
    start = jnp.asarray(_theta(False, 2) * 0.8)
    fitted = jnp.asarray(algorithm(start, data, spec, max_iter=40, tol=1e-5,
                                   verbose=False))
    objective = lambda p: lc.mixed_model_loglik(p, data, spec)
    gradient = np.asarray(hpc.jax.grad(objective)(fitted))
    hessian = np.asarray(hpc.jax.hessian(objective)(fitted))
    # Newton's estimate of what is still to be gained.
    assert 0.5 * gradient @ np.linalg.solve(hessian, gradient) < 0.2


# --- numba-rp ----------------------------------------------------------------

def _numba(d, R):
    pytest.importorskip("numba")
    from metacountregressor import numba_rp

    return numba_rp.NumbaRandomCountEvaluator(
        d, "id", "y", ["x1", "x2", "x3", "m"], {}, {}, group_id_col="g", R=R)


def _inverse_softplus(value):
    return np.log(np.expm1(value))


@pytest.mark.parametrize("classes", [1, 2])
@pytest.mark.parametrize("site_term", [False, True])
def test_numba_likelihood_matches_quadrature(site_term, classes):
    d = _panel(classes=classes)
    engine = _numba(d, 300)
    manual = _manual(site_term, classes)
    theta = _theta(site_term, classes, _inverse_softplus)
    exact, share = _exact(d, site_term, classes)
    assert exact - _exact(d, site_term, classes, per_site=True) > 15
    if classes == 1:
        arrays = engine._build_arrays(manual)
        value = -engine._objective_fn(arrays, arrays[-1])(theta)
    else:
        arrays = engine._build_lc_arrays(manual)
        value = -engine._lc_objective_fn(arrays, arrays["spec"])(theta)
        weights, total, _ = engine._lc_responsibilities(
            arrays, arrays["spec"], theta)
        assert total == pytest.approx(value, rel=1e-12)
        np.testing.assert_allclose(weights.sum(axis=(1, 2)), 1.0)
        _assert_close_shares(weights[:, 1].sum(axis=1), share)
    assert value == pytest.approx(exact, abs=2.5)


def test_numba_em_does_not_lower_the_likelihood():
    d = _panel()
    engine = _numba(d, 30)
    fit = engine.fit_em(_manual(False, 2), max_iter=6, verbose=False, polish=False)
    trace = np.array(fit["trace"] + [fit["nll"]])
    assert np.diff(trace).max() < 1e-3
    assert fit["responsibilities"].shape == (d["id"].nunique(), 2)
