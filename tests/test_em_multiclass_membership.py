"""EM with three or more classes and membership covariates.

The gamma M-step receives the membership coefficients on their own, so its
per-class slices must start at zero. They used to start at the number of
outcome coefficients, so EM raised a shape error for C >= 3. C = 2 was
unaffected because it has no other class to slice.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

jax.config.update("jax_enable_x64", True)

from metacountregressor import main_hpc_lc_patch as lc

N = 300


def _problem(C, class_membership=None, seed=0):
    """Counts from C separated classes, with a rough start for EM."""
    rng = np.random.default_rng(seed)
    x, z1, z2 = rng.normal(size=(3, N))
    logits = np.column_stack([np.zeros(N)] + [
        s * 1.2 * z for s, z in zip((1, -1, 1, -1), (z1, z1, z2, z2))][:C - 1])
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    cls = (p.cumsum(axis=1) < rng.random((N, 1))).sum(axis=1)
    mu = np.exp(np.linspace(0.5, 4.0, C)[cls] + 0.3 * x)
    df = pd.DataFrame({"ID": np.arange(N), "Y": rng.poisson(mu), "OFFSET": 0.0,
                       "X": x, "Z1": z1, "Z2": z2})
    data, spec = lc.build_model_from_manual_spec(
        df=df, id_col="ID", y_col="Y", offset_col="OFFSET", R=1, manual_spec={
            "fixed_terms": ["X"], "rdm_terms": [], "rdm_cor_terms": [], "grouped_terms": [],
            "hetro_in_means": [], "zi_terms": [], "membership_terms": ["Z1", "Z2"],
            "class_membership": class_membership or [["Z1", "Z2"]] * (C - 1),
            "dispersion": 0, "latent_classes": C})
    n_gamma = sum(len(m) + 1 for m in class_membership or [["Z1", "Z2"]] * (C - 1))
    theta = np.column_stack([np.linspace(0.8, 3.7, C), np.zeros(C)]).ravel()
    return data, spec, np.concatenate([theta, np.zeros(n_gamma)])


def _loglik(p, data, spec):
    return -float(lc.mixed_model_loglik(jnp.asarray(p), data, spec))


@pytest.mark.parametrize("em", [lc.fit_em, lc.fit_em_squarem])
@pytest.mark.parametrize("C", [2, 3, 4, 5])
def test_em_improves_the_likelihood_and_estimates_membership(em, C):
    data, spec, start = _problem(C)
    fitted = np.asarray(em(start, data, spec, max_iter=8, verbose=False))
    assert fitted.shape == start.shape
    assert _loglik(fitted, data, spec) > _loglik(start, data, spec) + 10
    assert np.abs(fitted[2 * C:]).max() > 0.2


def test_em_accepts_different_membership_covariates_per_class():
    data, spec, start = _problem(4, [["Z1"], ["Z1", "Z2"], ["Z2"]])
    fitted = np.asarray(lc.fit_em(start, data, spec, max_iter=8, verbose=False))
    assert _loglik(fitted, data, spec) > _loglik(start, data, spec) + 10


def test_em_reaches_a_stationary_point_with_three_classes():
    data, spec, start = _problem(3)
    fitted = lc.fit_em(start, data, spec, max_iter=150, tol=1e-9, verbose=False)
    grad = jax.grad(lambda p: lc.mixed_model_loglik(p, data, spec))(jnp.asarray(fitted))
    assert float(jnp.abs(grad).max()) < 0.5


def test_gamma_step_uses_each_class_own_coefficients(monkeypatch):
    """Each class's objective equals the multinomial cross-entropy."""
    monkeypatch.setattr(lc, "_make_jitted_runner", lambda objective: objective)
    rng = np.random.default_rng(1)
    C, k = 5, 3
    Z = np.column_stack([np.ones(N), rng.normal(size=(N, k - 1))])
    gamma = rng.normal(size=(C - 1, k))
    w = rng.dirichlet(np.ones(C), size=N)
    monkeypatch.setattr(lc, "_make_weighted_theta_objective", lambda *a: None)
    *_, runners = lc._build_mstep_runners(
        C, [None] * C, [None] * C, tuple(jnp.asarray(Z) for _ in range(C - 1)),
        [k - 1] * (C - 1), 3, 0.0)
    logits = np.column_stack([np.zeros(N), Z @ gamma.T])
    log_p = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    for c in range(C - 1):
        got = runners[c](jnp.asarray(gamma[c]), jnp.asarray(w), jnp.asarray(gamma.ravel()), 0.0)
        assert float(got) == pytest.approx(-(w * log_p).sum())
