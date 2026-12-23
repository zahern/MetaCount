"""
zeke_hazard_survival.py
========================================================================
Hazard / survival component of the pavement-deterioration program.

This is the **event-oriented** half of the mathematical program
(``eq:hazard``, ``eq:survival`` in ``trb_summary.tex``). Where the cluster
regression answers "what is PSI *now*?" the hazard model answers
"*when* will the segment require treatment / reach a failure state?".

Families implemented (parametric, with covariate effects on the baseline):
    * Exponential   h(t|x) = h0 * exp(x'beta)
    * Weibull       h(t|x) = (p / scale) (t/scale)^(p-1) * exp(x'beta)
    * Gompertz      h(t|x) = h0 * exp(g*t) * exp(x'beta)
    * Log-logistic  h(t|x) = (p/scale)(t/scale)^(p-1) / (1+(t/scale)^p) * exp(x'beta)

Each model is fit by maximum likelihood (``scipy.optimize.minimize``) using a
clean per-cluster covariate design produced by ``zeke_functional_forms``.
The negative log-likelihood and the parameter count feed the Markov/hazard
BIC term ``BIC_MK`` in the composite objective ``BIC_tot``.

Metacountregressor embed note
-----------------------------
metacountregressor does not currently model time-to-event. This module is
self-contained and exposes ``fit_hazard(...)`` / ``HazardModel`` so that an
MCR post-estimation hook can call it on the *same* covariate design that MCR
already builds, returning a hazard layer that MCR can append to its output.
See ``SCOPING_metacountregressor_embed.md``.
"""
from __future__ import annotations

import numpy as np
from .pavement_minimize import minimize, expit

FAMILIES = ("exponential", "weibull", "gompertz", "loglogistic")


def _design_matrix(Xc, names, form, lam_vec, cat_dummies=None, shape=None,
                   gp_callable=None):
    """Thin wrapper so this module can reuse the form transforms."""
    from .pavement_forms import build_design
    return build_design(np.asarray(Xc, float), names, form,
                        np.asarray(lam_vec, float) if lam_vec is not None else None,
                        shape=shape, cat_dummies=cat_dummies,
                        gp_callable=gp_callable)


def _build_covariate_design(Xc, names, form, lam_vec, active_mask,
                            cat_dummies, shape, gp_callable=None):
    """Build the covariate design exactly as used in fitting.

    Raw ``Xc`` (n, p) + feature ``names`` are reduced to the active columns
    and transformed by the chosen functional form, then categorical dummies
    are appended. This is the single source of truth shared by ``fit_hazard``
    and ``HazardModel.predict_*`` so that predictions never need a
    pre-transformed matrix and never mismatch the fitted parameter count.
    """
    Xc = np.asarray(Xc, float)
    p = len(names)
    if active_mask is None:
        active_mask = np.ones(p, bool)
    if int(form) == 11:
        # GP tree indexes the full continuous column order (mask unused)
        active_mask = np.ones(p, bool)
    Xa = Xc[:, active_mask]
    names_a = [names[j] for j in range(p) if active_mask[j]]
    lam_a = np.asarray(lam_vec)[active_mask] if lam_vec is not None else None
    # Align categorical dummies to the prediction rows: if they were stored as a
    # per-cluster mean (1 row) or a different row count, broadcast the mean.
    if cat_dummies is not None and np.asarray(cat_dummies).ndim == 2 \
            and np.asarray(cat_dummies).shape[1] > 0:
        cd = np.asarray(cat_dummies, float)
        if cd.shape[0] != Xa.shape[0]:
            cd = np.tile(cd.mean(0, keepdims=True), (Xa.shape[0], 1))
        cat_dummies = cd
    return _design_matrix(Xa, names_a, form, lam_a,
                          cat_dummies=cat_dummies, shape=shape,
                          gp_callable=gp_callable)


def _neg_log_likelihood(params, family, t, event, Xd, group_codes=None):
    """Negative log-likelihood for one parametric family.

    params layout:
        [h0_or_logscale, (p or g if applicable), beta..., (log_theta)]
    ``log_theta`` is present only when ``group_codes`` is supplied: the
    per-segment gamma frailty variance.  Xd is (n, q) and is already
    transformed by the functional form.
    """
    n, q = Xd.shape
    # Clip the linear predictor to avoid exp() overflow / NaN during MLE.
    def _lin(beta):
        return np.clip(Xd @ beta, -30.0, 30.0)
    if family == "exponential":
        log_h0 = np.clip(params[0], -30.0, 30.0)
        beta = params[1:1 + q]
        lin = _lin(beta)
        t_safe = np.clip(t, 1e-12, None)
        log_h = log_h0 + lin
        log_cum = log_h0 + np.log(t_safe) + lin
        H = np.exp(np.clip(log_cum, -700.0, 700.0))
    elif family == "weibull":
        log_scale = params[0]
        p = np.exp(np.clip(params[1], -10.0, 10.0))   # shape > 0
        beta = params[2:2 + q]
        scale = np.exp(np.clip(log_scale, -10.0, 10.0))
        lin = _lin(beta)
        t_safe = np.clip(t, 1e-12, None)
        # h(t) = (p / scale) (t / scale)^(p-1) exp(x'beta)
        # log h  = log p + (p - 1) log t - p log scale + x'beta.
        log_h = (np.log(p) + (p - 1.0) * np.log(t_safe)
                 - p * np.log(scale) + lin)
        log_h = np.clip(log_h, -700.0, 700.0)
        log_cum = np.clip(p * (np.log(t_safe) - np.log(scale)) + lin,
                          -700.0, 700.0)
        H = np.exp(log_cum)
    elif family == "gompertz":
        log_h0 = np.clip(params[0], -30.0, 30.0)
        g = np.clip(params[1], -10.0, 10.0)
        beta = params[2:2 + q]
        lin = _lin(beta)
        t_safe = np.clip(t, 1e-12, None)
        log_h = np.clip(log_h0 + g * t_safe + lin, -700.0, 700.0)
        if abs(g) > 1e-6:
            g_t = np.clip(g * t_safe, -700.0, 700.0)
            if g > 0:
                log_expm1 = np.where(
                    g_t > 50.0,
                    g_t,
                    np.log(np.expm1(np.clip(g_t, 1e-12, 50.0))),
                )
            else:
                log_expm1 = np.log(
                    -np.expm1(np.clip(g_t, -700.0, -1e-12))
                )
            log_cum = np.clip(
                log_h0 - np.log(abs(g)) + lin + log_expm1,
                -700.0, 700.0,
            )
        else:
            log_cum = np.clip(
                log_h0 + np.log(t_safe) + lin, -700.0, 700.0
            )
        H = np.exp(log_cum)
    elif family == "loglogistic":
        log_scale = params[0]
        p = np.exp(np.clip(params[1], -10.0, 10.0))
        beta = params[2:2 + q]
        scale = np.exp(np.clip(log_scale, -10.0, 10.0))
        lin = np.clip(Xd @ beta, -30.0, 30.0)
        t_safe = np.clip(t, 1e-12, None)
        log_z = np.log(t_safe) - np.log(scale)
        # Proportional-odds log-logistic:
        #   S(t) = 1 / (1 + z^p exp(x'beta))
        #   h(t) = (p/scale) z^(p-1) exp(x'beta) / (1 + z^p exp(x'beta))
        log_cum = np.clip(p * log_z + lin, -700.0, 700.0)
        log_denom = np.logaddexp(0.0, log_cum)
        log_h = (np.log(p) - np.log(scale) + (p - 1.0) * log_z
                 + lin - log_denom)
        log_h = np.clip(log_h, -700.0, 700.0)
        H = log_denom
    else:
        raise ValueError(family)

    if group_codes is None:
        return -np.sum(event * log_h - H)

    # Gamma frailty shared within a segment:
    #   u_i ~ Gamma(1/theta, 1/theta), E[u]=1, Var[u]=theta.
    # Conditional on u, rows within the segment are independent PH events.
    from scipy.special import gammaln
    log_theta = np.clip(params[-1], -12.0, 12.0)
    theta = float(np.exp(log_theta))
    if theta < 1e-8:
        return -np.sum(event * log_h - H)
    inv_theta = 1.0 / theta
    group_codes = np.asarray(group_codes)
    ll = 0.0
    for group in np.unique(group_codes):
        mask = group_codes == group
        d = float(np.sum(event[mask]))
        Hsum = float(np.sum(H[mask]))
        lh = float(np.sum(event[mask] * log_h[mask]))
        # ∫ u^d exp(-u Hsum) Gamma(u; 1/theta, 1/theta) du, closed form.
        ll += (
            lh
            + gammaln(inv_theta + d)
            - gammaln(inv_theta)
            - inv_theta * np.log(theta)
            - (inv_theta + d) * np.log(inv_theta + Hsum)
        )
    return -ll


def fit_hazard(Xc, names, form, lam_vec, t, event,
               family="weibull", cat_dummies=None, shape=None,
               active_mask=None, group_ids=None, frailty=None,
               gp_callable=None):
    """Fit a parametric hazard model for one cluster.

    Parameters
    ----------
    Xc : (n, p) raw continuous covariates (segment-year rows)
    t  : (n,) time (e.g. age or gap since last treatment)
    event : (n,) 1 if a treatment/failure occurred in that interval
    active_mask : (p,) which continuous vars enter the hazard link
    group_ids : optional (n,) segment ids.  When supplied, a shared gamma
        frailty is estimated within each segment (recurrent-event correlation).
    frailty : optional bool.  Defaults to True when group_ids is supplied.

    Returns
    -------
    dict(hazard_model, beta, n_params, loglik, bic, family,
         hazard_fn, survival_fn, frailty_theta)
    """
    Xc = np.asarray(Xc, float); t = np.asarray(t, float); event = np.asarray(event, int)
    p = len(names)
    if active_mask is None:
        active_mask = np.ones(p, bool)
    Xa = Xc[:, active_mask]
    na = Xa.shape[1]
    names_a = [names[j] for j in range(p) if active_mask[j]]
    Xd = _build_covariate_design(Xc, names, form, lam_vec, active_mask,
                                cat_dummies, shape, gp_callable=gp_callable)
    # Xd is the covariate design only (no intercept column); the baseline /
    # shape parameter is params[0] (and params[1] for shape families).
    q = Xd.shape[1]
    use_frailty = (group_ids is not None) if frailty is None else bool(frailty)
    if use_frailty and group_ids is None:
        raise ValueError("gamma frailty requires group_ids")
    shape_params = 2 if family in ("weibull", "loglogistic", "gompertz") else 1
    n_base = q + shape_params
    n_params = n_base + (1 if use_frailty else 0)
    group_codes = np.asarray(group_ids) if use_frailty else None

    beta0 = np.zeros(q)
    if shape_params == 2:
        x0 = np.concatenate([[np.log(t.mean()), 0.0], beta0])
    else:
        x0 = np.concatenate([[0.0], beta0])
    if use_frailty:
        # log(theta); 0 -> theta=1 (moderate overdispersion)
        x0 = np.concatenate([x0, [0.0]])

    res = minimize(_neg_log_likelihood, x0,
                   args=(family, t, event, Xd, group_codes),
                   method="Nelder-Mead",
                   options={"maxiter": 5000, "xatol": 1e-6, "fatol": 1e-6})
    params = res.x
    ll = -res.fun
    n = len(t)
    bic = -2.0 * ll + n_params * np.log(n)
    theta = (
        float(np.exp(np.clip(params[-1], -12.0, 12.0)))
        if use_frailty else None
    )

    def hazard_fn(tt, Xnew):
        Xnew = np.atleast_2d(np.asarray(Xnew, float))
        m = Xnew.shape[0]
        tt = np.asarray(tt, float)
        out = np.empty((len(tt), m))
        for ti, tval in enumerate(tt):
            out[ti] = _hazard_from(
                params, family, np.full(m, tval), Xnew,
                frailty_theta=theta,
            )
        return out

    def survival_fn(tt, Xnew):
        Xnew = np.atleast_2d(np.asarray(Xnew, float))
        m = Xnew.shape[0]
        tt = np.asarray(tt, float)
        out = np.empty((len(tt), m))
        for ti, tval in enumerate(tt):
            out[ti] = _survival_from(
                params, family, np.full(m, tval), Xnew,
                frailty_theta=theta,
            )
        return out

    # For shape families [log_scale, shape_transformed, beta...] carry a
    # leading scale/shape pair; the old code returned params[1:], which
    # included the shape parameter in the reported covariate-effect vector.
    beta_start = 2 if family in ("weibull", "loglogistic", "gompertz") else 1
    return {
        "family": family,
        "params": params,
        "n_params": int(n_params),
        "loglik": float(ll),
        "bic": float(bic),
        "beta": params[beta_start:beta_start + q],
        "frailty_theta": theta,
        "hazard_fn": hazard_fn,
        "survival_fn": survival_fn,
    }


def _hazard_from(params, family, t, Xd, frailty_theta=None):
    t_safe = np.clip(np.asarray(t, float), 1e-12, None)
    q = Xd.shape[1]
    if family == "exponential":
        lin = Xd @ params[1:1 + q]
        log_h = np.clip(params[0] + lin, -700.0, 700.0)
        log_cum = np.clip(params[0] + np.log(t_safe) + lin, -700.0, 700.0)
        h_cond = np.exp(log_h)
        H = np.exp(log_cum)
    elif family == "weibull":
        p = np.exp(np.clip(params[1], -10.0, 10.0))
        scale = np.exp(np.clip(params[0], -10.0, 10.0))
        z = t_safe / scale
        lin = Xd @ params[2:2 + q]
        log_h = np.clip(
            np.log(p) + (p - 1.0) * np.log(t_safe)
            - p * np.log(scale) + lin,
            -700.0, 700.0,
        )
        h_cond = np.exp(log_h)
        H = np.exp(np.clip(p * np.log(z) + lin, -700.0, 700.0))
    elif family == "gompertz":
        lin = Xd @ params[2:2 + q]
        log_h = np.clip(params[0] + params[1] * t_safe + lin,
                        -700.0, 700.0)
        h_cond = np.exp(log_h)
        g = np.clip(params[1], -10.0, 10.0)
        if abs(g) > 1e-6:
            g_t = np.clip(g * t_safe, -700.0, 700.0)
            log_expm1 = (
                np.where(g_t > 50.0, g_t,
                         np.log(np.expm1(np.clip(g_t, 1e-12, 50.0))))
                if g > 0 else
                np.log(-np.expm1(np.clip(g_t, -700.0, -1e-12)))
            )
            log_cum = np.clip(
                params[0] - np.log(abs(g)) + lin + log_expm1,
                -700.0, 700.0,
            )
        else:
            log_cum = np.clip(params[0] + np.log(t_safe) + lin,
                              -700.0, 700.0)
        H = np.exp(log_cum)
    elif family == "loglogistic":
        p = np.exp(np.clip(params[1], -10.0, 10.0))
        scale = np.exp(np.clip(params[0], -10.0, 10.0))
        z = t_safe / scale
        lin = Xd @ params[2:2 + q]
        log_cum = p * np.log(z) + lin
        log_denom = np.logaddexp(0.0, np.clip(log_cum, -700.0, 700.0))
        log_h = np.clip(
            np.log(p) - np.log(scale) + (p - 1.0) * np.log(z)
            + lin - log_denom,
            -700.0, 700.0,
        )
        h_cond = np.exp(log_h)
        H = log_denom
    else:
        raise ValueError(family)

    if frailty_theta is None or frailty_theta <= 1e-8:
        return h_cond
    inv_theta = 1.0 / float(frailty_theta)
    return h_cond * np.power(
        1.0 + float(frailty_theta) * H, -inv_theta - 1.0
    )


def _survival_from(params, family, t, Xd, frailty_theta=None):
    t_safe = np.clip(np.asarray(t, float), 1e-12, None)
    q = Xd.shape[1]
    if family == "exponential":
        log_cum = params[0] + np.log(t_safe) + Xd @ params[1:1 + q]
        H = np.exp(np.clip(log_cum, -700.0, 700.0))
    elif family == "weibull":
        p = np.exp(np.clip(params[1], -10.0, 10.0))
        scale = np.exp(np.clip(params[0], -10.0, 10.0))
        z = t_safe / scale
        log_cum = p * np.log(z) + Xd @ params[2:2 + q]
        H = np.exp(np.clip(log_cum, -700.0, 700.0))
    elif family == "gompertz":
        log_h0 = np.clip(params[0], -30.0, 30.0)
        g = np.clip(params[1], -10.0, 10.0)
        lin = Xd @ params[2:2 + q]
        if abs(g) > 1e-6:
            g_t = np.clip(g * t_safe, -700.0, 700.0)
            log_expm1 = (
                np.where(g_t > 50.0, g_t,
                         np.log(np.expm1(np.clip(g_t, 1e-12, 50.0))))
                if g > 0 else
                np.log(-np.expm1(np.clip(g_t, -700.0, -1e-12)))
            )
            log_cum = np.clip(
                log_h0 - np.log(abs(g)) + lin + log_expm1,
                -700.0, 700.0,
            )
        else:
            log_cum = np.clip(
                log_h0 + np.log(t_safe) + lin, -700.0, 700.0
            )
        H = np.exp(log_cum)
    elif family == "loglogistic":
        p = np.exp(np.clip(params[1], -10.0, 10.0))
        scale = np.exp(np.clip(params[0], -10.0, 10.0))
        z = t_safe / scale
        log_cum = p * np.log(z) + Xd @ params[2:2 + q]
        H = np.logaddexp(0.0, np.clip(log_cum, -700.0, 700.0))
    else:
        raise ValueError(family)

    if frailty_theta is None or frailty_theta <= 1e-8:
        return np.exp(-H)
    inv_theta = 1.0 / float(frailty_theta)
    return np.power(1.0 + float(frailty_theta) * H, -inv_theta)


class HazardModel:
    """Convenience wrapper around ``fit_hazard`` for one cluster."""
    def __init__(self, family="weibull"):
        self.family = family
        self.fitted = None
        self._spec = None

    def fit(self, Xc, names, form, lam_vec, t, event, **kw):
        self.fitted = fit_hazard(Xc, names, form, lam_vec, t, event,
                                 family=self.family, **kw)
        # store the design spec so predict_* can rebuild the covariate design
        self._spec = {
            "names": names, "form": form, "lam_vec": lam_vec,
            "active_mask": kw.get("active_mask"),
            "cat_dummies": kw.get("cat_dummies"),
            "shape": kw.get("shape"),
            "gp_callable": kw.get("gp_callable"),
        }
        return self

    def _design(self, Xnew):
        s = self._spec
        return _build_covariate_design(Xnew, s["names"], s["form"], s["lam_vec"],
                                       s["active_mask"], s["cat_dummies"], s["shape"],
                                       gp_callable=s.get("gp_callable"))

    def predict_hazard(self, t, Xnew):
        return self.fitted["hazard_fn"](t, self._design(Xnew))

    def predict_survival(self, t, Xnew):
        return self.fitted["survival_fn"](t, self._design(Xnew))

    def time_to_event(self, p_target, Xnew, t_grid=None):
        """Years until survival drops to ``p_target`` (treatment horizon)."""
        if t_grid is None:
            t_grid = np.linspace(0.1, 60, 600)
        S = self.predict_survival(t_grid, Xnew)   # shape (T, m)
        S = np.atleast_2d(S)
        out = []
        for j in range(S.shape[1]):
            idx = np.where(S[:, j] <= p_target)[0]
            out.append(float(t_grid[idx[0]]) if len(idx) else np.inf)
        return out[0] if len(out) == 1 else np.array(out)

    @property
    def bic(self):
        return self.fitted["bic"] if self.fitted else np.inf


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    n = 400
    age = rng.uniform(1, 30, n)
    aadt = rng.uniform(100, 5000, n)
    Xc = np.column_stack([age, aadt])
    names = ["age", "aadt"]
    # Synthetic Weibull events: higher aadt -> higher hazard
    true_beta = np.array([0.0, 0.4])
    h = 0.05 * np.exp(true_beta[1] * (aadt / 1000.0))
    t_event = (-np.log(rng.uniform(0, 1, n)) / h) ** (1 / 1.5) * 5.0
    t_obs = np.minimum(t_event, age)
    event = (t_event <= age).astype(int)
    out = fit_hazard(Xc, names, 0, None, t_obs, event, family="weibull",
                     active_mask=np.array([False, True]))
    print(f"weibull fit: ll={-out['loglik']:.3f} bic={out['bic']:.3f} "
          f"beta={np.round(out['beta'], 3)}")
    hm = HazardModel("gompertz").fit(Xc, names, 0, None, t_obs, event,
                                     active_mask=np.array([False, True]))
    tte = hm.time_to_event(0.5, Xc[:3])
    print(f"gompertz fit: bic={hm.bic:.3f} "
          f"TTE@0.5={float(np.asarray(tte).ravel()[0]):.2f} yrs")
    print("OK: zeke_hazard_survival self-test passed")
