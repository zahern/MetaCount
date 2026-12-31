"""Joint clusterwise search for pavement panels: membership, variables and error structure, one model per cluster.

Every cluster has its own variables and its own error structure (independent, AR(1), random walk with drift, near unit root, AR(2)); all of them, and
the assignment of segments to clusters, are searched together and scored by one BIC on the transitions of each segment (its second and later
observations), so that error structures can be compared.

What this adds to :class:`pavement_clr.PavementCLROptimizer`:

* variable selection, variance inflation limits, standard errors and p-values for every error structure, not only for independent errors;
* an optional significance rule: a term stays only if ``p <= alpha`` with the model's standard error and, when segments are grouped in blocks, with a
  standard error clustered on those blocks. Failing terms are removed one at a time, least significant first, and the cluster is fitted again. Levels of a categorical variable are
  separate terms, so a level that does not differ from the reference is merged with it;
* fits from cross products, a few milliseconds each, and only for the clusters that a move changes;
* an exchange step that covers random-walk clusters, and a final pass that adds, drops and exchanges terms and error structures;
* optionally the functional form of every cluster (``PavementPanel(..., forms=FORMS)``), searched together with the rest.

p-values are conditional on the clusters and terms that the search chose. A search that keeps only significant terms finds "significant" terms in data
without any effect as well: compare with :meth:`PavementJointSearch.null_data`.

>>> panel = PavementPanel(df, psi_col="psi", segment_col="sample_id", time_col="age", continuous=["age", "aadt"], categorical=["f_class"])
>>> result = PavementJointSearch(panel, n_clusters=3, seed=1).run()
>>> result.bic, result.coefficients()
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import pandas as pd

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - numba is optional; without it the search is correct but slow
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        return args[0] if args and callable(args[0]) else (lambda f: f)

__all__ = ["PavementPanel", "PavementJointSearch", "PavementJointResult", "ClusterFit", "fit_cluster_structure", "STRUCTURES", "FORMS"]

STRUCTURES = {"ols": 0, "ar1": 1, "random_walk": 2, "nur": 3, "ar2": 6}
NAMES = {v: k for k, v in STRUCTURES.items()}
FORMS = ("power", "linear", "reciprocal", "exponential_age", "quadratic_age", "age_traffic")
_FORM = 10                                              # a specification code is structure + _FORM * position of the form in the panel


class PavementPanel:
    """Panel data ready for the search, sorted by segment and time.

    log: take logs of the response and the continuous variables (zeros become 0, as in ``log_transform_pavement``); False if they are logged already.
    blocks: optional group of each row's segment, for clustered standard errors: a column name, or a number of neighbouring segment ids per block.
    reference: a training panel whose terms, centring and scaling this panel must use (for held-out data).
    forms: functional forms that a cluster may take; they need the untransformed data (``log=True``). "power": log response on logged variables. "linear":
    response and variables as they are; its predictions are put on the log scale before they are scored, so that forms can be compared. "reciprocal": log response on 1/x (0 for
    zeros). "exponential_age": as power, with ``time_col`` not logged. "quadratic_age": the same plus its square. "age_traffic": as power, plus the
    product of the logs of ``time_col`` and ``traffic``. The variables are centred before they are squared or multiplied, which leaves the model as it is when both enter
    but keeps the extra term from being ruled out as collinear.
    """

    def __init__(self, df: pd.DataFrame, psi_col: str = "psi", segment_col: str = "sample_id", time_col: Optional[str] = "age", continuous: Sequence[str] = (),
                 categorical: Sequence[str] = (), log: bool = True, blocks=None, reference: Optional["PavementPanel"] = None,
                 forms: Sequence[str] = ("power",), traffic: str = "aadt"):
        if reference is not None:
            psi_col, segment_col, time_col, continuous, categorical, log, blocks, forms, traffic = (
                reference.args[k] for k in ("psi_col", "segment_col", "time_col", "continuous", "categorical", "log", "blocks", "forms", "traffic"))
        self.args = dict(psi_col=psi_col, segment_col=segment_col, time_col=time_col, continuous=list(continuous), categorical=list(categorical), log=log, blocks=blocks, forms=tuple(forms), traffic=traffic)
        self.forms = tuple(forms)
        self._check_forms(log, time_col, traffic, continuous)
        need = [psi_col, segment_col, *continuous, *categorical] + ([time_col] if time_col else [])
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise ValueError(f"columns not in the data: {missing}")
        if df[need].isna().any().any():
            raise ValueError("the panel has missing values in the columns used")
        df = df.sort_values([segment_col] + ([time_col] if time_col else []), kind="stable")
        self.frame = df.reset_index(drop=True)

        def lg(v):
            v = v.to_numpy(float)
            if not log:
                return v
            if (v < 0).any():
                raise ValueError("negative values cannot be logged")
            return np.log(np.where(v == 0, 1.0, v))
        self.y = lg(df[psi_col])
        self.levels = {c: sorted(df[c].unique())[1:] for c in categorical} if reference is None else reference.levels
        extra = [n for n, f in ((f"{time_col}_squared", "quadratic_age"), (f"{time_col}_x_{traffic}", "age_traffic")) if f in self.forms]
        self.terms = list(continuous) + extra + [f"{c}_{int(l) if float(l).is_integer() else l}" if isinstance(l, (int, float, np.integer, np.floating)) else f"{c}_{l}" for c in categorical for l in self.levels[c]]
        self.n_cont, self.Q = len(continuous) + len(extra), len(self.terms)
        logs, rows = {c: lg(df[c]) for c in continuous}, len(df)
        dummies = [(df[c] == l).to_numpy(float) for c in categorical for l in self.levels[c]]
        both = {"quadratic_age": [df[time_col].to_numpy(float)] * 2 if "quadratic_age" in self.forms else [], "age_traffic": [logs[time_col], logs[traffic]] if "age_traffic" in self.forms else []}
        self.centres = {f: [float(v.mean()) for v in x] for f, x in both.items()} if reference is None else reference.centres
        product = {f: (x[0] - self.centres[f][0]) * (x[1] - self.centres[f][1]) for f, x in both.items() if x}
        self.designs, self.means, self.sds, self.lows = [], [], [], []
        for i, form in enumerate(self.forms):           # same columns for every form; a column that a form does not have is zero and never enters
            if form in ("linear", "reciprocal"):
                x = [df[c].to_numpy(float) for c in continuous]
                x = [np.divide(1.0, v, out=np.zeros(rows), where=np.abs(v) > 1e-10) for v in x] if form == "reciprocal" else x
            else:
                x = [df[c].to_numpy(float) if c == time_col and form in ("exponential_age", "quadratic_age") else logs[c] for c in continuous]
            if "quadratic_age" in self.forms:
                x.append(product[form] if form == "quadratic_age" else np.zeros(rows))
            if "age_traffic" in self.forms:
                x.append(product[form] if form == "age_traffic" else np.zeros(rows))
            X = np.column_stack(x + dummies or [np.zeros((rows, 0))])
            mean, sd = (X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)) if reference is None else (reference.means[i], reference.sds[i])
            M = np.ascontiguousarray(np.column_stack([np.ones(rows), (X - mean) / sd, np.exp(self.y) if form == "linear" else self.y]))
            for store, v in ((self.designs, M), (self.means, mean), (self.sds, sd), (self.lows, M.min(0))):
                store.append(v)
        self.extra = {f: len(continuous) + i for i, f in enumerate(f for f in ("quadratic_age", "age_traffic") if f in self.forms)}
        self.usable = np.ones((len(self.forms), self.Q), bool)
        for i, form in enumerate(self.forms):
            self.usable[i, [j for f, j in self.extra.items() if f != form]] = False
        self.M, self.mean, self.sd, self.low = self.designs[0], self.means[0], self.sds[0], self.lows[0]
        self.ids, self.start, self.seg = np.unique(df[segment_col].to_numpy(), return_index=True, return_inverse=True)
        self.S, self.n = len(self.ids), len(df)
        self.nobs = np.bincount(self.seg)
        self.pos = np.arange(self.n) - self.start[self.seg]
        self.N = self.n - self.S
        g = self.ids if blocks is None else (self.ids // int(blocks) if not isinstance(blocks, str) else df[blocks].to_numpy()[self.start])
        self.block_of = np.unique(g, return_inverse=True)[1]
        self.block, self.nb = self.block_of[self.seg], int(self.block_of.max()) + 1

    def _check_forms(self, log, time_col, traffic, continuous):
        unknown = [f for f in self.forms if f not in FORMS]
        if unknown or not self.forms or len(set(self.forms)) < len(self.forms):
            raise ValueError(f"forms must be distinct names from {list(FORMS)}")
        if self.forms != ("power",) and not log:
            raise ValueError("functional forms need the untransformed data (log=True)")
        if {"exponential_age", "quadratic_age", "age_traffic"} & set(self.forms) and time_col not in continuous:
            raise ValueError("the age forms need time_col among the continuous variables")
        if "age_traffic" in self.forms and traffic not in continuous:
            raise ValueError("age_traffic needs the traffic variable among the continuous variables")


# ---------------------------------------------------------------- numerical core
@njit(cache=True)
def _inv(A):
    """Inverse of a symmetric positive definite matrix; empty when it is not."""
    n = len(A)
    L, d = np.zeros((n, n)), np.sqrt(np.maximum(np.diag(A), 1e-300))
    for i in range(n):
        for j in range(i + 1):
            v = A[i, j] / d[i] / d[j]
            for q in range(j):
                v -= L[i, q] * L[j, q]
            if i == j:
                if not v > 1e-11:
                    return np.zeros((0, 0))
                L[i, i] = math.sqrt(v)
            else:
                L[i, j] = v / L[j, j]
    J = np.zeros((n, n))
    for i in range(n):
        J[i, i] = 1 / L[i, i]
        for j in range(i):
            v = 0.0
            for q in range(j, i):
                v -= L[i, q] * J[q, j]
            J[i, j] = v / L[i, i]
    O = J.T @ J
    for i in range(n):
        for j in range(n):
            O[i, j] /= d[i] * d[j]
    return O


@njit(cache=True)
def _gram(code, G, act, r1, r2, S, m):
    """Cross products of the transformed regressors and response. Order: constant (or drift), terms, [long-run level], response."""
    p, y = len(act), G.shape[1] - 1
    ff, cc, cp, pp, c2, p2, d2 = G[0], G[1], G[2], G[3], G[4], G[5], G[6]
    q = p + (1 if code == 3 else 0)
    A, ix = np.zeros((q + 1, q + 1)), np.append(act, y)
    if code == 3:
        w = 1 - r1 * r1
        for i in range(p):
            a = act[i]
            for j in range(p):
                A[i, j] = w * ff[a, act[j]] + cc[a, act[j]]
            A[i, p] = w * ff[a, 0] + (1 - r1) * cc[a, 0]
            A[i, q] = w * ff[a, y] + cc[a, y] - r1 * cp[a, y]
        A[p, p] = w * S + (1 - r1) ** 2 * m
        A[p, q] = w * ff[0, y] + (1 - r1) * (cc[0, y] - r1 * cp[0, y])
        A[q, q] = w * ff[y, y] + cc[y, y] - 2 * r1 * cp[y, y] + r1 * r1 * pp[y, y]
        for i in range(q + 1):
            for j in range(i):
                A[i, j] = A[j, i]
        return A
    for i in range(p + 1):
        a = ix[i]
        for j in range(p + 1):
            b = ix[j]
            if code == 0:
                A[i, j] = ff[a, b] + cc[a, b]
            elif code == 1:
                A[i, j] = (1 - r1 * r1) * ff[a, b] + cc[a, b] - r1 * (cp[a, b] + cp[b, a]) + r1 * r1 * pp[a, b]
            elif code == 2:
                A[i, j] = cc[a, b] - cp[a, b] - cp[b, a] + pp[a, b]
            else:
                A[i, j] = (cc[a, b] - r1 * (cp[a, b] + cp[b, a]) + r1 * r1 * pp[a, b] - r2 * (c2[a, b] + c2[b, a])
                           + r1 * r2 * (p2[a, b] + p2[b, a]) + r2 * r2 * d2[a, b])
    if code == 2:                                       # the constant is the yearly drift
        for j in range(1, p + 1):
            A[0, j] = A[j, 0] = cc[0, ix[j]] - cp[0, ix[j]]
        A[0, 0] = m
    return A


@njit(cache=True)
def _solve(A):
    q = len(A) - 1
    I = _inv(A[:q, :q].copy())
    if len(I) == 0:
        return I, np.zeros(q), np.inf
    b = I @ A[:q, q].copy()
    return I, b, A[q, q] - b @ A[:q, q].copy()


@njit(cache=True)
def _obj(code, G, act, r, S, m):
    q = _solve(_gram(code, G, act, r, 0.0, S, m))[2]
    return (S + m) * math.log(max(q, 1e-12)) - S * math.log(max(1 - r * r, 1e-12)) if np.isfinite(q) else np.inf


@njit(cache=True)
def _persistence(code, G, act, S, m, lo, hi, w1, w2):
    """Persistence parameters: exact profile likelihood for AR(1) and near unit root, conditional likelihood for AR(2)."""
    if code == 0 or code == 2:
        return 0.0, 0.0, True
    if code != 6:
        if code == 1:
            lo, hi = -.99, .99
        n = 12
        v = np.array([_obj(code, G, act, lo + (hi - lo) * i / n, S, m) for i in range(n + 1)])
        best, g = int(np.argmin(v)), (math.sqrt(5) - 1) / 2
        a, b = lo + (hi - lo) * max(best - 1, 0) / n, lo + (hi - lo) * min(best + 1, n) / n
        c, d = b - g * (b - a), a + g * (b - a)
        fc, fd = _obj(code, G, act, c, S, m), _obj(code, G, act, d, S, m)
        while b - a > 1e-6:
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - g * (b - a)
                fc = _obj(code, G, act, c, S, m)
            else:
                a, c, fc = c, d, fd
                d = a + g * (b - a)
                fd = _obj(code, G, act, d, S, m)
        return (a + b) / 2, 0.0, True
    if np.isfinite(w1):
        q, r1, r2 = _ar2_descent(G, act, w1, w2, S, m)
        return r1, r2, np.isfinite(q)
    best, o1, o2 = np.inf, 0.0, 0.0
    for s1, s2 in ((.9, 0.0), (1.5, -.6), (.5, .3)):
        q, r1, r2 = _ar2_descent(G, act, s1, s2, S, m)
        if q < best:
            best, o1, o2 = q, r1, r2
    return o1, o2, np.isfinite(best)


@njit(cache=True)
def _ar2_map(G, act, r1, r2, S, m):
    """Sum of squares at (r1, r2) with the best coefficients, and the best stationary (r1, r2) given those coefficients."""
    _, b, q = _solve(_gram(6, G, act, r1, r2, S, m))
    if not np.isfinite(q):
        return q, r1, r2
    h, ix, p = np.zeros(6), np.append(act, G.shape[1] - 1), len(act)
    for i in range(p + 1):
        ci = -b[i] if i < p else 1.0
        for j in range(p + 1):
            c = ci * (-b[j] if j < p else 1.0)
            for z in range(6):
                h[z] += c * G[z + 1, ix[i], ix[j]]
    t = h[2] * h[5] - h[4] * h[4]
    if t <= 0:
        return q, r1, r2
    n1, n2 = (h[1] * h[5] - h[3] * h[4]) / t, (h[3] * h[2] - h[1] * h[4]) / t
    k2 = min(max(n2, -.999), .999)
    k1 = min(max(n1 / (1 - k2), -.999), .999)
    return q, k1 * (1 - k2), k2


@njit(cache=True)
def _ar2_descent(G, act, r1, r2, S, m):
    """Alternate between coefficients and persistence, with extrapolated steps (SQUAREM) that are kept only when they lower the sum of squares."""
    old = np.inf
    for it in range(200):
        q, a1, a2 = _ar2_map(G, act, r1, r2, S, m)
        if not np.isfinite(q) or (old - q < 1e-10 * q and it > 1):
            break
        old = q
        _, b1, b2 = _ar2_map(G, act, a1, a2, S, m)
        d1, d2, v1, v2 = a1 - r1, a2 - r2, b1 - 2 * a1 + r1, b2 - 2 * a2 + r2
        g = max(math.sqrt((d1 * d1 + d2 * d2) / max(v1 * v1 + v2 * v2, 1e-300)), 1.0)
        if g < 1e8:
            c1, c2 = r1 + 2 * g * d1 + g * g * v1, r2 + 2 * g * d2 + g * g * v2
            if abs(c2) < .999 and abs(c1) < .999 * (1 - c2) and _solve(_gram(6, G, act, c1, c2, S, m))[2] <= q:
                r1, r2 = c1, c2
                continue
        r1, r2 = b1, b2
    return q, r1, r2


@njit(cache=True)
def _row(code, M, t, k, act, r1, r2, x):
    """Transformed regressors (into x) and response of row t, the (k+1)-th observation of its segment. False if the likelihood does not use the row."""
    p, y = len(act), M.shape[1] - 1
    if code == 0:
        for i in range(p):
            x[i] = M[t, act[i]]
        return True, M[t, y]
    if k == 0:
        if code == 2 or code == 6:
            return False, 0.0
        f = math.sqrt(max(1 - r1 * r1, 0))
        for i in range(p):
            x[i] = f * M[t, act[i]]
        if code == 3:
            x[p] = f
        return True, f * M[t, y]
    if code == 1:
        for i in range(p):
            x[i] = M[t, act[i]] - r1 * M[t - 1, act[i]]
        return True, M[t, y] - r1 * M[t - 1, y]
    if code == 2:
        x[0] = 1.0
        for i in range(1, p):
            x[i] = M[t, act[i]] - M[t - 1, act[i]]
        return True, M[t, y] - M[t - 1, y]
    if code == 3:
        for i in range(p):
            x[i] = M[t, act[i]]
        x[p] = 1 - r1
        return True, M[t, y] - r1 * M[t - 1, y]
    h, z = (r2, t - 2) if k >= 2 else (0.0, t - 1)
    for i in range(p):
        x[i] = M[t, act[i]] - r1 * M[t - 1, act[i]] - h * M[z, act[i]]
    return True, M[t, y] - r1 * M[t - 1, y] - h * M[z, y]


@njit(cache=True)
def _one_step(code, M, rows, pos, act, b, r1, r2, cap, lo, hi, raw=False):
    """Prediction (log scale) of each row from its segment's earlier rows (NaN for first observations). raw: the response in M is not logged. With cap 1 a prediction cannot exceed the previous level; 2 exempts independent errors."""
    q, y, x, out = len(b), M.shape[1] - 1, np.zeros(len(b)), np.full(len(rows), np.nan)
    for i in range(len(rows)):
        t = rows[i]
        if pos[t] == 0:
            continue
        e = _row(code, M, t, pos[t], act, r1, r2, x)[1]
        for j in range(q):
            e -= x[j] * b[j]
        out[i] = math.log(max(M[t, y] - e, 1e-6)) if raw else M[t, y] - e
        if cap == 1 or (cap == 2 and code != 0):
            out[i] = max(min(out[i], math.log(M[t - 1, y]) if raw else M[t - 1, y], hi), lo)
    return out


@njit(cache=True)
def _score(code, M, rows, pos, block, act, b, r1, r2, I, nb, cap, lo, hi, raw):
    """One-step residual sum of squares (log scale) on the transitions, and the covariance of the coefficients clustered on blocks."""
    q, y, x, rss = len(b), M.shape[1] - 1, np.zeros(len(I)), 0.0
    U = np.zeros((nb, len(I)))
    for t in rows:
        used, e = _row(code, M, t, pos[t], act, r1, r2, x)
        if not used:
            continue
        for i in range(q):
            e -= x[i] * b[i]
        if code == 3:                                   # derivative with respect to the persistence, see _nur_information
            x[q] = 0.0 if pos[t] == 0 else M[t - 1, y] - b[q - 1]
        for i in range(len(I)):
            U[block[t], i] += x[i] * e
        if pos[t] > 0:
            if raw:
                e, now, before = math.log(M[t, y]) - math.log(max(M[t, y] - e, 1e-6)), math.log(M[t, y]), math.log(M[t - 1, y])
            else:
                now, before = M[t, y], M[t - 1, y]
            if cap == 1 or (cap == 2 and code != 0):
                rss += (now - max(min(now - e, before, hi), lo)) ** 2
            else:
                rss += e * e
    J, B = U @ I, 0
    for a in range(nb):
        if np.any(U[a] != 0):
            B += 1
    V = (J.T @ J) * (B / max(B - 1, 1))
    return rss, V[:q, :q].copy()


@njit(cache=True)
def _nur_information(G, act, r, S, m, mu):
    """Inverse cross products of the near-unit-root coefficients together with the persistence.

    With covariates in levels the lagged response is itself a regressor, so its coefficient (the persistence) is correlated with the others. In the
    AR(1) and AR(2) models persistence acts on the errors only, and the two blocks are independent."""
    A, y = _gram(3, G, act, r, 0.0, S, m), G.shape[1] - 1
    q = len(A) - 1
    for i in range(q - 1):
        A[i, q] = A[q, i] = G[2][act[i], y] - mu * G[1][act[i], 0]
    A[q - 1, q] = A[q, q - 1] = (1 - r) * (G[3][0, y] - m * mu)
    A[q, q] = G[3][y, y] - 2 * mu * G[3][0, y] + m * mu * mu
    return _inv(A)


@njit(cache=True)
def _icc(M, rows, pos, act, G, S, m):
    """Intraclass correlation of the static residuals between segments (one-way analysis of variance)."""
    _, b, q = _solve(_gram(0, G, act, 0.0, 0.0, S, m))
    if not np.isfinite(q):
        return 1.0
    n, y, sb, s, k, tot, n2 = S + m, M.shape[1] - 1, 0.0, 0.0, 0, 0.0, 0.0
    for h in range(len(rows) + 1):
        if h == len(rows) or pos[rows[h]] == 0:
            if k:
                sb += s * s / k
                n2 += k * k
            s, k = 0.0, 0
            if h == len(rows):
                break
        e = M[rows[h], y]
        for i in range(len(act)):
            e -= M[rows[h], act[i]] * b[i]
        s, k, tot = s + e, k + 1, tot + e * e
    msw, msb, n0 = (tot - sb) / max(n - S, 1), sb / max(S - 1, 1), (n - n2 / n) / max(S - 1, 1)
    v = max((msb - msw) / n0, 0.0)
    return v / max(v + msw, 1e-12)


@njit(cache=True)
def _fit(code, M, rows, pos, block, nb, G, nz, S, m, mask, o):
    """Fit one cluster. o: rule, alpha, max VIF, continuous terms, minimum rows per level, cap, low, high, drift <= 0, rho low, rho high, interior margin,
    minimum rows, minimum mean length, maximum ICC (the last four for near unit root), largest root of AR(1) and AR(2), response not logged. Coefficients refer to the standardised terms."""
    none, none2, info = np.zeros(0), np.zeros((0, 0)), np.zeros(6)
    bad = (False, np.zeros(0, np.int64), none, info, none2, none2)
    rule, alpha, max_vif, ncont, minlev, cap, lo, hi = o[0] > 0, o[1], o[2], int(o[3]), o[4], int(o[5]), o[6], o[7]
    y, act = M.shape[1] - 1, [0]
    C = G[1] - G[2] - G[2].T + G[3] if code == 2 else G[0] + G[1]
    n = m if code == 2 else S + m
    mu = G[1][0] - G[2][0] if code == 2 else C[0]
    if m < 2 or (code == 3 and (n < o[12] or n / S < o[13])):
        return bad
    for j in range(1, y):
        if mask[j - 1] and C[j, j] - mu[j] ** 2 / n > 1e-9 * n and (j <= ncont or nz[1 if code == 2 else 0, j] >= minlev):
            act.append(j)
    while len(act) > 2:                                 # variance inflation in the design that this structure uses
        a = np.array(act[1:])
        V = np.zeros((len(a), len(a)))
        for i in range(len(a)):
            for j in range(len(a)):
                V[i, j] = C[a[i], a[j]] - mu[a[i]] * mu[a[j]] / n
        I = _inv(V.copy())
        if len(I) == 0:                                 # exactly collinear
            act.pop()
            continue
        v = np.diag(I) * np.diag(V)
        w = int(np.argmax(v))
        if v[w] <= max_vif:
            break
        act.pop(w + 1)
    r1, r2 = np.nan, np.nan
    while True:
        a = np.array(act)
        r1, r2, ok = _persistence(code, G, a, S, m, o[9], o[10], r1, r2)
        if not ok:
            return bad
        I, b, q = _solve(_gram(code, G, a, r1, r2, S, m))
        if not np.isfinite(q) or (o[8] > 0 and code == 2 and b[0] > 0):
            return bad
        k, rows_used = len(b), m if code == 2 or code == 6 else S + m
        if rows_used <= k:
            return bad
        s2 = q / (rows_used - k)
        if code == 3:
            I = _nur_information(G, a, r1, S, m, b[k - 1])
            if len(I) == 0:
                return bad
        if rule and len(a) > 1:                         # least significant term out, by the model's standard error first
            z = np.abs(b[1:len(a)]) / np.sqrt(np.maximum(s2 * np.diag(I)[1:len(a)], 1e-300))
            w = int(np.argmin(z))
            if math.erfc(z[w] / math.sqrt(2)) > alpha:
                act.pop(w + 1)
                continue
        rss, VB = _score(code, M, rows, pos, block, a, b, r1, r2, I, nb, cap, lo, hi, o[16] > 0)
        if rule and len(a) > 1:                         # then by the one clustered on blocks
            z = np.abs(b[1:len(a)]) / np.sqrt(np.maximum(np.diag(VB)[1:len(a)], 1e-300))
            w = int(np.argmin(z))
            if math.erfc(z[w] / math.sqrt(2)) > alpha:
                act.pop(w + 1)
                continue
        info[0], info[1], info[2], info[4] = r1, r2, rss, s2
        if code == 1 or code == 6:                      # at a unit root the constant is not identified: that model is a random walk with drift
            d = r1 * r1 + 4 * r2
            if (math.sqrt(-r2) if d < 0 else (abs(r1) + math.sqrt(d)) / 2) > o[15]:
                return bad
        info[3] = k + (3 if code == 6 else 2 if code == 1 or code == 3 else 1)
        if code == 3:
            if r1 < o[9] + o[11] or r1 > o[10] - o[11] / 10:
                return bad
            if o[14] < 1:
                info[5] = _icc(M, rows, pos, a, G, S, m)
                if info[5] > o[14]:
                    return bad
        return True, a[1:] - 1, b, info, s2 * I[:k, :k].copy(), VB


class ClusterFit:
    """One cluster's model. ``rss`` is the one-step sum of squares on ``n_transitions`` observations, ``k`` counts coefficients, persistence and variance."""

    def __init__(self, panel, code, kept, b, info, V, VB, S, m, form=0):
        self.terms, self.code, self.kept, self.b, self.V, self.V_block = [panel.terms[i] for i in kept], int(code), kept, b, V, VB
        self.structure, self.n_segments, self.n_transitions = NAMES[int(code)], S, m
        self.rho1, self.rho2, self.rss, self.k, self.sigma, self.icc = info[0], info[1], info[2], int(info[3]), math.sqrt(info[4]), info[5]
        self.form_index, self.form = form, panel.forms[form]
        if self.form in panel.extra and panel.extra[self.form] not in kept:      # without its own term the form is the simpler one
            self.form = {"quadratic_age": "exponential_age", "age_traffic": "power"}[self.form]
        self._mean, self._sd = panel.means[form][kept], panel.sds[form][kept]

    def coefficients(self) -> pd.DataFrame:
        """Coefficients in the units of the variables as the cluster's functional form transforms them, with model and block-clustered standard errors and p-values."""
        k, T = len(self.kept), np.eye(len(self.b))
        T[range(1, k + 1), range(1, k + 1)] = 1 / self._sd
        if self.code != 2:                              # centring moves only the constant; a random walk has none, its first entry is the drift
            T[0, 1:k + 1] = -self._mean / self._sd
        b, out = T @ self.b, {"term": ["drift" if self.code == 2 else "Intercept"] + self.terms + ["long_run_level"] * (self.code == 3)}
        out["coefficient"] = b
        for name, V in (("model", self.V), ("block", self.V_block)):
            se = np.sqrt(np.maximum(np.diag(T @ V @ T.T), 0))
            out["se_" + name], out["p_" + name] = se, [math.erfc(abs(x) / max(s, 1e-300) / math.sqrt(2)) for x, s in zip(b, se)]
        return pd.DataFrame(out)


class _Cluster:
    """Cross products of one cluster, so that any specification of it is fitted quickly. They are formed for a functional form when it is first needed."""

    def __init__(self, D, inside, old=None, form=0):
        """``old``: the cluster before a move; only the segments that changed are then added or removed."""
        self.D, self.inside, self.rows = D, inside, np.flatnonzero(inside[D.seg])
        if old is None or form not in old.sums:
            self.S, self.m, G, nz = self._sums(self.rows, form)
        else:
            a, b = (self._sums(np.flatnonzero(w[D.seg]), form) if w.any() else (0, 0, 0., 0.) for w in (inside & ~old.inside, old.inside & ~inside))
            self.S, self.m, G, nz = (o + x - y for o, x, y in zip((old.S, old.m, *old.sums[form]), a, b))
        self.sums = {form: (G, nz)}

    @property
    def G(self):
        return self.of(0)[0]

    @property
    def nz(self):
        return self.of(0)[1]

    def of(self, form):
        if form not in self.sums:
            self.sums[form] = self._sums(self.rows, form)[2:]
        return self.sums[form]

    def _sums(self, r, form):
        D, M = self.D, self.D.designs[form]
        f, c = r[D.pos[r] == 0], r[D.pos[r] > 0]
        e = c[D.pos[c] > 1]
        F, A, P, E, P1, L = M[f], M[c], M[c - 1], M[e], M[e - 1], M[e - 2]
        G = np.ascontiguousarray(np.stack([F.T @ F, A.T @ A, A.T @ P, P.T @ P, E.T @ L, P1.T @ L, L.T @ L]))
        j, nz = slice(1 + D.n_cont, 1 + D.Q), np.zeros((2, M.shape[1]))
        if D.Q > D.n_cont:
            nz[0, j] = (M[r][:, j] > D.lows[form][j] + 1e-9).sum(0)
            nz[1, j] = (np.abs(A[:, j] - P[:, j]) > 1e-9).sum(0)
        return len(f), len(c), G, nz

    def fit(self, code, mask, options):
        """code: structure + _FORM * position of the functional form."""
        D, form, code = self.D, int(code) // _FORM, int(code) % _FORM
        if D.forms[form] == "linear":
            options = options.copy()
            options[16] = 1
        G, nz = self.of(form)
        o = _fit(code, D.designs[form], self.rows, D.pos, D.block, D.nb, G, np.stack([np.minimum(nz[0], self.S + self.m - nz[0]), nz[1]]), self.S, self.m,
                 np.asarray(mask, bool), options)
        return ClusterFit(D, code, *o[1:], self.S, self.m, form) if o[0] else None


def _predict(panel, f, rows, o):
    """One-step predictions (log scale) of rows by one fitted cluster."""
    return _one_step(f.code, panel.designs[f.form_index], rows, panel.pos, np.append(0, f.kept + 1), f.b, f.rho1, f.rho2, int(o[5]), o[6], o[7], panel.forms[f.form_index] == "linear")


def _options(panel, significance=True, alpha=.05, max_vif=10., min_level_rows=10, cap=True, psi_range=(1e-6, 5.), drift_negative=True, rho_bounds=(.85, .999),
             rho_margin=.005, nur_min_rows=800, nur_min_length=4., nur_max_icc=.7, max_root=.98):
    return np.array([significance, alpha, max_vif, panel.n_cont, min_level_rows, 2 if cap == "dynamic" else bool(cap), math.log(psi_range[0]), math.log(psi_range[1]), drift_negative, *rho_bounds, rho_margin,
                     nur_min_rows, nur_min_length, nur_max_icc, max_root, 0], float)


def fit_cluster_structure(panel: PavementPanel, structure: str, variables: Optional[Sequence[str]] = None, segments=None, significance: bool = False, form: Optional[str] = None,
                          **limits) -> Optional[ClusterFit]:
    """Fit one error structure to some segments of a panel (all by default). variables: names of variables or single terms; None for all.
    form: one of the panel's functional forms, its first by default.
    ``limits`` are the model options of :class:`PavementJointSearch`. Returns None when the model is not admissible."""
    want = set(panel.terms if variables is None else variables)
    dummies = [c for c in panel.args["categorical"] for _ in panel.levels[c]]
    mask = np.array([t in want or (i >= panel.n_cont and dummies[i - panel.n_cont] in want) for i, t in enumerate(panel.terms)], bool)
    unknown = want - set(panel.terms) - set(panel.args["categorical"])
    if unknown:
        raise ValueError(f"unknown variables: {sorted(unknown)}")
    inside = np.ones(panel.S, bool) if segments is None else np.isin(panel.ids, np.asarray(list(segments)))
    i = 0 if form is None else panel.forms.index(form)
    return _Cluster(panel, inside, form=i).fit(STRUCTURES[structure] + _FORM * i, mask, _options(panel, significance, **limits))


class PavementJointResult:
    def __init__(self, panel, labels, fits, bic, trace, stages, n_fits, options):
        self.panel, self.labels, self.fits, self.bic, self.trace, self.stages, self.n_fits, self.options = panel, labels, fits, bic, trace, stages, n_fits, options
        self.n_clusters, self.rss = len(fits), sum(f.rss for f in fits)

    def assignment(self) -> pd.Series:
        """Cluster (1, 2, ...) of each segment."""
        return pd.Series(self.labels + 1, index=self.panel.ids, name="cluster")

    def coefficients(self) -> pd.DataFrame:
        return pd.concat([f.coefficients().assign(cluster=k + 1, structure=f.structure, form=f.form) for k, f in enumerate(self.fits)], ignore_index=True)

    def predict_one_step(self, panel: Optional[PavementPanel] = None, labels=None) -> np.ndarray:
        """Predicted log response of every row from the segment's earlier rows; NaN for first observations. Rows follow ``panel.frame``."""
        panel, labels = panel or self.panel, self.labels if labels is None else np.asarray(labels)
        out = np.full(panel.n, np.nan)
        for k, f in enumerate(self.fits):
            r = np.flatnonzero((labels == k)[panel.seg])
            out[r] = _predict(panel, f, r, self.options)
        return out


class PavementJointSearch:
    """Simulated annealing over membership, variables, error structure and functional form, then exchange of segments and a final pass over the specification.

    The schedule (temperature 10, cooling 0.97, three neighbours, scale 80, up to 80 segments moved) is that of the published search. As in
    ``PavementCLROptimizer`` a move is compared with the current state and the number of segments moved shrinks with the temperature.
    significance: keep only terms with p <= alpha (model and block-clustered standard error). Set False to select by BIC alone.
    forms: functional forms to choose from, all forms of the panel by default (a panel has the power form only unless told otherwise). Each cluster has its own.
    merge_split: attempts, after the other stages, to merge two clusters and split another, which moving single segments cannot do.
    limits: ``max_vif``, ``min_level_rows``, ``cap``, ``psi_range``, ``drift_negative``, ``rho_bounds``, ``rho_margin``, ``nur_min_rows``, ``nur_min_length``, ``nur_max_icc``, ``max_root``.
    cap: no prediction above the segment's previous level (condition does not improve without treatment). True for every error structure; "dynamic" exempts
    independent errors, which then collect the segments whose condition rises; False for none.
    max_root: AR(1) and AR(2) fits with a larger root are not admissible. Closer to 1 their constant is not identified and they imitate a random walk with drift.
    """

    def __init__(self, panel: PavementPanel, n_clusters: int, seed: int = 0, significance: bool = True, alpha: float = .05, structures: Sequence[str] = tuple(STRUCTURES), min_observations: int = 400,
                 temp_init: float = 10., cooling_rate: float = .97, temp_min: float = 1e-10, n_neighbors: int = 3, boltzmann: float = 80., n_changes: int = 80, shrink_moves: bool = True,
                 flip_prob: float = .3, structure_prob: float = .15, exchange: bool = True, choose: bool = True, merge_split: int = 0, forms: Optional[Sequence[str]] = None, **limits):
        if n_clusters < 1 or n_clusters * min_observations > panel.n:
            raise ValueError("n_clusters does not fit min_observations and the data")
        unknown = [s for s in structures if s not in STRUCTURES]
        if unknown or not structures:
            raise ValueError(f"structures must come from {list(STRUCTURES)}")
        forms = panel.forms if forms is None else tuple(forms)
        if not forms or any(f not in panel.forms for f in forms):
            raise ValueError(f"forms must come from the panel's {list(panel.forms)}")
        self.n_forms = len(forms)
        self.D, self.K, self.rng, self.min_obs = panel, int(n_clusters), np.random.default_rng(seed), min_observations
        self.cand, self.o, self.nfit = [STRUCTURES[s] + _FORM * panel.forms.index(f) for f in forms for s in structures], _options(panel, significance, alpha, **limits), 0
        self.T0, self.cool, self.Tmin, self.nn, self.B, self.n_changes = temp_init, cooling_rate, temp_min, n_neighbors, boltzmann, n_changes
        self.shrink, self.p_flip, self.p_code, self.do_exchange, self.do_choose, self.n_merge = shrink_moves, flip_prob, structure_prob, exchange, choose, merge_split

    @staticmethod
    def bic(fits, N) -> float:
        """Joint BIC on N transitions; the K - 1 cluster shares are counted as parameters."""
        if any(f is None for f in fits):
            return np.inf
        return N * (1 + math.log(2 * math.pi) + math.log(max(sum(f.rss for f in fits), 1e-10) / N)) + (sum(f.k for f in fits) + len(fits) - 1) * math.log(N)

    def _enough(self, z):
        return np.bincount(z, self.D.nobs, minlength=self.K).min() >= self.min_obs

    def _refit(self, z, masks, codes, old=None):
        """Fits of all clusters; those that a move did not touch are taken from ``old`` = (z, masks, codes, fits). Each fit carries its cross products."""
        out = []
        for k in range(self.K):
            w, before = z == k, None if old is None else old[3][k]
            same = before is not None and np.array_equal(w, before.cluster.inside)
            if same and codes[k] == old[2][k] and np.array_equal(masks[k], old[1][k]):
                out.append(before)
                continue
            self.nfit += 1
            C = before.cluster if same else _Cluster(self.D, w, None if before is None else before.cluster, int(codes[k]) // _FORM)
            f = C.fit(codes[k], masks[k], self.o)
            if f is None:                                # one inadmissible cluster rules the move out
                return [None] * self.K
            f.cluster = C
            out.append(f)
        return out

    def _start(self):
        """K-means on each segment's own regression on the first three continuous variables; random when that leaves a cluster too small."""
        from sklearn.cluster import KMeans
        D, r = self.D, self.rng
        v = min(3, D.n_cont)
        z = r.integers(0, self.K, D.S)
        ok = np.flatnonzero(D.nobs >= 3)
        if v and len(ok) >= self.K > 1:
            sd = D.sd[:v]
            B = np.array([np.linalg.lstsq(D.M[D.start[s]:D.start[s] + D.nobs[s], :v + 1], D.y[D.start[s]:D.start[s] + D.nobs[s]], rcond=None)[0][1:] / sd for s in ok])
            z[ok] = KMeans(self.K, n_init=10, random_state=int(r.integers(2**31))).fit_predict(B)
        for _ in range(1000):
            if self._enough(z):
                return z
            z = r.integers(0, self.K, D.S)
        raise ValueError("no start gives every cluster min_observations rows")

    def _near(self, code):
        """Specifications that differ from ``code`` in the error structure or in the functional form, not in both."""
        return [c for c in self.cand if c != code and (c % _FORM == code % _FORM or c // _FORM == code // _FORM)]

    def _propose(self, st, scale):
        z, masks, codes = st[1:4]
        r, D, K = self.rng, self.D, self.K
        n = min(max(1, round(self.n_changes * scale)), D.S)
        for _ in range(200):
            y = z.copy()
            if K > 1:
                s = r.choice(D.S, n, replace=False)
                y[s] = (y[s] + r.integers(1, K, n)) % K
            if self._enough(y):
                break
        else:
            y = z.copy()
        masks, codes = masks.copy(), codes.copy()
        if D.Q and r.random() < self.p_flip:
            masks[r.integers(K), r.integers(D.Q)] ^= True
        if len(self.cand) > 1 and r.random() < self.p_code:
            k = r.integers(K)
            near = self._near(codes[k])
            if self.n_forms > 1 and r.random() < .5:     # as often the form as the error structure
                near = [c for c in near if c % _FORM == codes[k] % _FORM] or near
            elif self.n_forms > 1:
                near = [c for c in near if c // _FORM == codes[k] // _FORM] or near
            codes[k] = r.choice(near)
        f = self._refit(y, masks, codes, st[1:])
        return self.bic(f, D.N), y, masks, codes, f

    def run(self) -> PavementJointResult:
        D, K = self.D, self.K
        z, masks = self._start(), np.ones((K, D.Q), bool)
        for c in self.cand:                              # first structure that every cluster admits
            codes = np.full(K, c)
            f = self._refit(z, masks, codes)
            if all(x is not None for x in f):
                break
        else:
            raise ValueError("no error structure is admissible at the start")
        masks = np.array([np.isin(np.arange(D.Q), x.kept) for x in f]).reshape(K, D.Q)
        cur = best = (self.bic(f, D.N), z, masks, codes, f)
        self.trace, stages, T = [best[0]], {"start": best[0]}, self.T0
        while T > self.Tmin:
            for _ in range(self.nn):
                new = self._propose(cur, T / self.T0 if self.shrink else 1.0)
                if new[0] < cur[0] or self.rng.random() < math.exp(-min((new[0] - cur[0]) / self.B / T, 700)):
                    cur = new
                    if cur[0] < best[0]:
                        best = cur
            self.trace.append(best[0])
            T *= self.cool
        stages["annealing"] = best[0]
        best = best[:4] + (self._refit(*best[1:4]),)     # cross products afresh, without accumulated rounding
        best = self._descend(best, stages)
        for _ in range(self.n_merge if K > 1 else 0):
            new = self._merge_split(best)
            if new is not None:
                new = self._descend(new, bound=best[0] + 100)
                if new[0] < best[0] - 1e-6:
                    best = new
            self.trace.append(best[0])
        while self.n_forms > 1:                         # so far one of the two was changed at a time; now every pair of form and error structure
            new = self._descend(self._choose(best, every=True))
            self.trace.append(min(new[0], best[0]))
            if not new[0] < best[0] - 1e-6:
                break
            best = new
        stages["final"] = best[0]
        for f in best[4]:
            del f.cluster
        return PavementJointResult(D, best[1], best[4], best[0], self.trace, stages, self.nfit, self.o)

    def _descend(self, st, stages=None, bound=np.inf):
        """Segments, then specification, in turn until neither helps. A state still above ``bound`` after the first exchange is not pursued."""
        stages = {} if stages is None else stages
        while True:
            old = st[0]
            if self.do_exchange and self.K > 1:
                st = self._exchange(st)
                stages.setdefault("exchange", st[0])
            if st[0] > bound:
                return st
            if self.do_choose:
                st = self._choose(st)
                stages.setdefault("specification", st[0])
            self.trace.append(min(st[0], self.trace[-1]))
            if not st[0] < old - 1e-6:
                return st

    def _merge_split(self, st):
        """Give cluster b's segments to cluster a, and b half of another cluster: its worst predicted half, or a random one."""
        _, z, masks, codes, fits = st
        r = self.rng
        a, b = r.choice(self.K, 2, replace=False)
        y, masks, codes = z.copy(), masks.copy(), codes.copy()
        y[y == b] = a
        c = r.choice([k for k in range(self.K) if k != b])
        s = np.flatnonzero(y == c)
        score = self.segment_errors(fits)[s, z[s]] / np.maximum(self.D.nobs[s] - 1, 1) if r.random() < .5 else r.random(len(s))
        y[s[np.argsort(-score, kind="stable")[: len(s) // 2]]] = b
        masks[b], codes[b] = masks[c], r.choice(self.cand)
        if not self._enough(y):
            return None
        f = self._refit(y, masks, codes, st[1:])
        v = self.bic(f, self.D.N)
        return (v, y, masks, codes, f) if np.isfinite(v) else None

    def segment_errors(self, fits) -> np.ndarray:
        """One-step squared error of every segment under every cluster's model."""
        D, rows, E = self.D, np.arange(self.D.n), np.zeros((self.D.S, len(fits)))
        for k, f in enumerate(fits):
            e = (D.y - _predict(D, f, rows, self.o)) ** 2
            E[:, k] = np.bincount(D.seg, np.where(np.isfinite(e), e, 0), minlength=D.S)
        return E

    def _exchange(self, st):
        """Move segments to the cluster that predicts them best and fit again, as long as the BIC falls; half as many segments when it does not."""
        share = 1.0
        while share > .01:
            bic, z, masks, codes, fits = st
            E = self.segment_errors(fits)
            to, now = E.argmin(1), E[np.arange(self.D.S), z]
            gain = now - E.min(1)
            order = np.argsort(-gain, kind="stable")
            order = order[gain[order] > 1e-12]
            order = order[:max(1, int(len(order) * share))]
            if not len(order):
                break
            y = z.copy()
            y[order] = to[order]
            if self._enough(y):
                f = self._refit(y, masks, codes, st[1:])
                b = self.bic(f, self.D.N)
                if b < bic - 1e-7:
                    st = (b, y, masks, codes, f)
                    continue
            share /= 2
        return st

    def _choose(self, st, every=False):
        """Memberships fixed: add, drop or exchange terms and change the error structure or functional form of one cluster at a time while the BIC falls."""
        bic, z, masks, codes, fits = st
        masks, codes, fits, N, Q = masks.copy(), codes.copy(), list(fits), self.D.N, self.D.Q
        for k in range(self.K):
            C, memo, others = _Cluster(self.D, z == k), {}, fits[:k] + fits[k + 1:]

            def val(m, c):
                m = m & self.D.usable[c // _FORM]
                key = (m.tobytes(), c)
                if key not in memo:
                    g = C.fit(c, m, self.o)
                    self.nfit += 1
                    if g is not None:
                        g.cluster = C
                    memo[key] = (self.bic(others + [g], N), g)
                return memo[key]
            todo = self.cand
            if self.n_forms > 1 and not every:           # screen the neighbours by adding and dropping terms; the best one is then searched in full
                screen = {}
                for c in self._near(codes[k]):
                    m, v = masks[k], np.inf
                    while val(m, c)[0] < v - 1e-7:
                        v, g = val(m, c)
                        m = min((np.isin(np.arange(Q), g.kept) ^ e for e in np.eye(Q, dtype=bool)), key=lambda u: val(u, c)[0])
                    screen[c] = v
                todo = [codes[k], min(screen, key=screen.get)]
            for c in todo:
                for m in (masks[k].copy(), np.zeros(Q, bool)) + ((np.ones(Q, bool),) if every else ()):
                    v, g = val(m, c)
                    while Q:
                        if g is not None:
                            m = np.isin(np.arange(Q), g.kept)
                        E = np.eye(Q, dtype=bool)
                        T = [m ^ E[i] for i in range(Q)]
                        w = min(T, key=lambda u: val(u, c)[0])
                        if not val(w, c)[0] < v - 1e-7:
                            T = [m ^ E[i] ^ E[j] for i in np.flatnonzero(m) for j in np.flatnonzero(~m)]
                            w = min(T, key=lambda u: val(u, c)[0]) if T else w
                        if not val(w, c)[0] < v - 1e-7:
                            break
                        m = w
                        v, g = val(m, c)
                    if g is not None and v < bic - 1e-7:
                        bic, fits[k], codes[k] = v, g, c
                        masks[k] = np.isin(np.arange(Q), g.kept)
        return bic, z, masks, codes, fits

    def null_data(self, seed: int = 0) -> PavementPanel:
        """The same panel without covariate effects or clusters: the observed changes are dealt again at random among all transitions.
        Running the search on it shows how many terms and how much BIC the search finds when nothing is there."""
        D, r = self.D, np.random.default_rng(seed)
        c = np.flatnonzero(D.pos > 0)
        step = np.zeros(D.n)
        step[c] = r.permutation(D.y[c] - D.y[c - 1])
        total = np.cumsum(step)
        y = D.y[D.start][D.seg] + total - total[D.start][D.seg]
        import copy
        P = copy.copy(D)
        P.y, P.designs = y, [M.copy() for M in D.designs]
        for form, M in zip(D.forms, P.designs):
            M[:, -1] = np.exp(y) if form == "linear" else y
        P.M = P.designs[0]
        return P
