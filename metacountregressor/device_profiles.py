"""How a roadside device changes a continuous response, such as speed, along the road around it.

Rows are observations (points of trajectories) at a signed distance from the device, or from a matched reference point on segments without one::

    y = shape(d) + segment + time + individual                          the road without a device
        + treated * K(d) * (effect + device features + modifiers)       what the device changes
        + u_segment + u_individual + u_trip + e                         variation between segments, vehicles, trips and points

Every variable has a role, so that the parts stay apart: ``segment`` (road), ``device`` (its design; exists on treated rows only), ``time`` and
``individual`` (vehicle or driver).  ``K`` is 1 at the device and fades with distance; how far it reaches upstream and downstream is estimated.

:class:`DeviceProfileSearch` chooses the shape without a device, the kernel, the variables and the interactions together by BIC, with a model without any
device effect among the candidates.  An interaction needs its main effects.  Things to keep in mind:

* the device effect is a comparison between segments with and without a device, not by itself a causal effect;
* BIC counts every point, but the points of a trip are alike.  Judge a model by :func:`validate_profiles`, which searches again without the held-out
  groups, and use the standard errors clustered on groups (``se_cluster``);
* p-values are conditional on the terms that the search chose.
"""
from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components

__all__ = ["DeviceProfileResult", "DeviceProfileSearch", "ProfileRoles", "device_kernel", "grouped_folds", "validate_profiles"]

KERNELS = {"none": (), "constant": (), "exponential": ("upstream", "downstream"), "triangular": ("upstream", "downstream"),
           "plateau": ("half_width", "upstream", "downstream")}
SHAPES = ("flat", "linear", "quadratic", "piecewise")
LEVELS = ("segment", "individual", "trip")


def device_kernel(kernel: str, distance, reach: Sequence[float] = ()) -> np.ndarray:
    """``K(d)``: 1 at the device, falling to 0 upstream (d < 0) and downstream.

    ``exponential``: ``exp(-|d| / reach)``.  ``triangular``: linear to 0 at the reach.  ``plateau``: 1 within ``half_width``, then linear to 0 over the
    reach.  ``constant``: 1 everywhere.  ``none``: 0."""
    d, reach = np.asarray(distance, float), tuple(float(r) for r in reach)
    if kernel not in KERNELS or len(reach) != len(KERNELS[kernel]):
        raise ValueError(f"kernel must be one of {list(KERNELS)} with its reaches {KERNELS.get(kernel)}")
    if any(not r > 0 for r in reach):
        raise ValueError("reaches must be positive")
    if not reach:
        return np.full(d.shape, float(kernel == "constant"))
    side = np.where(d < 0, reach[-2], reach[-1])
    if kernel == "exponential":
        return np.exp(-np.abs(d) / side)
    return np.clip(1 - np.maximum(np.abs(d) - (reach[0] if kernel == "plateau" else 0), 0) / side, 0, 1)


@dataclass(frozen=True)
class ProfileRoles:
    """Which column is what.

    ``segment_id``, ``individual_id`` and ``trip_id`` give the random intercepts; the last two are optional.  A trip is one pass of one individual over
    one segment.  Numeric variables are centred at their mean (device features at the mean of the treated rows); others become indicators against
    their first level.  ``cycles``: time variables with a period, such as ``{"hour": 24}``, entering as one sine and cosine."""

    response: str
    distance: str
    treated: str
    segment_id: str
    segment: Sequence[str] = ()
    device: Sequence[str] = ()
    time: Sequence[str] = ()
    individual: Sequence[str] = ()
    cycles: Mapping[str, float] = field(default_factory=dict)
    individual_id: Optional[str] = None
    trip_id: Optional[str] = None

    def __post_init__(self):
        for name in ("segment", "device", "time", "individual"):
            value = getattr(self, name)
            object.__setattr__(self, name, (value,) if isinstance(value, str) else tuple(value))
        object.__setattr__(self, "cycles", {k: float(v) for k, v in dict(self.cycles).items()})
        used = [self.response, self.distance, self.treated, *self.variables]
        if len(set(used)) < len(used):
            raise ValueError("a column can have one role only")
        if any(not v > 0 for v in self.cycles.values()):
            raise ValueError("periods must be positive")

    @property
    def variables(self):
        return (*self.segment, *self.device, *self.time, *self.cycles, *self.individual)

    def role(self, name):
        return "time" if name in self.cycles else next(r for r in ("segment", "device", "time", "individual") if name in getattr(self, r))


class _Coding:
    """Columns of every variable, with centres, scales and levels learned from the training rows."""

    def __init__(self, df, roles, knots):
        self.roles, self.columns = roles, {}
        treated = _treated(df, roles)
        for name in roles.variables:
            v = df[name][treated] if name in roles.device else df[name]
            if v.isna().any():
                raise ValueError(f"{name!r} has missing values" + (" on treated rows" if name in roles.device else ""))
            if name in roles.cycles:
                self.columns[name] = ("cycle", roles.cycles[name])
            elif pd.api.types.is_bool_dtype(v) or not pd.api.types.is_numeric_dtype(v):
                levels = sorted(v.unique(), key=str)
                if len(levels) < 2:
                    raise ValueError(f"{name!r} does not vary")
                self.columns[name] = ("levels", levels)
            else:
                v = v.to_numpy(float)
                if not np.isfinite(v).all() or not v.std() > 1e-12 * max(1, abs(v.mean())):
                    raise ValueError(f"{name!r} does not vary or is not finite")
                self.columns[name] = ("numeric", (v.mean(), v.std()))
        self.far = float(np.abs(df[roles.distance].to_numpy(float)).max())
        if not self.far > 0:
            raise ValueError("the distances do not vary")
        self.knots = tuple(float(k) for k in knots)

    def names(self, name):
        kind, what = self.columns[name]
        return {"cycle": lambda: [f"{name}:sin", f"{name}:cos"], "levels": lambda: [f"{name}={v}" for v in what[1:]], "numeric": lambda: [name]}[kind]()

    def scales(self, name):
        kind, what = self.columns[name]
        return [what[1]] if kind == "numeric" else [1.] * len(self.names(name))

    def values(self, df, name):
        """Columns of one variable; zero for the device features of untreated rows."""
        (kind, what), rows = self.columns[name], np.ones(len(df), bool)
        if name in self.roles.device:
            rows = _treated(df, self.roles)
        v, out = df[name][rows], np.zeros((len(df), len(self.names(name))))
        if v.isna().any():
            raise ValueError(f"{name!r} has missing values" + (" on treated rows" if name in self.roles.device else ""))
        if kind == "cycle":
            a = 2 * np.pi * v.to_numpy(float) / what
            out[rows] = np.column_stack([np.sin(a), np.cos(a)])
        elif kind == "numeric":
            out[rows, 0] = (v.to_numpy(float) - what[0]) / what[1]
        else:
            new = set(v.unique()) - set(what)
            if new:
                raise ValueError(f"{name!r} has levels that the model has not seen: {sorted(new, key=str)}")
            out[rows] = np.column_stack([(v == level).to_numpy(float) for level in what[1:]])
        return out

    def shape(self, d, shape):
        x = np.asarray(d, float) / self.far
        return {"flat": [], "linear": [("distance", x)], "quadratic": [("distance", x), ("distance^2", x ** 2)],
                "piecewise": [("distance", x)] + [(f"distance>{k:g}", np.maximum(x - k / self.far, 0)) for k in self.knots]}[shape]


def _treated(df, roles):
    t = pd.to_numeric(df[roles.treated], errors="raise").to_numpy(float)
    if not np.isin(t, (0, 1)).all():
        raise ValueError(f"{roles.treated!r} must be 0 or 1")
    return t == 1


# ---------------------------------------------------------------- random intercepts
class _Mixed:
    """``V = I + s_trip ZZ' + s_individual ZZ' + s_segment ZZ'`` for given variances relative to the residual one.

    All three effects are constant within a trip, so everything follows from cross products and the sums over trips."""

    def __init__(self, df, roles):
        keys = [df[roles.segment_id]] + [df[c] for c in (roles.individual_id, roles.trip_id) if c]
        if any(k.isna().any() for k in keys):
            raise ValueError("identifiers must not be missing")
        n = len(df)
        unit = pd.MultiIndex.from_arrays(keys).factorize()[0] if roles.trip_id else np.arange(n)
        self.unit, self.U = unit, unit.max() + 1
        self.size = np.bincount(unit).astype(float)
        self.sum = sparse.csr_matrix((np.ones(n), (unit, np.arange(n))), (self.U, n))
        first = np.unique(unit, return_index=True)[1]
        self.ids, self.Z, self.code = {}, {}, {}
        for level, column in (("segment", roles.segment_id), ("individual", roles.individual_id)):
            if column:
                code, names = df[column].factorize()
                self.ids[level], self.code[level] = names, code[first]
                self.Z[level] = sparse.csr_matrix((np.ones(self.U), (np.arange(self.U), code[first])), (self.U, len(names)))
        self.levels = ["segment"] if len(self.ids["segment"]) > 1 and len(self.ids["segment"]) < self.U else []
        if roles.individual_id:                             # only individuals with several trips tell their variance from that of trips
            trips = np.asarray(self.Z["individual"].sum(0)).ravel()
            if (trips > 1).sum() >= 2:
                self.levels.append("individual")
        if roles.trip_id and (self.size > 1).sum() >= 2:
            self.levels.append("trip")

    def factor(self, ratio):
        """Prepare ``V`` for given ratios, {level: variance / residual variance}."""
        trip, used = ratio.get("trip", 0.), [k for k in ("segment", "individual") if ratio.get(k, 0) > 1e-9]
        w = 1 / (1 + trip * self.size)
        f, a = dict(trip=trip, w=w, logdet=-np.log(w).sum(), used=used), self.size * w
        if used:
            used.sort(key=lambda k: self.Z[k].shape[1])     # the larger level has a diagonal block and is eliminated
            D = [np.bincount(self.code[k], a, self.Z[k].shape[1]) + 1 / ratio[k] for k in used]
            f["logdet"] += sum(np.log(d).sum() + len(d) * math.log(ratio[k]) for d, k in zip(D[-1:], used[-1:]))
            if len(used) == 2:
                C = sparse.csr_matrix((a, (self.code[used[0]], self.code[used[1]])), (len(D[0]), len(D[1])))
                f["C"], M = C, np.diag(D[0]) - (C.multiply(1 / D[1]) @ C.T).toarray()
                f["chol"] = cho_factor(M, lower=True)
                f["logdet"] += 2 * np.log(np.diag(f["chol"][0])).sum() + len(D[0]) * math.log(ratio[used[0]])
            f["D"] = D
        return f

    def _inner(self, f, S):
        """Sums over levels ``B = Z' (w S)`` and the solution of ``(Z' W Z + 1 / ratio) x = B``, one pair for each level."""
        B = [self.Z[k].T @ (S * f["w"][:, None]) for k in f["used"]]
        if len(B) == 1:
            return B, [B[0] / f["D"][0][:, None]]
        big = B[1] / f["D"][1][:, None]
        small = cho_solve(f["chol"], B[0] - f["C"] @ big)
        return B, [small, big - (f["C"].T @ small) / f["D"][1][:, None]]

    def gram(self, f, XX, S):
        """``X' V^-1 X`` from ``X'X`` and the sums over trips."""
        out = XX - S.T @ (S * (f["trip"] * f["w"])[:, None])
        if f["used"]:
            out = out - sum(b.T @ x for b, x in zip(*self._inner(f, S)))
        return out

    def whiten(self, f, X):
        """``V^-1 X``."""
        S = self.sum @ X
        out = X - (S * (f["trip"] * f["w"])[:, None])[self.unit]
        if f["used"]:
            out = out - (sum(self.Z[k] @ x for k, x in zip(f["used"], self._inner(f, S)[1])) * f["w"][:, None])[self.unit]
        return out

    def effects(self, f, ratio, residual):
        """Predicted segment and individual intercepts."""
        r = self.sum @ self.whiten(f, residual[:, None])
        return {k: pd.Series(ratio[k] * np.asarray(self.Z[k].T @ r).ravel(), index=self.ids[k]) for k in ("segment", "individual") if ratio.get(k, 0) > 1e-9}


def _solve(G, k, tol=1e-7):
    """Regress column -1 on the columns k, for one or a stack of cross-product matrices: residual sums of squares (inf if collinear)."""
    G = G if G.ndim == 3 else G[None]
    A, b, yy = G[:, k][:, :, k], G[:, k, -1], G[:, -1, -1]
    d = np.sqrt(np.maximum(np.einsum("sii->si", A), 1e-300))
    A = A / d[:, :, None] / d[:, None, :]
    w = np.linalg.eigvalsh(A)[:, 0]
    good, out = w > tol, np.full(len(G), np.inf)
    if good.any():
        z = b[good] / d[good]
        out[good] = yy[good] - np.einsum("si,si->s", z, np.linalg.solve(A[good], z[:, :, None])[:, :, 0])
    return np.where(out > 0, out, np.inf)


@dataclass(frozen=True)
class _Spec:
    """One candidate: shape without device, kernel and a set of terms.

    Terms are ``("main", v)``, ``("offset",)`` (treated segments differ at every distance), ``("effect", v)``: the device effect depends on ``v`` (a
    device feature or any other variable), ``("effect", device feature, v)``: their product."""

    shape: str
    kernel: str
    terms: frozenset

    def valid(self, roles):
        for t in self.terms:
            if t[0] == "offset" and self.kernel == "constant":
                return False
            if t[0] == "effect":
                if self.kernel == "none":
                    return False
                if len(t) == 2 and t[1] not in roles.device and ("main", t[1]) not in self.terms:
                    return False
                if len(t) == 3 and not {("effect", t[1]), ("effect", t[2])} <= self.terms:
                    return False
        return True


def _label(t):
    return {"main": lambda: t[1], "offset": lambda: "treated", "effect": lambda: "device x " + " x ".join(t[1:])}[t[0]]()


def _design(df, roles, coding, spec, reach=()):
    """Names, columns, scales and part of every column."""
    d, T = df[roles.distance].to_numpy(float), _treated(df, roles).astype(float)
    out = [("Intercept", np.ones(len(df)), 1., "intercept")]
    out += [(n, v, coding.far ** (2 if n == "distance^2" else 1), "distance") for n, v in coding.shape(d, spec.shape)]
    if spec.kernel != "none":
        K = T * device_kernel(spec.kernel, d, reach)
        out.append(("device", K, 1., "device"))
    values = {v: (coding.names(v), coding.values(df, v), coding.scales(v)) for v in {v for t in spec.terms for v in t[1:]}}
    for t in sorted(spec.terms, key=lambda t: (len(t), t)):
        if t[0] == "offset":
            out.append(("treated", T, 1., "treated"))
        elif t[0] == "main":
            out += [(n, x, s, roles.role(t[1])) for n, x, s in zip(values[t[1]][0], values[t[1]][1].T, values[t[1]][2])]
        else:
            parts = [list(zip(values[v][0], values[v][1].T, values[v][2])) for v in t[1:]]
            for combo in itertools.product(*parts):
                out.append(("device x " + " x ".join(c[0] for c in combo), K * np.prod([c[1] for c in combo], axis=0), float(np.prod([c[2] for c in combo])), "device"))
    return [o[0] for o in out], np.column_stack([o[1] for o in out]), np.array([o[2] for o in out]), [o[3] for o in out]


class DeviceProfileResult:
    """A fitted profile model.  ``bic`` is that of maximum likelihood with all variances and reaches counted."""

    def __init__(self, df, roles, coding, spec, mixed, reach, ratio, cluster, limits):
        self.roles, self.coding, self.spec, self.reach, self.ratio = roles, coding, spec, tuple(float(r) for r in reach), dict(ratio)
        self.names, X, self.scales, self.parts = _design(df, roles, coding, spec, reach)
        y, n, f = df[roles.response].to_numpy(float), len(df), mixed.factor(ratio)
        W = mixed.whiten(f, X)
        self._b = np.linalg.solve(W.T @ X, W.T @ y)
        e = y - X @ self._b
        q = float(e @ mixed.whiten(f, e[:, None])[:, 0])
        self.sigma2, self.n = q / n, n
        self.loglik = -(n * math.log(2 * math.pi * self.sigma2) + n + f["logdet"]) / 2
        self.k = len(self._b) + len(self.reach) + len(mixed.levels) + 1
        self.bic = self.k * math.log(n) - 2 * self.loglik
        self.reach_at_limit = [m for m, r in zip(KERNELS[spec.kernel], self.reach) if min(abs(math.log(r / b)) for b in limits) < .01]
        # The reaches are estimated too: their derivatives are extra columns, so that every standard error allows for them.
        J = [X]
        for i, r in enumerate(self.reach):
            up, down = ([*self.reach[:i], r * f_, *self.reach[i + 1:]] for f_ in (1.001, .999))
            J.append(((_design(df, roles, coding, spec, up)[1] - _design(df, roles, coding, spec, down)[1]) @ self._b / (.002 * r))[:, None])
        J = np.column_stack(J)
        WJ = mixed.whiten(f, J)
        self._jac = np.linalg.pinv(WJ.T @ J, hermitian=True)
        self.V = self._jac * self.sigma2
        code = cluster.factorize()[0]
        U = np.column_stack([np.bincount(code, c) for c in (WJ * e[:, None]).T])
        G = len(U)
        self.V_cluster = self._jac @ U.T @ U @ self._jac * (G / (G - 1)) if G > 1 else np.full_like(self.V, np.nan)
        self.n_clusters = G
        self.effects = mixed.effects(f, ratio, e)
        self.lowest_prediction = float((X @ self._b).min())

    def coefficients(self) -> pd.DataFrame:
        """Estimates per unit of each variable.  Main effects hold at the mean of the numeric variables; the device effect is the one at the device."""
        m, scale = len(self._b), np.r_[self.scales, np.ones(len(self.reach))]
        est = np.r_[self._b / self.scales, self.reach]
        out = pd.DataFrame(dict(term=self.names + [f"reach:{r}" for r in KERNELS[self.spec.kernel]], part=self.parts + ["reach"] * len(self.reach), estimate=est))
        for name, V in (("se", self.V), ("se_cluster", self.V_cluster)):
            out[name] = np.sqrt(np.maximum(np.diag(V), 0)) / scale
        z = np.abs(out.estimate / out.se_cluster.where(out.se_cluster > 0))
        out["p_cluster"] = [math.erfc(v / math.sqrt(2)) if np.isfinite(v) else np.nan for v in z]
        out.loc[m:, "p_cluster"] = np.nan                   # a reach of 0 is not a hypothesis of interest
        return out

    def variances(self) -> pd.DataFrame:
        """Standard deviation and share of the variation between segments, individuals, trips and points that the variables do not explain."""
        v = pd.Series({k: self.ratio.get(k, np.nan) for k in LEVELS} | {"residual": 1.}) * self.sigma2
        return pd.DataFrame(dict(sd=np.sqrt(v), share=v / v.sum()))

    def _columns(self, df):
        return _design(df, self.roles, self.coding, self.spec, self.reach)[1]

    def decompose(self, df: pd.DataFrame) -> pd.DataFrame:
        """What each part adds to the prediction of every row: ``intercept``, ``distance``, ``segment``, ``time``, ``individual``, ``treated``, ``device``;
        ``known_segment`` and ``known_individual`` are the intercepts of those seen in training (0 for others)."""
        X = self._columns(df) * self._b
        out = {p: X[:, [q == p for q in self.parts]].sum(1) for p in ("intercept", "distance", "segment", "time", "individual", "treated", "device")}
        for level, column in (("segment", self.roles.segment_id), ("individual", self.roles.individual_id)):
            out[f"known_{level}"] = df[column].map(self.effects[level]).fillna(0.).to_numpy(float) if level in self.effects and column in df else np.zeros(len(df))
        return pd.DataFrame(out, index=df.index)

    def predict(self, df: pd.DataFrame, known: bool = False) -> np.ndarray:
        """Expected response.  ``known=True`` adds the intercepts of segments and individuals seen in training."""
        parts = self.decompose(df)
        return parts.sum(axis=1).to_numpy() if known else parts.drop(columns=["known_segment", "known_individual"]).sum(axis=1).to_numpy()

    def device_effect(self, distance=None, at: Optional[Mapping] = None, level: float = .95) -> pd.DataFrame:
        """Change of the response by the device along the road, with a pointwise band from the clustered covariance.

        ``at``: values of the variables that modify it; others stay at their mean, or the reference level."""
        from scipy.stats import norm
        d = np.linspace(-self.coding.far, self.coding.far, 81) if distance is None else np.atleast_1d(np.asarray(distance, float))
        unknown = set(at or {}) - set(self.roles.variables)
        if unknown:
            raise ValueError(f"unknown variables: {sorted(unknown)}")
        row = {self.roles.distance: d, self.roles.treated: 1}
        for v in self.roles.variables:
            kind, what = self.coding.columns[v]
            row[v] = (at or {}).get(v, {"numeric": lambda: what[0], "levels": lambda: what[0], "cycle": lambda: 0.}[kind]())
        df, use = pd.DataFrame(row), np.array([p == "device" for p in self.parts])

        def value(reach):
            return _design(df, self.roles, self.coding, self.spec, reach)[1][:, use] @ self._b[use]
        J = np.zeros((len(d), len(self._b) + len(self.reach)))
        J[:, :len(use)][:, use] = self._columns(df)[:, use]
        for i, r in enumerate(self.reach):
            up, down = ([*self.reach[:i], r * f, *self.reach[i + 1:]] for f in (1.001, .999))
            J[:, len(use) + i] = (value(up) - value(down)) / (.002 * r)
        V = self.V_cluster if np.isfinite(self.V_cluster).all() else self.V
        e, half = value(self.reach), norm.ppf((1 + level) / 2) * np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, V, J), 0))
        return pd.DataFrame(dict(distance=d, effect=e, lower=e - half, upper=e + half))

    def __repr__(self):
        terms = ", ".join(sorted(map(_label, self.spec.terms))) or "no variables"
        return f"DeviceProfileResult(shape={self.spec.shape}, kernel={self.spec.kernel}, {terms}; BIC {self.bic:.1f})"


class DeviceProfileSearch:
    """Search the shape, the kernel, the variables of every role and their interactions together.

    shapes: candidate profiles without a device: ``flat``, ``linear``, ``quadratic``, ``piecewise`` (linear between ``knots``, in the unit of distance).
    kernels: candidate device effects, see :func:`device_kernel`; ``none`` should stay among them.
    modifiers: let segment, time and individual variables change the device effect (only next to their main effect), and multiply device features by them.
    offset: let treated segments differ at every distance, apart from the device.
    force: variables whose main effects (for device features, whose effect) always stay.
    min_reach, max_reach: limits of the reaches; by default 2% of and twice the largest distance.  ``grid``: reaches tried on each side.
    group: column that standard errors are clustered on, such as the corridor; the segment by default.
    iterations: steps of simulated annealing before every single change is tried until none lowers the BIC; ``seed`` makes them repeatable.

    With the variance ratios fixed, all candidates are regressions on the same cross products, one set per kernel and reach.  The best model found with
    every kernel is then fitted in full, and the search repeated with the ratios of the best one until nothing changes.  The next ``finalists`` are
    fitted in full as well.
    """

    def __init__(self, df: pd.DataFrame, roles: ProfileRoles, shapes: Sequence[str] = SHAPES, kernels: Sequence[str] = tuple(KERNELS), knots: Optional[Sequence[float]] = None,
                 modifiers: bool = True, offset: bool = True, force: Sequence[str] = (), min_reach: Optional[float] = None, max_reach: Optional[float] = None, grid: int = 7,
                 group: Optional[str] = None, iterations: int = 400, finalists: int = 3, seed: int = 0):
        need = [roles.response, roles.distance, roles.treated, roles.segment_id, *roles.variables, *(c for c in (roles.individual_id, roles.trip_id, group) if c)]
        missing = [c for c in dict.fromkeys(need) if c not in df.columns]
        if missing:
            raise ValueError(f"columns not in the data: {missing}")
        for c in (roles.response, roles.distance):
            if not np.isfinite(pd.to_numeric(df[c], errors="raise").to_numpy(float)).all():
                raise ValueError(f"{c!r} has missing or infinite values")
        for given, known, what in ((shapes, SHAPES, "shapes"), (kernels, KERNELS, "kernels")):
            if not given or set(given) - set(known):
                raise ValueError(f"{what} must come from {list(known)}")
        self.df, self.roles, self.rng = df.reset_index(drop=True), roles, np.random.default_rng(seed)
        treated = _treated(self.df, roles)
        far = float(np.abs(self.df[roles.distance].to_numpy(float)).max())
        if set(kernels) - {"none"} and (treated.all() or not treated.any()):
            raise ValueError("a device effect needs rows with and without a device")
        per_segment = pd.Series(treated).groupby(self.df[roles.segment_id].to_numpy()).nunique()
        if (per_segment > 1).any():
            warnings.warn("some segments have rows both with and without a device; check the matching", stacklevel=2)
        self.coding = _Coding(self.df, roles, (-far / 2, 0., far / 2) if knots is None else sorted(knots))
        self.shapes, self.kernels = list(dict.fromkeys(shapes)), list(dict.fromkeys(kernels))
        self.limits = (min_reach or .02 * far, max_reach or 2 * far)
        if not 0 < self.limits[0] < self.limits[1]:
            raise ValueError("reaches need 0 < min_reach < max_reach")
        unknown = set(force) - set(roles.variables)
        if unknown:
            raise ValueError(f"unknown forced variables: {sorted(unknown)}")
        others = [v for v in roles.variables if v not in roles.device]
        self.forced = frozenset(("main", v) for v in force if v in others)
        self.forced_device = frozenset(("effect", v) for v in force if v in roles.device)
        self.genes = [("main", v) for v in others] + [("offset",)] * bool(offset) + [("effect", v) for v in roles.device]
        if modifiers:
            self.genes += [("effect", v) for v in others] + [("effect", a, b) for a in roles.device for b in others]
        self.mixed, self.cluster = _Mixed(self.df, roles), self.df[group or roles.segment_id]
        self.grid, self.iterations, self.finalists, self.n_fits = int(grid), int(iterations), int(finalists), 0
        self._prepare()

    # ---- cross products
    def _prepare(self):
        """All columns that do not depend on a reach, and those to be multiplied by the kernel."""
        r, c, df = self.roles, self.coding, self.df
        d, T = df[r.distance].to_numpy(float), _treated(df, r).astype(float)
        fixed, self.at, kernel, self.on = [np.ones(len(df))], {"intercept": [0]}, [np.ones(len(df))], {"device": [0]}

        def put(store, index, key, cols):
            index[key] = list(range(len(store), len(store) + len(cols)))
            store.extend(cols)
        for s in self.shapes:
            put(fixed, self.at, ("shape", s), [v for _, v in c.shape(d, s)])
        put(fixed, self.at, ("offset",), [T])
        values = {v: c.values(df, v).T for v in r.variables}
        for g in self.genes:
            if g[0] == "main":
                put(fixed, self.at, g, list(values[g[1]]))
            elif g[0] == "effect":
                put(kernel, self.on, g, [np.prod(x, axis=0) for x in itertools.product(*(values[v] for v in g[1:]))])
        self.F, self.H, self.y = np.column_stack(fixed), T[:, None] * np.column_stack(kernel), df[r.response].to_numpy(float)
        self.d = d
        side, coarse = np.geomspace(*self.limits, self.grid), np.geomspace(*self.limits, self.grid // 2 + 1)
        self.reaches = {k: [()] if not KERNELS[k] else [(u, v) for u in side for v in side] if len(KERNELS[k]) == 2 else
                        [(h, u, v) for h in np.geomspace(self.limits[0], self.limits[1] / 2, max(self.grid // 2, 2)) for u in coarse for v in coarse] for k in self.kernels}
        self._raw = {}

    def _refine(self, kernel, reach):
        """Add reaches around a fitted one, so that no variable is chosen only to make up for a coarse grid."""
        near = [tuple(np.clip(np.multiply(reach, f), *self.limits)) for f in itertools.product((.8, 1, 1.25), repeat=len(reach))]
        self.reaches[kernel] += [r for r in dict.fromkeys(near) if r not in self.reaches[kernel]]

    def _grams(self, kernel, factor):
        """Stack of ``[F, K H, y]' V^-1 [F, K H, y]``, one for each reach."""
        out = []
        for i, reach in enumerate(self.reaches[kernel]):
            if (kernel, i) not in self._raw:                # cross products and sums over trips do not depend on the variances
                A = np.column_stack([self.F, device_kernel(kernel, self.d, reach)[:, None] * self.H, self.y])
                self._raw[kernel, i] = (A.T @ A, self.mixed.sum @ A)
            out.append(self.mixed.gram(factor, *self._raw[kernel, i]))
        return np.stack(out)

    def _index(self, spec):
        k = self.at["intercept"] + self.at["shape", spec.shape]
        for t in spec.terms:
            k = k + (self.at[t] if t[0] != "effect" else [self.F.shape[1] + j for j in self.on[t]])
        return k + ([self.F.shape[1]] if spec.kernel != "none" else [])

    def _score(self, spec):
        """BIC at the current variance ratios and the best reach of the grid."""
        if spec not in self.scores:
            if not spec.valid(self.roles) or not self._keeps(spec):
                self.scores[spec] = (np.inf, 0)
            else:
                k, G, n = self._index(spec), self.G[spec.kernel], len(self.y)
                rss = _solve(G, k)
                self.n_fits += 1
                i = int(np.argmin(rss))
                p = len(k) + len(KERNELS[spec.kernel]) + len(self.mixed.levels) + 1
                ll = -(n * math.log(2 * math.pi * rss[i] / n) + n + self.factor["logdet"]) / 2 if np.isfinite(rss[i]) else -np.inf
                self.scores[spec] = (p * math.log(n) - 2 * ll, i)
        return self.scores[spec][0]

    def _keeps(self, spec):
        return self.forced <= spec.terms and (spec.kernel == "none" or self.forced_device <= spec.terms)

    # ---- moves
    def _toggle(self, spec, gene):
        """Add a term with the main effects it needs, or remove it with the interactions that need it."""
        terms = set(spec.terms)
        if gene in terms:
            terms.discard(gene)
            terms = {t for t in terms if not (t[0] == "effect" and ((gene[0] == "main" and gene[1] in t[1:]) or (gene[0] == "effect" and len(gene) == 2 and len(t) == 3 and gene[1] in t[1:])))}
        else:
            terms.add(gene)
            if gene[0] == "effect":
                terms |= {("main", v) for v in gene[1:] if v not in self.roles.device} | {("effect", v) for v in gene[1:]}
        return _Spec(spec.shape, spec.kernel, frozenset(terms))

    def _with(self, spec, shape=None, kernel=None):
        kernel, terms = kernel or spec.kernel, spec.terms
        if kernel == "none":
            terms = frozenset(t for t in terms if t[0] != "effect")
        else:
            terms = terms | self.forced_device
        if kernel == "constant":
            terms = terms - {("offset",)}
        return _Spec(shape or spec.shape, kernel, terms)

    def _neighbours(self, spec):
        out = [self._toggle(spec, g) for g in self.genes] + [self._with(spec, shape=s) for s in self.shapes] + [self._with(spec, kernel=k) for k in self.kernels]
        mains = [g for g in self.genes if g[0] == "main"]   # exchanges, for variables that stand in for one another
        out += [self._toggle(self._toggle(spec, a), b) for a in mains if a in spec.terms for b in mains if b not in spec.terms]
        return [s for s in dict.fromkeys(out) if s != spec]

    def _descend(self, spec, same_kernel=True):
        while True:
            best = min((s for s in self._neighbours(spec) if not same_kernel or s.kernel == spec.kernel), key=self._score, default=spec)
            if not self._score(best) < self._score(spec) - 1e-9:
                return spec
            spec = best

    def _anneal(self, spec):
        now, best = spec, spec
        for i in range(self.iterations):
            heat = 30 * .02 ** (i / max(self.iterations - 1, 1))
            moves = self._neighbours(now)
            if not moves:
                break
            new = moves[self.rng.integers(len(moves))]
            rise = self._score(new) - self._score(now)
            if np.isfinite(self._score(new)) and (rise <= 0 or self.rng.random() < math.exp(-rise / heat)):
                now = new
                if self._score(now) < self._score(best):
                    best = now
        return best

    # ---- full fits
    def _variances(self, XX, S, k, start):
        """Variance ratios of maximum likelihood for given columns."""
        levels, n = self.mixed.levels, len(self.y)
        if not levels:
            return {}

        def loss(t):
            f = self.mixed.factor(dict(zip(levels, np.exp(t))))
            rss = _solve(self.mixed.gram(f, XX, S), k)[0]
            return (n * math.log(rss / n) + f["logdet"]) / n if np.isfinite(rss) else 1e10

        def slope(t):
            # Central differences with a wide step: one-sided ones over 1e-8 drown in rounding error and stop the optimiser too early.
            return np.array([(loss(t + h) - loss(t - h)) / 2e-4 for h in 1e-4 * np.eye(len(t))])
        best = None
        for t0 in [[math.log(max(start[k_], 1e-4)) for k_ in levels]] if start else [[math.log(.3)] * len(levels), [math.log(3.)] * len(levels)]:
            fit = minimize(loss, t0, jac=slope, method="L-BFGS-B", bounds=[(math.log(1e-7), math.log(1e4))] * len(levels), options=dict(ftol=1e-15, gtol=1e-9))
            best = fit if best is None or fit.fun < best.fun else best
        ratio = dict(zip(levels, np.exp(best.x)))
        for k_ in levels:                                   # the likelihood is flat near 0: a variance that adds nothing is 0
            if loss([math.log(1e-7) if j == k_ else math.log(ratio[j]) for j in levels]) <= best.fun + 1e-6 / n:
                ratio[k_] = 1e-10
        return ratio

    def fit(self, spec: _Spec, reach=None, ratio=None) -> DeviceProfileResult:
        """Fit one specification in full: reaches and variance ratios in turn until the likelihood settles."""
        if not spec.valid(self.roles):
            raise ValueError("an interaction needs its main effects and a kernel")
        reach, ratio = tuple(reach or self.reaches[spec.kernel][len(self.reaches[spec.kernel]) // 2]), dict(ratio or {})
        k, last = self._index(spec), np.inf

        split = self.F.shape[1]
        A = np.column_stack([self.F[:, j] if j < split else self.H[:, j - split] for j in k] + [self.y])
        scaled, columns = np.array([j >= split for j in k] + [False]), list(range(len(k)))
        on = np.flatnonzero(self.H[:, 0])                   # only treated rows depend on the reach
        rest = np.delete(A, on, axis=0)
        rest, part, code = rest.T @ rest, A[on], sparse.csr_matrix(self.mixed.sum[:, on])
        sums = self.mixed.sum @ A

        def products(reach):
            B = part.copy()
            B[:, scaled] *= device_kernel(spec.kernel, self.d[on], reach)[:, None]
            S = sums.copy()
            S[:, scaled] = code @ B[:, scaled]
            return rest + B.T @ B, S
        lo, hi = np.log(self.limits)
        for _ in range(20):
            XX, S = products(reach)
            ratio = self._variances(XX, S, columns, ratio)
            f = self.mixed.factor(ratio)

            def loss(t):
                t = np.clip(t, lo, hi)
                return _solve(self.mixed.gram(f, *products(np.exp(t))), columns)[0]
            if reach:
                start = np.log(reach)
                step = np.vstack([start, start + .15 * np.eye(len(start)) * np.where(start + .15 > hi, -1, 1)])
                best = minimize(loss, start, method="Nelder-Mead", options=dict(initial_simplex=step, xatol=1e-5, fatol=1e-9 * loss(start), maxiter=400))
                reach = tuple(np.exp(np.clip(best.x, lo, hi)))
                value = len(self.y) * math.log(best.fun) + f["logdet"]
            else:
                value = len(self.y) * math.log(loss(np.zeros(0))) + f["logdet"]
            if abs(last - value) < 1e-5:
                break
            last = value
        return DeviceProfileResult(self.df, self.roles, self.coding, spec, self.mixed, reach, ratio, self.cluster, self.limits)

    def specification(self, shape="linear", kernel="exponential", terms: Sequence = ()) -> _Spec:
        """A candidate by name, for :meth:`fit`.  Terms: a variable, ``"treated"``, or a tuple ``("device", v)`` or ``("device", device feature, v)``."""
        out = set()
        for t in terms:
            t = (t,) if isinstance(t, str) else tuple(t)
            if t == ("treated",):
                out.add(("offset",))
            elif t[0] == "device" and 2 <= len(t) <= 3:
                out.add(("effect", *t[1:]))
            else:
                out.add(("effect", t[0]) if t[0] in self.roles.device else ("main", t[0]))
        unknown = {g for g in out if g not in self.genes}
        if unknown or shape not in self.shapes or kernel not in self.kernels:
            raise ValueError(f"not among the candidates: {sorted(map(_label, unknown)) or (shape, kernel)}")
        return _Spec(shape, kernel, frozenset(out))

    def run(self) -> DeviceProfileResult:
        """The best model.  ``result.candidates`` lists the models fitted in full, ``result.best_by_kernel`` the best BIC with every kernel."""
        start, fits = self._with(_Spec(self.shapes[0], self.kernels[0], self.forced)), {}
        chosen, ratio = start, {k: .3 for k in self.mixed.levels}

        def full(spec):
            if spec not in fits:
                fits[spec] = self.fit(spec, self.reaches[spec.kernel][self.scores[spec][1]], ratio)
                if KERNELS[spec.kernel]:
                    self._refine(spec.kernel, fits[spec].reach)
            return fits[spec]
        for _ in range(8):
            self.factor, self.scores = self.mixed.factor(ratio), {}
            self.G = {k: self._grams(k, self.factor) for k in self.kernels}
            ends = [self._descend(self._with(s, kernel=k)) for k in self.kernels for s in dict.fromkeys((start, chosen))] + [self._descend(self._anneal(chosen), False)]
            ends = [s for s in dict.fromkeys(ends) if np.isfinite(self._score(s))]
            if not ends:
                raise ValueError("no candidate could be fitted; the variables may be collinear")
            # The variance ratios of one kernel misjudge the others, so the best model of every kernel is fitted with its own.
            known = len(fits)
            new = min(ends, key=lambda s: full(s).bic)
            settled, chosen, ratio = new == chosen and len(fits) == known, new, fits[new].ratio
            if settled:
                break
        for s in sorted((s for s in self.scores if np.isfinite(self.scores[s][0])), key=self._score)[:self.finalists]:
            full(s)
        fits = sorted(fits.values(), key=lambda f: f.bic)
        best = fits[0]
        best.candidates = pd.DataFrame([dict(shape=f.spec.shape, kernel=f.spec.kernel, terms=", ".join(sorted(map(_label, f.spec.terms))), k=f.k, bic=f.bic) for f in fits])
        best.best_by_kernel = {k: min((f.bic for f in fits if f.spec.kernel == k), default=np.inf) for k in self.kernels}
        best.n_fits = self.n_fits
        if best.reach_at_limit:
            warnings.warn(f"the reach is at its limit ({', '.join(best.reach_at_limit)}): the data do not show where the effect ends", stacklevel=2)
        if best.lowest_prediction < 0 <= self.y.min():
            warnings.warn("some predictions are negative although no response is", stacklevel=2)
        return best


# ---------------------------------------------------------------- validation
def grouped_folds(df: pd.DataFrame, columns: Sequence[str], folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold of every row such that no value of any of the columns (say corridor and matched pair) is in two folds.  Large groups are placed first."""
    columns = [columns] if isinstance(columns, str) else list(columns)
    n, offset, edges = len(df), 0, []
    for c in columns:
        code = df[c].factorize()[0]
        if (code < 0).any():
            raise ValueError(f"{c!r} has missing values")
        edges.append(offset + code)
        offset += code.max() + 1
    link = sparse.coo_matrix((np.ones(n * max(len(columns) - 1, 1)), (np.tile(edges[0], max(len(columns) - 1, 1)), np.concatenate(edges[1:] or [edges[0]]))), (offset, offset))
    group = connected_components(link, directed=False)[1][edges[0]]
    names, size = np.unique(group, return_counts=True)
    if len(names) < folds or folds < 2:
        raise ValueError(f"{len(names)} separate groups cannot fill {folds} folds")
    order, load, fold = np.random.default_rng(seed).permutation(len(names)), np.zeros(folds), {}
    for g in order[np.argsort(-size[order], kind="stable")]:
        fold[names[g]] = int(load.argmin())
        load[fold[names[g]]] += size[g]
    return np.array([fold[g] for g in group])


def validate_profiles(df: pd.DataFrame, roles: ProfileRoles, groups: Sequence[str], folds: int = 5, seed: int = 0, **search) -> pd.DataFrame:
    """Repeat the whole search without each fold and predict it.

    ``groups``: columns that must not be shared between training and test, such as corridor and pair.  Training rows of individuals who are in the
    test fold are dropped as well.  Next to the chosen model: ``no_device``, the best model without a device effect, and ``mean``, the training mean.
    Predictions use no intercepts of known segments, since all test segments are new.  One row per fold and one for all test rows together."""
    df = df.reset_index(drop=True)
    fold, rows, errors = grouped_folds(df, [*([groups] if isinstance(groups, str) else groups), roles.segment_id], folds, seed), [], []
    kernels = search.pop("kernels", tuple(KERNELS))
    for k in range(folds):
        test, train = df[fold == k], df[fold != k]
        if roles.individual_id:
            train = train[~train[roles.individual_id].isin(test[roles.individual_id])]
        if train.empty:
            raise ValueError("no training rows are left; every individual is in the test fold")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = DeviceProfileSearch(train, roles, kernels=kernels, seed=seed, **search).run()
            none = DeviceProfileSearch(train, roles, kernels=("none",), seed=seed, **search).run()
        y = test[roles.response].to_numpy(float)
        e = {"chosen": y - full.predict(test), "no_device": y - none.predict(test), "mean": y - train[roles.response].mean()}
        errors.append(pd.DataFrame(e))
        rows.append(dict(fold=k, n_train=len(train), n_test=len(test), shape=full.spec.shape, kernel=full.spec.kernel, terms=", ".join(sorted(map(_label, full.spec.terms))),
                         **{f"rmse_{m}": float(np.sqrt(np.mean(v ** 2))) for m, v in e.items()}))
    together = pd.concat(errors)
    rows.append(dict(fold="all", n_test=len(df), **{f"rmse_{m}": float(np.sqrt((together[m] ** 2).mean())) for m in together}))
    return pd.DataFrame(rows)
