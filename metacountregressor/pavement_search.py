"""pavement_search.py
========================================================================
Multi-objective structure search for the pavement deterioration programme.

Engines
-------
* ``engine="agds"``   SparseEA-AGDS via :func:`sparse_ea_agds` (default;
  adaptive downhill search, same family as the count-model pipeline).
* ``engine="nsga2"``  :class:`PavementNSGA2` subclassing the package's
  ``NSGA2Engine`` (non-dominated sort, crowding distance, hypervolume).

Genome
------
``[form_1..form_K | var_mask (K*p bits) | markov_on (K bits) | hazard_family |
temporal_1..temporal_K]``

``temporal_k`` is the per-cluster error structure ``e_k`` (decision layer):
``ols`` (default), ``ar1``, ``ar2``, ``random_walk``, or ``nur``. When the
temporal gene is present every cluster is scored on the conditional sample
(t >= 2, identical N, log-PSI levels) so the error structure is selected
jointly with the form, mask, and optional Markov/hazard layers.

Objectives (minimised)
----------------------
1. composite BIC of the clusterwise pipeline (regression layer, optionally
   + Markov + hazard layers when ``enable_markov/enable_hazard``).
2. hold-out RMSE of the response column (``psi_col``; pass log-PSI for the
   log-scale RMSE) over the 2011--2012 test panel
   (falls back to mean active parameter count without a ``test_df``).
   Clusters with a non-OLS temporal code are
   predicted one-step-ahead with the observed prior level (previous
   hold-out row, else the last training row), so the temporal decision
   layer propagates into the hold-out metric too.

Cluster membership is fixed input --- typically discovered by the
count-model search / ``MetacountRegressorBridge``.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

try:
    from .pavement_pipeline import (Constraints, PavementDeteriorationEvaluator,
                                    TEMPORAL_MODELS)
    from .pavement_forms import N_FORMS, build_design
    from .pavement_hazard import FAMILIES
except ImportError:  # flat import (script inside package dir)
    from pavement_pipeline import (Constraints, PavementDeteriorationEvaluator,
                                   TEMPORAL_MODELS)
    from pavement_forms import N_FORMS, build_design
    from pavement_hazard import FAMILIES

try:
    from .Solvers_METAJAX import NSGA2Engine
except ImportError:
    from Solvers_METAJAX import NSGA2Engine

try:
    from .metaheuristics import sparse_ea_agds
except ImportError:
    from metaheuristics import sparse_ea_agds

__all__ = [
    "PavementMultiObjectiveEvaluator",
    "PavementNSGA2",
    "PavementSparseAGDSObjective",
    "run_pavement_multiobjective_search",
    "run_pavement_sparse_agds",
]

_BIG = 1e12


def _genome_high(mo):
    # GP form (11) needs an expression tree the GA does not carry -> exclude
    hi = np.empty(mo.dimension, dtype=int)
    hi[mo.form_slice] = mo.form_high
    hi[mo.mask_slice] = 1
    hi[mo.markov_slice] = 1 if mo.enable_markov else 0
    hi[mo.haz_idx] = len(mo.hazard_families) - 1
    if mo.enable_temporal and mo.temporal_slice.stop > mo.temporal_slice.start:
        hi[mo.temporal_slice] = len(mo.temporal_models) - 1
    return hi


# ══════════════════════════════════════════════════════════════════════
class PavementMultiObjectiveEvaluator:
    """Adapt the pavement pipeline to a two-objective vector fitness."""

    def __init__(self, df, id_col, psi_col, cont_vars, cat_vars, membership,
                 constraints: Optional[Constraints] = None, test_df=None,
                 time_col: str = "age", treatment_col: Optional[str] = None,
                 hazard_default: str = "weibull",
                 hazard_time_mode: str = "recurrent",
                 hazard_frailty: bool = True,
                 enable_markov: bool = False, enable_hazard: bool = False,
                 enable_temporal: bool = True,
                 temporal_candidates=None):
        constraints = constraints or Constraints()
        self.constraints = constraints
        self.enable_markov = bool(enable_markov and constraints.allow_markov)
        self.enable_hazard = bool(enable_hazard and constraints.allow_hazard)
        self.enable_temporal = bool(enable_temporal and constraints.allow_temporal)

        allowed_temporal = (
            tuple(temporal_candidates) if temporal_candidates is not None
            else tuple(TEMPORAL_MODELS)
        )
        self.temporal_models = tuple(
            m for m in allowed_temporal if m in constraints.allowed_temporal
        )
        if self.enable_temporal and not self.temporal_models:
            raise ValueError("temporal_candidates must contain at least one "
                             "model allowed by Constraints.allowed_temporal")
        self.base = PavementDeteriorationEvaluator(
            df, id_col, psi_col, cont_vars, cat_vars,
            constraints,
            time_col=time_col, treatment_col=treatment_col,
            hazard_time_mode=hazard_time_mode,
            hazard_frailty=hazard_frailty)
        self.test_df = test_df
        # Form gene -> allowed form ids (honours Constraints.no_form /
        # allow_form; GP form 11 is excluded because the genome carries no
        # expression tree).
        self.form_choices = sorted(f for f in self.base.constraints.allowed_forms
                                   if 0 <= int(f) < N_FORMS - 1)
        if not self.form_choices:
            raise ValueError("Constraints leave no searchable functional form")
        self.membership = np.asarray(membership, int)
        self.K = int(self.membership.max()) + 1
        if self.K > int(constraints.max_clusters):
            raise ValueError(
                f"membership has {self.K} clusters but Constraints.max_clusters="
                f"{constraints.max_clusters}"
            )
        self.p = len(cont_vars)

        # The search genome only carries an index into this list, so the
        # Constraints.allowed_forms / allowed_hazard_families filters must be
        # applied here.  Previously they were accepted but ignored.
        self.form_codes = [
            int(f) for f in constraints.allowed_forms
            if 0 <= int(f) < N_FORMS and int(f) != 11
        ]
        if not self.form_codes:
            raise ValueError("Constraints.allowed_forms leaves no searchable form")
        self.form_high = len(self.form_codes) - 1
        self.hazard_families = [
            f for f in FAMILIES if f in constraints.allowed_hazard_families
        ]
        if not self.hazard_families:
            raise ValueError(
                "Constraints.allowed_hazard_families leaves no hazard family"
            )
        if hazard_default in self.hazard_families:
            self.hazard_families.remove(hazard_default)
            self.hazard_families.insert(0, hazard_default)

        self.form_slice = slice(0, self.K)
        m0 = self.K
        self.mask_slice = slice(m0, m0 + self.K * self.p)
        mk0 = m0 + self.K * self.p
        self.markov_slice = slice(mk0, mk0 + self.K)
        self.haz_idx = mk0 + self.K
        t0 = self.haz_idx + 1
        self.temporal_slice = (slice(t0, t0 + self.K) if self.enable_temporal
                               else slice(t0, t0))
        self.dimension = self.temporal_slice.stop

        # NSGA2Engine compatibility aliases
        self.vars = list(range(self.dimension))
        self.max_latent_classes = 1
        self.allowed_roles = {}   # NSGA2Engine.optimize() queries this

        self._cache: Dict[tuple, np.ndarray] = {}
        self.last_eval_error = None
        enable_mk, enable_hz = self.enable_markov, self.enable_hazard
        self._aux: Dict[tuple, dict] = {}

        self._train_frames = {}
        self._cat_levels = {}
        for k in range(self.K):
            tr_ids = self.base.seg_ids[self.membership == k]
            tr = self.base.df[self.base.df[self.base.id_col].isin(tr_ids)]
            self._train_frames[k] = tr
            levels = {}
            for c in self.base.cat_vars:
                if c in tr.columns:
                    levels[c] = sorted(tr[c].astype(str).unique())
            self._cat_levels[k] = levels

    # ------------------------------------------------------------------
    def decode(self, vec) -> Dict[str, Any]:
        v = np.asarray(vec, int)
        st = {
            "K": self.K,
            "membership": self.membership,
            "var_mask": v[self.mask_slice].reshape(self.K, self.p).astype(bool),
            "form": np.array(
                [
                    self.form_codes[int(g) % len(self.form_codes)]
                    for g in v[self.form_slice]
                ],
                dtype=int,
            ),
            "lam": np.ones((self.K, self.p)),
            "shape": [None] * self.K,
            "R": 4,
            "theta": [[1.5, 3.0, 4.0]] * self.K,
            "markov_on": (v[self.markov_slice].astype(bool).tolist()
                          if self.enable_markov else [False] * self.K),
            "hazard_on": ([True] * self.K if self.enable_hazard
                          else [False] * self.K),
            "hazard_family":
                self.hazard_families[int(v[self.haz_idx])
                                     % len(self.hazard_families)],
            "gp_tree": None,
        }
        # Presence of this key switches the regression layer onto the
        # conditional-sample BIC; absence keeps the legacy level-scale score.
        if self.enable_temporal:
            st["temporal_models"] = [
                self.temporal_models[int(g) % len(self.temporal_models)]
                for g in v[self.temporal_slice]
            ]
        return st

    def fitness(self, vec):
        key = tuple(np.asarray(vec, int).tolist())
        if key in self._cache:
            return self._cache[key]
        st = self.decode(key)
        try:
            res = self.base.evaluate(st)
        except Exception as exc:
            self.last_eval_error = f"{type(exc).__name__}: {exc}"
            res = None
        # Objective-1 is the COMPOSITE BIC (regression + optional Markov +
        # optional hazard).  It equals the regression BIC when both optional
        # layers are disabled, so legacy runs are unchanged.  Using only the
        # regression layer when hazard/Markov are enabled would make the
        # hazard-family gene a free parameter with no selection pressure.
        invalid = (res is None or not np.isfinite(res.bic_tot)
                   or abs(res.bic_tot) >= _BIG)
        if invalid:
            obj = np.array([_BIG, _BIG])
        else:
            self._aux[key] = {
                "bic_composite": float(res.bic_tot),
                "bic_regression": float(res.bic_reg),
                "bic_markov": (float(res.bic_mk)
                               if self.enable_markov else None),
                "bic_hazard": (float(res.bic_haz)
                               if self.enable_hazard else None),
                "n_params": int(sum(f.get("n_params", 0)
                                    for f in res.fits.values())),
            }
            obj1 = float(res.bic_tot)
            if self.test_df is not None:
                obj2 = self._holdout_logrmse(st, res)
                obj2 = obj2 if np.isfinite(obj2) else _BIG
            else:
                n_par = [f.get("n_params", 0) for f in res.fits.values()]
                obj2 = float(np.mean(n_par)) if n_par else _BIG
            obj = np.array([obj1, float(obj2)])
        self._cache[key] = obj
        return obj

    def _designs(self, st, fit, k, d_te):
        """Train/hold-out numeric designs (+ drop-first dummy blocks) that
        match widths by construction."""
        mask = st["var_mask"][k]
        names_a = [self.base.cont_vars[j] for j in range(self.p) if mask[j]]
        lam_full = np.asarray(st["lam"][k], float)
        form_id = int(st["form"][k])
        lam_a = (lam_full[mask] if form_id == 6 else np.ones(int(mask.sum())))
        shape = st["shape"][k]
        Xc_tr = self._train_frames[k][self.base.cont_vars].to_numpy(float)
        num_tr = build_design(Xc_tr[:, mask], names_a, form_id, lam_a,
                              shape=shape)
        d_tr = self._train_frames[k]
        blocks_tr, blocks_te = [], []
        Xc_te = d_te[self.base.cont_vars].to_numpy(float)
        num_te = build_design(Xc_te[:, mask], names_a, form_id, lam_a,
                              shape=shape)
        for c in self.base.cat_vars:
            levels = self._cat_levels[k].get(c) or []
            if c not in d_tr.columns or len(levels) < 2:
                continue
            b_tr = pd.get_dummies(pd.Categorical(
                d_tr[c].astype(str), categories=levels)).to_numpy(float)
            b_te = pd.get_dummies(pd.Categorical(
                d_te[c].astype(str), categories=levels)).to_numpy(float)
            blocks_tr.append(b_tr[:, 1:])
            blocks_te.append(b_te[:, 1:])
        X_tr = np.hstack([num_tr] + blocks_tr)
        X_te = np.hstack([num_te] + blocks_te)
        y_tr = d_tr[self.base.psi_col].to_numpy(float)
        return X_tr, X_te, y_tr

    def _structure_with_fitted_form(self, st, fit, k):
        """Structure copy whose cluster-k transform params are the ones the
        evaluation actually fitted (estimable forms 6/7/8/10)."""
        lam = np.asarray(st["lam"], float).copy()
        shape = list(st.get("shape", [None] * self.K))
        if fit is not None:
            if fit.get("lam") is not None:
                lam[k] = np.asarray(fit["lam"], float)
            if fit.get("shape") is not None:
                shape[k] = fit["shape"]
        out = dict(st)
        out["lam"], out["shape"] = lam, shape
        return out

    def _designs_from(self, frame, st, k):
        """Form/dummy design for an arbitrary frame, using the training
        category levels stored for cluster ``k`` (widths match by
        construction)."""
        mask = st["var_mask"][k]
        names_a = [self.base.cont_vars[j] for j in range(self.p) if mask[j]]
        lam_full = np.asarray(st["lam"][k], float)
        form_id = int(st["form"][k])
        lam_a = (lam_full[mask] if form_id == 6 else np.ones(int(mask.sum())))
        shape = st["shape"][k]
        Xc = frame[self.base.cont_vars].to_numpy(float)
        num = build_design(Xc[:, mask], names_a, form_id, lam_a, shape=shape)
        blocks = []
        for c in self.base.cat_vars:
            levels = self._cat_levels[k].get(c) or []
            if c not in frame.columns or len(levels) < 2:
                continue
            b = pd.get_dummies(pd.Categorical(
                frame[c].astype(str), categories=levels)).to_numpy(float)
            blocks.append(b[:, 1:])
        return np.hstack([num] + blocks)

    def front_records(self, vecs, objs):
        """Decode a front back into human-readable rows (with the layer
        BIC decomposition captured during evaluation)."""
        rows = []
        for v, o in zip(vecs, objs):
            key = tuple(np.asarray(v, int).tolist())
            st = self.decode(key)
            a = self._aux.get(key, {})
            mask = np.asarray(st["var_mask"], bool)
            act = [[self.base.cont_vars[j]
                    for j in range(self.p) if mask[k][j]]
                   for k in range(self.K)]
            rows.append({
                "genome": "|".join(map(str, key)),
                "bic_composite": float(o[0]),
                "bic_regression": a.get("bic_regression"),
                "log_holdout_rmse": float(o[1]),
                "bic_markov": a.get("bic_markov"),
                "bic_hazard": a.get("bic_hazard"),
                "forms": [int(f) for f in st["form"]],
                "active_vars": act,
                "markov_on": list(st["markov_on"]),
                "hazard_family": st["hazard_family"],
                "temporal_models": list(st.get("temporal_models",
                                               ["ols"] * self.K)),
            })
        return rows

    def _holdout_logrmse(self, st, res) -> float:
        """Hold-out RMSE on the modelled response scale (``psi_col``).

        Clusters whose jointly selected error structure is non-OLS are
        predicted one-step-ahead with the observed prior level (previous
        hold-out observation, falling back to the last training
        observation), so the hold-out metric reflects the temporal decision
        layer as well as the form/mask layers.
        """
        import os as _os
        dbg = _os.environ.get("PAVEMENT_SEARCH_DEBUG")
        sub = self.test_df[self.test_df[self.base.id_col].isin(
            self.base.seg_ids)]
        codes = st.get("temporal_models")
        temporal_fits = (getattr(res, "temporal", None) or {}) if res else {}
        sq_err, n_all = 0.0, 0
        for k in range(self.K):
            tr_ids = self.base.seg_ids[self.membership == k]
            d_te = sub[np.isin(sub[self.base.id_col].to_numpy(), tr_ids)]
            if len(d_te) == 0:
                continue
            model = str(codes[k]) if codes is not None else "ols"
            fit_k = res.fits[k] if res is not None else None
            st_k = self._structure_with_fitted_form(st, fit_k, k)
            try:
                if model == "ols":
                    X_tr, X_te, y_tr = self._designs(st_k, fit_k, k, d_te)
                    # The hold-out metric is on log(PSI) and the regression
                    # includes an intercept.  The old code fitted raw PSI with
                    # no intercept and compared the result with log(PSI).
                    X_tr = np.hstack([np.ones((len(X_tr), 1)), X_tr])
                    X_te = np.hstack([np.ones((len(X_te), 1)), X_te])
                    y_tr_log = np.log(np.clip(np.asarray(y_tr, float),
                                              1e-3, None))
                    beta, *_ = np.linalg.lstsq(X_tr, y_tr_log, rcond=None)
                    pred = np.clip(X_te @ beta, -30.0, 30.0)
                else:
                    pred = self._temporal_holdout_predict(
                        st_k, k, d_te, model, temporal_fits.get(k))
                # Score on the SAME scale the regression was fitted on
                # (``psi_col`` as supplied -- pass log-PSI for a log-scale
                # RMSE). Comparing level-scale predictions against log(PSI)
                # made this objective meaningless.
                y_log = np.log(np.clip(d_te[self.base.psi_col]
                                       .to_numpy(float), 1e-3, None))
                sq_err += float(np.sum((pred - y_log) ** 2))
                n_all += len(y_log)
                if dbg:
                    print(f"    [holdout] K{k} model={model} "
                          f"pred=[{pred.min():.2f},{pred.max():.2f}]")
            except Exception as exc:
                if dbg:
                    print(f"    [holdout] K{k} FAILED: {exc!r}")
                return float("nan")
        if n_all == 0:
            if dbg:
                print("    [holdout] no hold-out rows matched")
            return float("nan")
        return float(np.sqrt(sq_err / n_all))

    def _temporal_holdout_predict(self, st, k, d_te, model, t_rec):
        """One-step-ahead hold-out predictions under a temporal error
        structure, using observed prior levels (previous hold-out
        observation, else the last training observation)."""
        fit = (t_rec or {}).get("fit")
        if fit is None:
            raise RuntimeError("temporal fit missing from evaluation result")
        id_c, psi_c, t_c = (self.base.id_col, self.base.psi_col,
                            self.base.time_col)
        d_tr = self._train_frames[k].sort_values([id_c, t_c],
                                                 kind="mergesort")
        order = np.lexsort((d_te[t_c].to_numpy(float),
                            d_te[id_c].to_numpy()))
        d_te_s = d_te.iloc[order].reset_index(drop=True)
        X_tr = self._designs_from(d_tr.reset_index(drop=True), st, k)
        X_te = self._designs_from(d_te_s, st, k)
        y_tr = d_tr[psi_c].to_numpy(float)
        y_te = d_te_s[psi_c].to_numpy(float)
        b = np.asarray(fit.get("coefficients", []), dtype=float)
        if b.size < 2 or X_te.shape[1] != b.size - 1:
            raise RuntimeError(f"design/coefficient width mismatch for {model}")

        Xb_te = b[0] + X_te @ b[1:]
        Xb_tr = b[0] + X_tr @ b[1:]
        seg_tr = d_tr[id_c].to_numpy()

        prev_y, prev_x = {}, {}
        res_hist = {}
        for i in range(len(seg_tr)):
            s = seg_tr[i]
            prev_y[s] = float(y_tr[i])
            prev_x[s] = X_tr[i]
            h = res_hist.setdefault(s, [])
            h.append(float(y_tr[i] - Xb_tr[i]))
            if len(h) > 2:
                del h[:-2]

        rho = float(fit.get("rho_ar1", 0.0))
        phi1 = float(fit.get("rho_ar2_1", 0.0))
        phi2 = float(fit.get("rho_ar2_2", 0.0))
        nur_rho = float(fit.get("rho_nur", 0.0))
        nur_mu = float(fit.get("drift_nur", 0.0))
        drift = float(fit.get("drift_rw", 0.0))

        seg_te = d_te_s[id_c].to_numpy()
        pred = np.empty(len(d_te_s), dtype=float)
        for i in range(len(d_te_s)):
            s = seg_te[i]
            py = prev_y.get(s, np.nan)
            px = prev_x.get(s, None)
            has_prior = px is not None and np.isfinite(py)
            if model == "random_walk":
                if has_prior:
                    pred[i] = py + drift + float((X_te[i] - px) @ b[1:])
                else:
                    # differenced coefficients carry no level information;
                    # anchor to the training-cluster mean level. (Using
                    # y_te[i] here leaked the hold-out target.)
                    pred[i] = float(np.mean(y_tr))
            elif model == "nur":
                if has_prior:
                    pred[i] = nur_rho * py + (1.0 - nur_rho) * nur_mu \
                        + Xb_te[i]
                else:
                    pred[i] = Xb_te[i]
            elif model == "ar2":
                h = res_hist.get(s, [])
                e1 = h[-1] if len(h) >= 1 else 0.0
                e2 = h[-2] if len(h) >= 2 else 0.0
                pred[i] = Xb_te[i] + phi1 * e1 + phi2 * e2
            else:  # ar1
                h = res_hist.get(s, [])
                pred[i] = Xb_te[i] + (rho * h[-1] if h else 0.0)
            prev_y[s] = float(y_te[i])
            prev_x[s] = X_te[i]
            h = res_hist.setdefault(s, [])
            h.append(float(y_te[i] - Xb_te[i]))
            if len(h) > 2:
                del h[:-2]

        out = np.empty(len(d_te), dtype=float)
        out[order] = pred
        return out


# ══════════════════════════════════════════════════════════════════════
class _PavementOperator:
    """Uniform crossover + point mutation over the integer genome."""

    def __init__(self, evaluator, mut_rate=0.35):
        self.evaluator = evaluator
        self.mut_rate = mut_rate

    def generate(self, pop, i, gen, max_iter, **_engine_kwargs):
        hi = _genome_high(self.evaluator)
        a = pop[np.random.randint(len(pop))]
        b = pop[np.random.randint(len(pop))]
        child = np.where(np.random.rand(len(hi)) < 0.5, a, b)
        mut = np.random.rand(len(hi)) < self.mut_rate
        child[mut] = np.random.randint(0, hi[mut] + 1)
        return child


class PavementNSGA2(NSGA2Engine):
    """NSGA-II specialised for the pavement genome."""

    def _initialise_start_pop(self):
        hi = _genome_high(self.evaluator)
        pop = [np.array([np.random.randint(0, h + 1) for h in hi], dtype=int)
               for _ in range(self.pop_size)]
        return np.array(pop, dtype=int)

    def repair(self, solution):
        e = self.evaluator
        v = np.clip(np.asarray(solution, int), 0, _genome_high(e))
        mask = v[e.mask_slice].reshape(e.K, e.p)
        for k in range(e.K):
            if not mask[k].any():
                mask[k, np.random.randint(e.p)] = 1
        v[e.mask_slice] = mask.reshape(-1)
        return v


class PavementSparseAGDSObjective:
    """Adapter exposing the pavement genome to SparseEA_AGDS."""

    is_multi = True
    algorithm = None
    instance_name = "pavement_agds"

    def __init__(self, mo_evaluator, max_time_s: Optional[float] = None,
                 seed: int = 0):
        self.mo = mo_evaluator
        self._max_time = max_time_s
        self._seed = seed
        self._obj_1 = "composite_bic"
        self._obj_2 = ("log_holdout_rmse"
                       if mo_evaluator.test_df is not None
                       else "mean_n_params")
        self._discrete_values = [list(range(h + 1))
                                 for h in _genome_high(mo_evaluator)]
        self.Last_Sol = None

    def get_num_parameters(self):
        return self.mo.dimension

    def get_value(self, i):
        return int(np.random.choice(self._discrete_values[int(i)]))

    def is_discrete(self, i):
        return True

    def use_random_seed(self):
        return True

    def set_random_seed(self):
        np.random.seed(self._seed)

    def get_max_time(self):
        return self._max_time if self._max_time else float("inf")

    def get_fitness(self, layout, multi=False, max_routine=2):
        v = np.clip(np.asarray(layout, float), 0, None).astype(int)
        v = np.minimum(v, _genome_high(self.mo))
        obj = self.mo.fitness(v)
        self.Last_Sol = list(v)
        if multi:
            return float(obj[0]), float(obj[1])
        return float(obj[0])

    def _get_obj1(self):
        return self._obj_1

    def _get_obj2(self):
        return self._obj_2

    def modify_initial_fit(self, model_nature):  # pragma: no cover
        raise RuntimeError("not supported - skipped by the engine")

    def reconstruct_vector(self, a):  # pragma: no cover
        return list(a)


def _nondominated_from_cache(mo):
    vecs = np.array([np.asarray(k, int) for k in mo._cache])
    objs = np.array([mo._cache[k] for k in mo._cache], dtype=float)
    keep = []
    for i in range(len(objs)):
        dominated = np.any(
            np.all(objs <= objs[i], axis=1) & np.any(objs < objs[i], axis=1))
        if not dominated:
            keep.append(i)
    return vecs[keep], objs[keep]


def run_pavement_sparse_agds(
    df, id_col, psi_col, cont_vars, cat_vars, membership,
    test_df=None, constraints=None,
    generations: int = 20, seed: int = 0, max_time_s: Optional[float] = None,
    time_col: str = "age", treatment_col: Optional[str] = None,
    hazard_time_mode: str = "recurrent", hazard_frailty: bool = True,
    enable_markov: bool = False, enable_hazard: bool = False,
    enable_temporal: bool = True, temporal_candidates=None,
):
    mo = PavementMultiObjectiveEvaluator(
        df, id_col, psi_col, cont_vars, cat_vars, membership,
        constraints=constraints, test_df=test_df,
        time_col=time_col, treatment_col=treatment_col,
        hazard_time_mode=hazard_time_mode,
        enable_markov=enable_markov, enable_hazard=enable_hazard,
        enable_temporal=enable_temporal,
        temporal_candidates=temporal_candidates)
    objective = PavementSparseAGDSObjective(
        mo, max_time_s=max_time_s, seed=seed)
    sparse_ea_agds(
        objective,
        MAX_ITERATIONS=int(generations),
        _max_iter=int(generations),
        _max_time=max_time_s,
        verbose=False,
    )
    vecs, objs = _nondominated_from_cache(mo)
    structures = [mo.decode(v) for v in vecs]
    return {"front": structures, "objectives": objs,
            "all_objectives": objs, "engine": "sparseea-agds",
            "evaluator": mo, "aux": mo._aux,
            "front_records": mo.front_records(vecs, objs)}


def run_pavement_multiobjective_search(
    df, id_col, psi_col, cont_vars, cat_vars, membership,
    test_df=None, constraints=None,
    pop_size: int = 24, generations: int = 20, seed: int = 0,
    time_col: str = "age", treatment_col: Optional[str] = None,
    hazard_time_mode: str = "recurrent", hazard_frailty: bool = True,
    engine: str = "agds", max_time_s: Optional[float] = None,
    enable_markov: bool = False, enable_hazard: bool = False,
    enable_temporal: bool = True, temporal_candidates=None,
):
    """Multi-objective pavement structure search (default SparseEA-AGDS).

    Returns dict: Pareto ``front`` structures, ``objectives`` (F,2)
    [composite BIC, log-scale hold-out RMSE], ``engine``, ``evaluator``.
    """
    np.random.seed(seed)
    if str(engine).lower() in {"agds", "sparseea", "sparseea-agds"}:
        return run_pavement_sparse_agds(
            df, id_col, psi_col, cont_vars, cat_vars, membership,
            test_df=test_df, constraints=constraints,
            generations=generations, seed=seed, max_time_s=max_time_s,
            time_col=time_col, treatment_col=treatment_col,
            hazard_time_mode=hazard_time_mode,
            hazard_frailty=hazard_frailty,
            enable_markov=enable_markov, enable_hazard=enable_hazard,
            enable_temporal=enable_temporal,
            temporal_candidates=temporal_candidates)

    mo = PavementMultiObjectiveEvaluator(
        df, id_col, psi_col, cont_vars, cat_vars, membership,
        constraints=constraints, test_df=test_df,
        time_col=time_col, treatment_col=treatment_col,
        hazard_time_mode=hazard_time_mode,
        hazard_frailty=hazard_frailty,
        enable_markov=enable_markov, enable_hazard=enable_hazard,
        enable_temporal=enable_temporal,
        temporal_candidates=temporal_candidates)
    op = _PavementOperator(mo)
    # NSGA2Engine interprets max_iter as a TOTAL evaluation budget:
    #   generations = max_iter // pop_size
    engine_obj = PavementNSGA2(evaluator=mo, operator=op,
                               dimension=mo.dimension,
                               pop_size=pop_size,
                               max_iter=max(1, pop_size * generations))
    pop, scores = engine_obj.optimize()
    scores = np.atleast_2d(scores)

    keep = [i for i in range(len(scores))
            if not np.any(np.all(scores <= scores[i], axis=1)
                          & np.any(scores < scores[i], axis=1))]
    fvecs = np.array([pop[i] for i in keep], dtype=int)
    structures = [mo.decode(v) for v in fvecs]
    return {"front": structures, "objectives": scores[keep],
            "all_objectives": scores, "engine": "nsga2",
            "evaluator": mo, "aux": mo._aux,
            "front_records": mo.front_records(fvecs, scores[keep])}
