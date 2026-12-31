# =======================================================================
# main_hpc_lc_patch.py
# =======================================================================
#
# Drop this file next to main_hpc.py and import it INSTEAD of importing
# the patched pieces from main_hpc directly.  The module monkey-patches
# the live objects so everything downstream (StructureEvaluatorLC, etc.)
# picks up the changes automatically.
#
# What is added
# ─────────────
# Membership variables: covariates that explain which latent class an
# individual belongs to.  Instead of fixed class-share constants pi_c,
# the class probability for individual n becomes:
#
#   pi_c(n) = softmax( gamma_c · [1, z_n1, …, z_nK] )
#
# where z_nk are the membership covariates for individual n.
#
# Role encoding (extends the existing role scheme)
# ─────────────────────────────────────────────────
#   Role 7 – Membership only
#             Variable enters the class-probability equation (gamma).
#             It has NO effect in the outcome equation.
#             When latent_classes = 1 → treated as excluded (role 0).
#
#   Role 8 – Membership + class-specific outcome
#             Variable enters BOTH the class-probability equation (gamma)
#             AND the outcome equation as a fixed covariate.
#             Because the model has C classes, each class gets its own
#             fixed coefficient for this variable automatically.
#             When latent_classes = 1 → treated as fixed (role 1).
#
# Parameter layout for a C-class model with K_mem membership variables
# ─────────────────────────────────────────────────────────────────────
#   params = [
#       theta_1  (K_base params for class 1's outcome model)
#       theta_2
#       ...
#       theta_C
#       gamma_flat  ((C-1) * (K_mem + 1) params)
#                   gamma_flat.reshape(C-1, K_mem+1)
#                   columns: [intercept, z1, z2, …, zK_mem]
#                   row c: log-odds coefficients for class c+1 vs class 1
#   ]
#
# Backward compatibility
# ─────────────────────
# When K_mem = 0, gamma_flat has shape (C-1, 1) — only an intercept per
# class — which is identical to the previous constant logits vector.
# All existing code that does not specify membership_terms continues to
# work without modification.
#
# HOW TO APPLY
# ─────────────
# At the top of experiment_package.py (or your run script) add:
#
#   import main_hpc_lc_patch   # applies patches and exports new symbols
#
# Then import from this module instead of main_hpc where needed:
#
#   from main_hpc_lc_patch import (
#       ModelSpec, build_param_index, mixed_model_loglik,
#       build_model_from_manual_spec, print_summary_lc
#   )
# =======================================================================

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, replace
from functools import partial
from scipy import stats as scipy_stats
try:
    from . import parameter_report as _report
    from .parameter_report import align_gse_scores
except ImportError:
    import parameter_report as _report
    from parameter_report import align_gse_scores

try:
    from .panel_means import group_mean, panel_mean
except ImportError:
    from panel_means import group_mean, panel_mean
try:
    from .search_errors import expected_failure
except ImportError:  # flat import fallback
    from search_errors import expected_failure

try:
    import jax
    import jax.numpy as jnp
    import jax.scipy as jsp
except (ImportError, OSError) as _jax_exc:  # pragma: no cover - dependency guard
    expected_failure(_jax_exc, context="loading JAX", dependency="jax")
    raise
try:
    from jaxopt import LBFGS
except (ImportError, OSError) as _jaxopt_exc:  # pragma: no cover - dependency guard
    expected_failure(_jaxopt_exc, context="loading jaxopt", dependency="jaxopt")
    raise

try:
    from .regularization import compute_regularized_estimates_jax
except ImportError:
    from regularization import compute_regularized_estimates_jax

try:
    from .em_class_diagnostics import (
        EMAllStartsFailedError,
        class_responsibility_diagnostics,
        classify_em_termination,
        initial_parameters_sha256,
        model_spec_sha256,
        serialise_model_spec,
    )
except ImportError:  # flat import fallback
    from em_class_diagnostics import (
        EMAllStartsFailedError,
        class_responsibility_diagnostics,
        classify_em_termination,
        initial_parameters_sha256,
        model_spec_sha256,
        serialise_model_spec,
    )

# ── Import the rest of main_hpc unchanged ──────────────────────────────
try:
    from . import main_hpc as _hpc  # type: ignore[attr-defined]
    from .main_hpc import (
        build_jax_data,          # extended below
        build_model_from_manual_spec as _orig_build_model,
        parse_manual_spec,
        balance_panel_dataframe,
        extract_offset,
        generate_halton_normal,
        generate_sobol_normal,
        build_base_index,
        CountModel,
        compute_standard_errors,
        decode_distribution,
        poisson_loglik,
        nb2_dispersion,
        nb2_loglik,
        nb2_logpmf,
        nb1_loglik,
        gaussian_loglik,
        lognormal_loglik,
        tobit_loglik,
        build_eta,
        _positive_scale,
        ensure_3d,
        unpack_params,
        DIST_MAP,
        _class_weights,
        _site_marginal,
        _total_loglik,
    )
except ImportError:
    import main_hpc as _hpc
    from main_hpc import (
        build_jax_data,          # extended below
        build_model_from_manual_spec as _orig_build_model,
        parse_manual_spec,
        balance_panel_dataframe,
        extract_offset,
        generate_halton_normal,
        generate_sobol_normal,
        build_base_index,
        CountModel,
        compute_standard_errors,
        decode_distribution,
        poisson_loglik,
        nb2_dispersion,
        nb2_loglik,
        nb2_logpmf,
        nb1_loglik,
        gaussian_loglik,
        lognormal_loglik,
        tobit_loglik,
        build_eta,
        _positive_scale,
        ensure_3d,
        unpack_params,
        DIST_MAP,
        _class_weights,
        _site_marginal,
        _total_loglik,
    )

try:
    from ._jax_config import configure_jax
except ImportError:  # flat import (script run from inside the package dir)
    from _jax_config import configure_jax
configure_jax()


# ═══════════════════════════════════════════════════════════════════════
# 0.  Tobit OLS initialiser
#     Computes OLS starting values from the non-censored observations.
#     Used by fit_manual_model to bypass the Poisson-style prefit for
#     Tobit models (which would give completely wrong starting values).
# ═══════════════════════════════════════════════════════════════════════

def _tobit_ols_init(data: dict, K_base: int) -> np.ndarray:
    """
    Return an initial parameter vector of length K_base for a Tobit model.

    Strategy
    --------
    1. Average the fixed-effect design matrix Xf and outcomes y over
       the panel dimension to get one row per individual.
    2. Fit OLS on the non-censored rows (y > 0).
    3. Estimate sigma from the OLS residuals.
    4. Pack [beta_ols, sigma_raw] where sigma_raw = log(exp(sigma)-1)
       (inverse of softplus so that softplus(sigma_raw) = sigma).
    """
    y_raw = np.array(data["y"])          # (N, P, 1) or (N, P)
    Xf    = np.array(data["Xf"])         # (N, P, Kf)

    if y_raw.ndim == 3:
        y_flat = y_raw[:, :, 0].mean(axis=1)
    else:
        y_flat = y_raw.mean(axis=1)

    X_flat = Xf.mean(axis=1)             # (N, Kf)
    Kf     = X_flat.shape[1]

    nz = y_flat > 0
    if nz.sum() < Kf + 2:
        nz = np.ones(len(y_flat), dtype=bool)

    y_nz = y_flat[nz]
    X_nz = X_flat[nz]

    try:
        beta_ols = np.linalg.lstsq(X_nz, y_nz, rcond=None)[0]
    except Exception:
        beta_ols = np.zeros(Kf)

    resid     = y_nz - X_nz @ beta_ols
    sigma_hat = max(float(resid.std()), 0.1)
    # inverse-softplus so that softplus(sigma_raw) ≈ sigma_hat
    sigma_raw = float(np.log(np.exp(sigma_hat) - 1.0 + 1e-8))

    params = np.zeros(K_base)
    params[:Kf]        = beta_ols
    params[K_base - 1] = sigma_raw       # sigma is always the last param

    return params


# ═══════════════════════════════════════════════════════════════════════
# 1.  EXTENDED ModelSpec
#     Adds membership_names and K_membership.
#     Replaces the dataclass in main_hpc.
# ═══════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ModelSpec:
    Kf:                  int
    Kr_ind:              int
    Kr_cor:              int
    Kg:                  int
    Kh:                  int
    # Defaults mirror main_hpc.ModelSpec exactly.  This class replaces the
    # base class, so any caller that omits the optional core fields must keep
    # working regardless of import/collection order (for example
    # `ModelSpec(Kf=1, Kr_ind=0, Kr_cor=0, Kg=0, Kh=0, model="nb")`).
    Kv:                  int = 0
    Kzi:                 int = 0
    model:               str = "poisson"
    zero_inflated:       bool = False
    fixed_names:         tuple = ()
    zi_names:            tuple = ()
    random_ind_names:    tuple = ()
    random_cor_names:    tuple = ()
    grouped_names:       tuple = ()
    hetro_names:         tuple = ()
    hetro_var_names:     tuple = ()
    Kgse:                int   = 0
    gse_names:           tuple = ()
    random_ind_dists:    tuple = ()
    random_cor_dists:    tuple = ()
    grouped_dists:       tuple = ()
    # ——— VARIANCE REGULARISATION ————
    # Log-barrier keeping random-SD / dispersion scale params away from zero
    # (see _variance_penalty).  Set variance_reg = 0.0 to disable.
    variance_reg:   float = 10.0
    variance_floor: float = 1e-3
    variance_cap:   float = 50.0
    # Keep the base class's fields first and in order so a positional
    # construction that is valid for main_hpc.ModelSpec is also valid here.
    latent_classes: int = 1
    # ——— MEMBERSHIP ————
    membership_names:    tuple = ()   # pooled set of all membership variables (union over classes)
    K_membership:        int   = 0    # len(membership_names) — total unique membership vars
    class_membership_idx: tuple = ()  # per-class-column indices into the pooled membership list
                                      #   tuple of tuples, one per non-reference class (length C-1)
                                      #   e.g. ( (0,), (0,1) ) means class 2 uses var 0; class 3 uses vars 0,1
    class_models:        tuple = ()   # per-class model strings (eg ("poisson","nb"))
    # ——— HIERARCHICAL (NESTED) RANDOM PARAMETERS ————
    # One flag per independent random coefficient: True pins its mean to 0
    # because it is the site-level deviation of a coefficient that is also
    # random at the group level (manual_spec["nested_rdm_terms"]).
    ind_zero_mean:       tuple = ()
    min_class_proportion: float = 0.15  # minimum posterior-mean proportion per class (will be scaled by C internally)
    # ——— PER-CLASS COVARIATE SELECTION ————
    class_fixed_idx:     tuple = ()   # per-class column indices into Xf (tuple of tuples)
    class_rdm_ind_idx:   tuple = ()   # per-class column indices into Xr_ind
    class_rdm_cor_idx:   tuple = ()   # per-class column indices into Xr_cor
    class_variable_masks: tuple = ()  # per-class variable sets (frozensets) [NEW: alternative to indices]
    l2_penalty:          float = 0.0  # naive L2 ridge strength on non-intercept params (0 = off; opt-in only)
    # ——— DEFAULT IN-LOOP REGULARISATION ————
    # Every M-step outcome-parameter update is shrunk with PARTE (Alghamdi
    # et al. 2026) immediately after the LBFGS solve, using (k, d) selected
    # adaptively from the per-class Fisher information — there is no fixed
    # "default lambda" the way there would be for naive L2; the paper's
    # whole premise is that (k, d) are data-adaptive rather than preset.
    parte_shrinkage_in_loop: bool = True
    parte_variant:        str  = "k3d3"  # "k1d1" | "k2d2" | "k3d3"

    @property
    def K_random_total(self):
        return self.Kr_cor + self.Kr_ind

    @property
    def models(self) -> tuple:
        """Per-class model strings.  Broadcasts `model` when class_models is empty."""
        if self.class_models and self.latent_classes > 1:
            return tuple(self.class_models) + tuple(
                self.model for _ in range(self.latent_classes - len(self.class_models))
            )
        return tuple(self.model for _ in range(max(1, self.latent_classes)))


# Monkey-patch so the rest of main_hpc sees the new class
_hpc.ModelSpec = ModelSpec


# ═══════════════════════════════════════════════════════════════════════
# 2.  build_param_index
#     LC tail is now (C-1)*(K_mem+1) instead of (C-1).
# ═══════════════════════════════════════════════════════════════════════

def build_param_index(spec: ModelSpec) -> dict:

    if spec.latent_classes == 1:
        return build_base_index(spec)

    C     = spec.latent_classes
    K_mem = spec.K_membership
    models = spec.models  # per-class model strings

    # ── Per-class membership indices (new) ─────────────────────────────
    # class_membership_idx: tuple of tuples, length C-1, one per non-reference class
    #   class 2 (first non-ref) → class_membership_idx[0] = (0, 2) etc.
    _cm_idx = spec.class_membership_idx
    if _cm_idx and len(_cm_idx) == C - 1 and K_mem > 0:
        per_class_K_mem = tuple(len(idx_tup) for idx_tup in _cm_idx)
    else:
        per_class_K_mem = tuple(K_mem for _ in range(C - 1))
        # Build default indices: all vars for all classes
        _cm_idx = tuple(tuple(range(K_mem)) for _ in range(C - 1))

    # Compute per-class K_base (may differ by model type AND per-class variables)
    base_spec_no_lc = replace(spec, latent_classes=1)
    class_offsets = []   # start index of each class's theta in flat param vector
    class_K_base  = []   # number of parameters per class
    offset = 0
    for c in range(C):
        _model_c = models[c]
        # Build per-class spec with correct Kf and Kr* from class_fixed_idx
        _spec_c = base_spec_no_lc
        if spec.class_fixed_idx and c < len(spec.class_fixed_idx):
            cfix = spec.class_fixed_idx[c]
            if len(cfix) < spec.Kf:
                _spec_c = replace(_spec_c, Kf=len(cfix))
        _base_idx_c = build_base_index(_spec_c, model=_model_c)
        _Kc = _base_idx_c["total_params"]
        class_offsets.append(offset)
        class_K_base.append(_Kc)
        offset += _Kc

    total_theta = offset

    index = {}
    index["class_params"]   = (0, total_theta)
    index["class_offsets"]  = tuple(class_offsets)
    index["class_K_base"]   = tuple(class_K_base)
    index["class_models"]   = tuple(models)

    # ── Gamma: jagged per-class arrays (one per non-reference class) ───
    # gamma_c has shape (K_c+1,) where K_c = number of membership vars for that class
    gamma_offsets = []
    gamma_sizes = []
    idx = total_theta
    for c in range(C - 1):
        Kc = per_class_K_mem[c]
        gamma_offsets.append(idx)
        gamma_sizes.append(Kc + 1)  # +1 for intercept
        idx += (Kc + 1)

    index["class_gamma_offsets"] = tuple(gamma_offsets)
    index["class_gamma_sizes"]   = tuple(gamma_sizes)
    index["class_gamma"]         = (total_theta, idx)
    index["membership_class_idx"] = _cm_idx  # which pooled cols each class uses

    gamma_size = idx - total_theta
    index["gamma_size"] = gamma_size

    index["K_base"]         = class_K_base[0] if class_K_base else 0  # legacy compat
    index["K_mem"]          = K_mem
    index["total_params"]   = idx

    return index


_hpc.build_param_index = build_param_index


# ═══════════════════════════════════════════════════════════════════════
# 3.  Extended build_jax_data
#     Adds membership_cols parameter; appends Xmem to the data dict.
# ═══════════════════════════════════════════════════════════════════════

def build_jax_data(
    df,
    id_col,
    y_col,
    group_id_col=None,
    fixed_cols=None,
    random_ind_cols=None,
    random_cor_cols=None,
    grouped_cols=None,
    hetro_cols=None,
    hetro_var_cols=None,
    gse_cols=None,
    gse_scores=None,
    gse_random_vars=None,
    offset_col=None,
    draws_ind=None,
    draws_cor=None,
    draws_g=None,
    random_ind_dists=None,
    random_cor_dists=None,
    grouped_dists=None,
    zi_cols=None,
    membership_cols=None,
    class_membership_cols=None,  # NEW: per-class membership variable lists (list of lists, length C-1)
    class_fixed_cols=None,       # per-class fixed variable lists (list of lists)
    class_rdm_ind_cols=None,     # per-class random indep lists
    class_rdm_cor_cols=None,     # per-class random corr lists
    event_col=None,              # survival/hazard: column of 0/1 event flags
    draw_method='sobol',        # 'halton' or 'sobol' (Sobol faster, more stable)
    standardize=True,
    R=200,
):
    fixed_cols        = fixed_cols        or []
    random_ind_cols   = random_ind_cols   or []
    random_cor_cols   = random_cor_cols   or []
    grouped_cols      = grouped_cols      or []
    hetro_cols        = hetro_cols        or []
    hetro_var_cols    = hetro_var_cols    or []
    gse_cols          = gse_cols          or []
    zi_cols           = zi_cols           or []
    membership_cols   = membership_cols   or []          # NEW
    random_ind_dists  = random_ind_dists  or []
    random_cor_dists  = random_cor_dists  or []
    grouped_dists     = grouped_dists     or []

    intercept_name = "__INTERCEPT__"
    df = df.copy()
    df[intercept_name] = 1.0

    # ——— Standardise continuous predictors (membership cols too) ————
    _predictor_cols = list(set(
        fixed_cols + random_ind_cols + random_cor_cols
        + grouped_cols + hetro_cols + hetro_var_cols + gse_cols + zi_cols + membership_cols
    ))
    # ``standardize=False`` preserves the scale the caller supplied.  See the
    # matching note in main_hpc.build_jax_data: re-centring log(AADT) turns a
    # random elasticity into a random coefficient on centred AADT, adding an
    # implied random intercept of SD = tau * mean(log AADT).
    _scaler = _hpc.compute_scaler(df, _predictor_cols) if standardize else {}
    # Random-coefficient columns are SCALED but never CENTRED: with a random
    # slope, beta_i*(x - m)/s is a different model from beta_i*x (centring
    # adds an implied random intercept beta_i*m/s, e.g. SD = tau*mean(lnAADT)).
    # Scaling alone is an exact reparameterisation, so estimates map back
    # to the caller's units and match software that uses raw columns.
    for _rc in set(random_ind_cols) | set(random_cor_cols) | set(grouped_cols):
        if _rc in _scaler:
            _scaler[_rc] = (0.0, _scaler[_rc][1])
    if _scaler:
        df = _hpc.apply_scaler(df, _scaler)

    all_features = list(set(
        [intercept_name]
        + fixed_cols + random_ind_cols + random_cor_cols
        + grouped_cols + hetro_cols + hetro_var_cols + gse_cols + zi_cols + membership_cols   # NEW
    ))

    # Survival/hazard: the right-censoring indicator has to live on the SAME
    # balanced (N, P) grid as y/mask, so it is routed through
    # balance_panel_dataframe and extracted by the same col_map rather than
    # hand-built -- hand-building is how the event vector silently drifts out
    # of alignment with the durations.
    _bal_features = all_features + ([event_col] if event_col else [])
    X_all, y, mask = balance_panel_dataframe(df, id_col, y_col, _bal_features)

    # Group IDs - compute per-individual (N) not per-observation (N*P)
    if group_id_col is not None and len(grouped_cols) > 0:
        # Get unique individuals from balanced panel
        _, group_codes = _hpc._panel_group_codes(df, id_col, group_id_col)
        G = len(np.unique(group_codes))
    else:
        group_codes = None
        G = 0

    col_map = {col: i for i, col in enumerate(_bal_features)}

    def extract(cols):
        if len(cols) == 0:
            return np.zeros((X_all.shape[0], X_all.shape[1], 0))
        idx = [col_map[c] for c in cols if c in col_map]
        return X_all[:, :, idx]

    _event = extract([event_col]) if event_col else None
    if _event is not None:
        # Missing event flags mean "not yet observed" -> censored.
        _event = np.nan_to_num(np.asarray(_event, dtype=float), nan=0.0)

    fixed_cols_with_intercept = [intercept_name] + fixed_cols
    Xf   = np.concatenate([extract([intercept_name]), extract(fixed_cols)], axis=2)
    Xr_ind = extract(random_ind_cols)
    Xr_cor = extract(random_cor_cols)
    Xg     = extract(grouped_cols)
    Xh     = extract(hetro_cols)
    Xh_var = extract(hetro_var_cols)
    Xgse   = extract(gse_cols)
    Xzi    = extract(zi_cols)
    Xmem   = extract(membership_cols)    # NEW  shape (N, P, K_mem)

    # ——— Per-class column indices (for class-specific variable sets) ————
    _fixed_names = [intercept_name] + fixed_cols
    _fixed_map = {name: i for i, name in enumerate(_fixed_names)}
    _class_fixed_idx = []
    if class_fixed_cols and len(class_fixed_cols) > 0:
        for cfix in class_fixed_cols:
            cfix_with_int = [intercept_name] + list(cfix)
            _class_fixed_idx.append(tuple(
                _fixed_map[n] for n in cfix_with_int if n in _fixed_map
            ))
    else:
        _class_fixed_idx = ()
    class_fixed_idx = tuple(_class_fixed_idx)

    # ── Per-class membership column indices ────────────────────────────
    _mem_names = list(membership_cols)
    _mem_map = {name: i for i, name in enumerate(_mem_names)}
    _class_membership_idx = []  # one tuple per non-reference class
    if class_membership_cols and len(class_membership_cols) > 0 and len(_mem_names) > 0:
        for cm_list in class_membership_cols:
            _idx_c = tuple(_mem_map[n] for n in cm_list if n in _mem_map)
            _class_membership_idx.append(_idx_c)
    class_membership_idx = tuple(_class_membership_idx) if _class_membership_idx else ()

    N, P = y.shape[0], y.shape[1]

    if offset_col:
        offset = extract_offset(df, id_col, offset_col)
    else:
        offset = np.zeros((N, P, 1))

    # Auto-generate draws when not provided but random cols are present.
    _draw_fn = generate_sobol_normal if draw_method == 'sobol' else generate_halton_normal
    if draws_ind is None and random_ind_cols:
        draws_ind = _draw_fn(N, len(random_ind_cols), R, seed=42)
    if draws_cor is None and random_cor_cols:
        draws_cor = _draw_fn(N, len(random_cor_cols), R, seed=43)
    if draws_g is None and grouped_cols:
        n_groups = len(np.unique(group_codes)) if group_codes is not None else 1
        draws_g   = _draw_fn(n_groups, len(grouped_cols),    R, seed=44)

    # A grouped coefficient is constant within a group, so its mean is shifted
    # by the group's average helper values, not by each site's.
    Xh_group = group_mean(
        Xh, mask, np.zeros(N, dtype=int) if group_codes is None else group_codes,
        0 if draws_g is None else int(draws_g.shape[0]))

    # GSE gradient scores (N, P, Kgse): explicit array wins, else df columns.
    # Callers standardise via random_parameter_structure.standardise_scores.
    if gse_scores is not None:
        _g = align_gse_scores(
            gse_scores, list(random_cor_cols) + list(random_ind_cols),
            np.sort(pd.unique(df[id_col])), declared=gse_random_vars,
            input_order=pd.unique(df[id_col]))
        if _g.ndim == 2:
            _g = np.broadcast_to(_g[:, None, :], (N, P, _g.shape[1])).copy()
        _G = _g
    else:
        _G = np.asarray(Xgse, dtype=float)
    if _G.shape[2] == 0:
        _G = np.zeros((N, P, 0))

    data = {
        "Xf":       jnp.array(Xf),
        "Xr_ind":   jnp.array(Xr_ind),
        "Xr_cor":   jnp.array(Xr_cor),
        "Xg":       jnp.array(Xg),
        "Xh":       jnp.array(Xh),
        "Xh_var":   jnp.array(Xh_var),
        "G":        jnp.array(_G),
        "Xh_group": jnp.array(Xh_group),
        "Xzi":      jnp.array(Xzi),
        "Xmem":     jnp.array(Xmem),    # NEW
        "y":        jnp.array(y),
        "mask":     jnp.array(mask),
        "offset":   jnp.array(offset),
        # Right-censoring indicator (N, P, 1): 1 = event observed, 0 = censored.
        # Only present for survival/hazard specs.  NOTE this is NOT the same
        # as "mask": mask marks structurally valid (N, P) slots, event marks
        # whether a valid slot is an observed failure or a censored one.
        "event":    jnp.array(_event) if _event is not None else jnp.ones((N, P, 1)),
        "draws_ind":jnp.zeros((N, 0, R)) if draws_ind is None else jnp.array(draws_ind),
        "draws_cor":jnp.zeros((N, 0, R)) if draws_cor is None else jnp.array(draws_cor),
        "draws_g":  jnp.zeros((N, 0, R)) if draws_g   is None else jnp.array(draws_g),
        "group_ids":jnp.array(group_codes) if group_codes is not None
                    else jnp.zeros(N, dtype=int),
        # Plain Python dict — used by print_summary for back-transformation.
        "scaler": _scaler,
    }

    spec = ModelSpec(
        Kf=Xf.shape[2],
        Kr_ind=Xr_ind.shape[2],
        Kr_cor=Xr_cor.shape[2],
        Kg=Xg.shape[2],
        Kh=Xh.shape[2],
        Kv=Xh_var.shape[2],
        zi_names=tuple(zi_cols),
        Kzi=Xzi.shape[2],
        zero_inflated=(len(zi_cols) > 0),
        model="poisson",
        fixed_names=tuple(fixed_cols_with_intercept),
        random_ind_names=tuple(random_ind_cols),
        random_cor_names=tuple(random_cor_cols),
        grouped_names=tuple(grouped_cols),
        hetro_names=tuple(hetro_cols),
        hetro_var_names=tuple(hetro_var_cols),
        Kgse=int(_G.shape[2]),
        gse_names=tuple(gse_cols),
        random_ind_dists=tuple(random_ind_dists),
        random_cor_dists=tuple(random_cor_dists),
        grouped_dists=tuple(grouped_dists),
        membership_names=tuple(membership_cols),    # NEW
        K_membership=Xmem.shape[2],                # NEW
        class_membership_idx=class_membership_idx, # NEW: per-class membership column indices
        class_models=(),                           # set by caller via replace()
        class_fixed_idx=class_fixed_idx,           # per-class Xf column indices
    )

    return data, spec


_hpc.build_jax_data = build_jax_data


# ═══════════════════════════════════════════════════════════════════════
# 4.  Extended parse_manual_spec
#     Handles "membership_terms" key in the spec dict.
# ═══════════════════════════════════════════════════════════════════════

def _validate_role_exclusivity(manual_spec: dict):
    """Roles of a given variable are mutually exclusive (see main_hpc)."""
    from collections import defaultdict

    def _base(term):
        return str(term).split(":")[0].strip()

    roles = defaultdict(set)
    for term in manual_spec.get("fixed_terms", []) or []:
        roles[_base(term)].add("fixed")
    for term in manual_spec.get("rdm_terms", []) or []:
        roles[_base(term)].add("rdm")
    for term in manual_spec.get("rdm_cor_terms", []) or []:
        roles[_base(term)].add("rdm_cor")
    for term in manual_spec.get("grouped_terms", []) or []:
        roles[_base(term)].add("grouped")
    for term in manual_spec.get("hetro_in_means", []) or []:
        roles[_base(term)].add("hetro_in_means")
    for term in manual_spec.get("hetro_in_variances", []) or []:
        roles[_base(term)].add("hetro_in_variances")
    for col in manual_spec.get("gse_cols", []) or []:
        roles[_base(col)].add("gse")

    # Hierarchical random parameters: a variable may be random at the GROUP
    # level (grouped_terms, carries the mean) AND at the SITE level
    # (nested_rdm_terms, zero-mean deviation) -- beta_ij = b + s_g u_j +
    # s_s v_ij. That is identified, unlike listing it in rdm_terms twice.
    for t in manual_spec.get("nested_rdm_terms", []) or []:
        _d = str(t).split(":")[1].strip() if ":" in str(t) else "normal"
        if _d != "normal":
            raise ValueError(
                f"nested_rdm_terms must be normal (zero-mean site deviation); got {t!r}")
    nested = [_base(t) for t in manual_spec.get("nested_rdm_terms", []) or []]
    grouped_vars = {_base(t) for t in manual_spec.get("grouped_terms", []) or []}
    bad = [v for v in nested if v not in grouped_vars]
    if bad:
        raise ValueError(
            "nested_rdm_terms must also appear in grouped_terms (the group "
            f"level carries the mean): {bad}")
    for v in nested:
        if roles.get(v, set()) - {"grouped"}:
            raise ValueError(
                f"{v!r} is in nested_rdm_terms and also in "
                f"{sorted(roles[v] - {'grouped'})}; a nested variable may "
                "only additionally be a grouped term.")

    clashing = {v: sorted(r) for v, r in roles.items() if len(r) > 1}
    if clashing:
        try:
            from .search_errors import InvalidSpecificationError
        except ImportError:
            from search_errors import InvalidSpecificationError
        raise InvalidSpecificationError(
            "Non-identified random-parameter specification: the following "
            "variable(s) appear under multiple roles (a variable must be "
            "either fixed or random, not both): "
            + ", ".join(f"{v!r} -> {rs}" for v, rs in clashing.items())
        )

    # Per-class lists obey the same rule within each latent class.
    class_roles = {}
    for field, role in (("class_fixed", "fixed"), ("class_rdm_ind", "rdm"),
                        ("class_rdm_cor", "rdm_cor")):
        per_class = manual_spec.get(field)
        if not per_class:
            continue
        for c, vars_c in enumerate(per_class):
            for v in vars_c or []:
                class_roles.setdefault((c, _base(v)), set()).add(role)
    class_clashes = {f"class {c} var {v!r}": sorted(rs)
                     for (c, v), rs in class_roles.items() if len(rs) > 1}
    if class_clashes:
        try:
            from .search_errors import InvalidSpecificationError
        except ImportError:
            from search_errors import InvalidSpecificationError
        raise InvalidSpecificationError(
            "Non-identified per-class specification (same variable in "
            "multiple roles within a latent class): "
            + ", ".join(f"{k} -> {rs}" for k, rs in class_clashes.items())
        )


def parse_manual_spec(manual_spec: dict):
    _validate_role_exclusivity(manual_spec)
    fixed_cols        = manual_spec.get("fixed_terms", [])
    rdm_terms         = list(manual_spec.get("rdm_terms", []) or []) \
        + list(manual_spec.get("nested_rdm_terms", []) or [])
    rdm_cor_terms     = manual_spec.get("rdm_cor_terms", [])
    grouped_terms     = manual_spec.get("grouped_terms", [])
    hetro_terms       = manual_spec.get("hetro_in_means", [])
    hetro_var_terms   = manual_spec.get("hetro_in_variances", [])
    zi_cols           = manual_spec.get("zi_terms", [])
    membership_cols   = manual_spec.get("membership_terms", [])
    class_membership  = manual_spec.get("class_membership", None)  # per-class membership lists
    class_fixed       = manual_spec.get("class_fixed", None)   # per-class fixed lists
    class_rdm_ind     = manual_spec.get("class_rdm_ind", None)
    class_rdm_cor     = manual_spec.get("class_rdm_cor", None)

    random_ind       = [t.split(":")[0] for t in rdm_terms]
    random_cor       = [t.split(":")[0] for t in rdm_cor_terms]
    grouped_cols     = [t.split(":")[0] for t in grouped_terms]
    hetro_cols       = [t.split(":")[0].strip() for t in hetro_terms]
    hetro_var_cols   = [t.split(":")[0].strip() for t in hetro_var_terms]
    gse_cols         = list(manual_spec.get("gse_cols", []))
    gse_scores       = manual_spec.get("gse_scores", None)

    random_ind_dists  = [_hpc.split_term(t)[1] for t in rdm_terms]
    random_cor_dists  = [_hpc.split_term(t)[1] for t in rdm_cor_terms]
    grouped_dists     = [_hpc.split_term(t)[1] for t in grouped_terms]

    return (
        fixed_cols, random_ind, random_cor, grouped_cols, hetro_cols, hetro_var_cols,
        random_ind_dists, random_cor_dists, grouped_dists,
        zi_cols, membership_cols,
        class_fixed, class_rdm_ind, class_rdm_cor,
        class_membership,
        gse_cols, gse_scores,
    )


_hpc.parse_manual_spec = parse_manual_spec


# ———————————————————————————————————————————————————————————————————————————————
# 5.  Extended build_model_from_manual_spec
#     Passes membership_cols to build_jax_data.
# ———————————————————————————————————————————————————————————————————————————————

def build_model_from_manual_spec(
    df, manual_spec, id_col, y_col,
    offset_col=None, draws_ind=None, draws_cor=None, draws_g=None,
    draw_method='sobol', standardize=True, R=200, event_col=None
):
    (
        fixed_cols, random_ind, random_cor, grouped_cols, hetro_cols, hetro_var_cols,
        random_ind_dists, random_cor_dists, grouped_dists,
        zi_cols, membership_cols,
        class_fixed, class_rdm_ind, class_rdm_cor,
        class_membership,
        gse_cols, gse_scores,
    ) = parse_manual_spec(manual_spec)

    try:
        from .cmf_package import _validate_manual_spec_offset
    except ImportError:
        try:
            from metacountregressor.cmf_package import _validate_manual_spec_offset
        except ImportError:
            from cmf_package import _validate_manual_spec_offset
    _validate_manual_spec_offset(df, manual_spec, offset_col)

    data, spec = build_jax_data(
        df=df,
        id_col=id_col,
        y_col=y_col,
        group_id_col=manual_spec.get("group_id_col", None),
        fixed_cols=fixed_cols,
        random_ind_cols=random_ind,
        random_cor_cols=random_cor,
        grouped_cols=grouped_cols,
        hetro_cols=hetro_cols,
        hetro_var_cols=hetro_var_cols,
        gse_cols=gse_cols,
        gse_scores=gse_scores,
        gse_random_vars=manual_spec.get("gse_random_vars"),
        zi_cols=zi_cols,
        membership_cols=membership_cols,
        class_membership_cols=class_membership,   # NEW: per-class membership lists
        class_fixed_cols=class_fixed,
        offset_col=offset_col,
        draws_ind=draws_ind,
        draws_cor=draws_cor,
        draws_g=draws_g,
        random_ind_dists=random_ind_dists,
        random_cor_dists=random_cor_dists,
        grouped_dists=grouped_dists,
        event_col=event_col,
        draw_method=draw_method,
        standardize=standardize,
        R=R,
    )

    # ``dispersion`` is the historical on/off flag (0 = Poisson, non-zero = NB2).
    # An explicit ``model`` key overrides it, which is how the linear-variance
    # negative binomial (``"nb1"``) is requested; specs without the key keep the
    # old behaviour exactly.
    model_type = manual_spec.get("model") or (
        "nb" if manual_spec.get("dispersion", 0) else "poisson"
    )
    lc         = int(manual_spec.get("latent_classes", 1))
    class_models = tuple(manual_spec.get("class_models", ()))
    min_class_prop = float(manual_spec.get("min_class_proportion", 0.15))
    spec       = replace(spec, model=model_type, latent_classes=lc,
                         class_models=class_models,
                         min_class_proportion=min_class_prop)
    _nested = {str(t).split(":")[0].strip()
               for t in manual_spec.get("nested_rdm_terms", []) or []}
    if _nested:
        spec = replace(spec, ind_zero_mean=tuple(
            n in _nested for n in spec.random_ind_names))

    return data, spec


_hpc.build_model_from_manual_spec = build_model_from_manual_spec


# ═══════════════════════════════════════════════════════════════════════
# 6.  Mixed-model log-likelihood with membership covariates
#
#     The LC branch is the only section changed.  The single-class path
#     is identical to main_hpc so we keep it intact.
#
#     Class-probability model (NEW)
#     ─────────────────────────────
#     gamma  : (C-1, K_mem+1)   row c = log-odds coefficients for class c+1
#     Z_full : (N, K_mem+1)     col 0 = 1 (intercept), cols 1..K = members
#
#     log pi_i = log_softmax( Z_full @ gamma.T , axis=1 )   shape (N, C)
#
#     When K_mem=0, Z_full = ones(N,1) and gamma is just the (C-1) scalar
#     logits — backward-compatible with the old constant-pi behaviour.
# ═══════════════════════════════════════════════════════════════════════


def _l2_penalty(params, spec: ModelSpec):
    """
    L2 ridge penalty on non-intercept parameters.
    Only penalises outcome-model parameters (not membership gamma).
    Returns 0.0 when spec.l2_penalty <= 0.
    """
    if spec.l2_penalty <= 0.0:
        return 0.0
    lam = float(spec.l2_penalty)
    if spec.latent_classes > 1:
        C = spec.latent_classes
        pindex = build_param_index(spec)
        class_offsets = list(pindex["class_offsets"])
        class_K_base = list(pindex["class_K_base"])
        # Penalise all per-class outcome params except the intercept (param[0] of each class)
        s = 0.0
        for c in range(C):
            oc = class_offsets[c]
            kc = class_K_base[c]
            if kc > 1:
                s += jnp.sum(params[oc + 1 : oc + kc] ** 2)
        return lam * s
    else:
        if len(params) > 1:
            return lam * jnp.sum(params[1:] ** 2)
        return 0.0


def _variance_penalty(blocks, spec: ModelSpec, floor: float, vr: float):
    """
    Log-barrier regularisation that prevents random-effect standard
    deviations and the NB2 dispersion from collapsing to (effectively) zero.

    Each variance scale ``s`` (the actual scale the likelihood uses) is
    penalised by ``vr * relu(log(floor) - log(s))``.  Because this term is
    exactly zero once ``s >= floor`` yet grows without bound as ``s -> 0``
    (log-barrier), the optimiser is pushed to keep every random-SD and the
    dispersion strictly positive instead of degenerating the model.

    Scales used by the likelihood:
    * independent SD   : exp(log_sd_ind)
      * correlated SD     : exp(diag of Cholesky)        (always positive)
    * grouped SD        : exp(log_sd_g)
    * NB2 dispersion    : exp(log_alpha)
    """
    floor_log = jnp.log(floor)
    eps = 1e-12
    p = 0.0

    # Independent random SDs
    sd_ind = blocks.get("sd_ind")
    if sd_ind is not None:
        s = _positive_scale(sd_ind) + eps
        p += jnp.sum(jax.nn.relu(floor_log - jnp.log(s)))

    # Correlated random SDs = exp() of the Cholesky diagonal
    chol = blocks.get("chol")
    if chol is not None and spec.Kr_cor > 0:
        diag_idx = jnp.array([i * (i + 3) // 2 for i in range(spec.Kr_cor)])
        s = jnp.exp(chol[diag_idx]) + eps
        p += jnp.sum(jax.nn.relu(floor_log - jnp.log(s)))

    # Grouped random SDs (exponential log-SD scale in transform_draws)
    sd_g = blocks.get("sd_g")
    if sd_g is not None:
        s = _positive_scale(sd_g) + eps
        p += jnp.sum(jax.nn.relu(floor_log - jnp.log(s)))

    # NB2 dispersion (exponential log-dispersion scale in nb2_loglik)
    alpha = blocks.get("alpha")
    if alpha is not None:
        s = nb2_dispersion(alpha) + eps
        p += jax.nn.relu(floor_log - jnp.log(s))

    return vr * p


def mixed_model_loglik_reg(params, data, spec: ModelSpec, indivi: bool = False):
    """Regularised log-likelihood (L2 penalty added to unregularised objective)."""
    base = mixed_model_loglik(params, data, spec, indivi=indivi)
    penalty = _l2_penalty(params, spec)
    if indivi:
        N = data["y"].shape[0]
        return base + penalty / N
    return base + penalty


def _parte_shrink_theta(theta_c, objective, param_index_c: dict, variant: str = "k3d3"):
    """
    Apply PARTE (Alghamdi et al. 2026) shrinkage to a per-class outcome
    parameter vector immediately after its M-step MLE solve.

    ``objective`` must be the same weighted negative log-likelihood the
    M-step just minimised over ``theta_c`` — its Hessian at the solution
    is the (weighted) Fisher information PARTE shrinks against.  (k, d)
    are selected adaptively (eqs 37-41); there is no free hyperparameter.

    Falls back to the unshrunk ``theta_c`` when the class has fewer than
    two fixed-effect parameters (PARTE needs a >=2-D block to be meaningful).
    """
    fixed_key = "fixed" if "fixed" in param_index_c else "beta_f"
    if fixed_key not in param_index_c:
        return theta_c
    i0, i1 = int(param_index_c[fixed_key][0]), int(param_index_c[fixed_key][1])
    if (i1 - i0) < 2:
        return theta_c

    hess = jax.hessian(objective)(theta_c)
    theta_parte, _se_full, _beta_parte, _k, _d = compute_regularized_estimates_jax(
        theta_c, hess, i0, i1, variant
    )
    return theta_parte


# ── JIT-stable EM M-step machinery ──────────────────────────────────────
# jaxopt re-traces and re-compiles its while-loop on every ``solver.run()``
# call, and the original EM built a fresh objective closure per class per
# iteration with the current NumPy weights captured as a traced constant.
# The two combined made every EM iteration pay several XLA compilations.
# The helpers below build each objective once per class and keep the
# per-iteration quantities (weights, other-class gammas, balance penalty)
# as *dynamic* arguments, so one ``jax.jit(solver.run)`` compilation is
# reused across the whole EM run.
_LC_MSTEP_MAXITER = 300


def _make_weighted_theta_objective(data_c, spec_c, l2_penalty):
    """Stable per-class M-step objective; ``w_c`` (N, D) is a dynamic argument."""

    def objective(theta_c, w_c):
        ll = _loglik_by_group_draw(theta_c, data_c, spec_c)
        loss = -jnp.sum(w_c * ll)
        if l2_penalty > 0.0 and theta_c.shape[0] > 1:
            loss = loss + l2_penalty * jnp.sum(theta_c[1:] ** 2)
        return loss

    return objective


def _make_gamma_objective(cc, Z_mats_jnp, gamma_slices):
    """Stable per-class gamma objective; class ``cc``'s slice is optimised.

    ``gamma_all`` (flat gamma vector), ``w`` (posterior weights) and
    ``prior_weight`` (balance-prior strength) are all dynamic arguments.
    """
    n_classes = len(Z_mats_jnp)
    Ncur = Z_mats_jnp[cc].shape[0]
    zeros_col = jnp.zeros((Ncur, 1))

    def objective(gamma_c, w, gamma_all, prior_weight):
        logit_cols = []
        for tc in range(n_classes):
            if tc == cc:
                g_t = gamma_c
            else:
                i0, i1 = gamma_slices[tc]
                g_t = gamma_all[i0:i1]
            logit_cols.append(Z_mats_jnp[tc] @ g_t)
        li = jnp.stack(logit_cols, axis=1)
        lf = jnp.concatenate([zeros_col, li], axis=1)
        lp = jax.nn.log_softmax(lf, axis=1)
        ce = -jnp.sum(w * lp)
        log_pi_marg = jax.nn.log_softmax(
            jnp.mean(lf, axis=0, keepdims=True), axis=1
        )
        return ce - prior_weight * jnp.sum(log_pi_marg)

    return objective


def _make_jitted_runner(objective, maxiter=_LC_MSTEP_MAXITER):
    """Compile ``LBFGS.run`` once for a stable objective function."""
    solver = LBFGS(fun=objective, maxiter=int(maxiter), implicit_diff=False)
    return jax.jit(solver.run)


def _build_mstep_runners(C, class_data, class_base_specs, Z_mats_jnp,
                         per_class_K_mem, total_theta, l2_penalty):
    """Build stable jitted M-step runners for outcome and gamma blocks."""
    theta_objectives = [
        _make_weighted_theta_objective(
            class_data[c], class_base_specs[c], float(l2_penalty)
        )
        for c in range(C)
    ]
    theta_runners = [_make_jitted_runner(obj) for obj in theta_objectives]

    gamma_slices = []
    # ``_make_gamma_objective`` receives ``gamma_all`` (the concatenated
    # gamma vector only, not the full theta+gamma parameter vector), so its
    # per-class slices must be relative to gamma_all starting at zero.  Using
    # total_theta here made every non-optimised class slice empty for C >= 3.
    g_off = 0
    for _c in range(C - 1):
        Kc = per_class_K_mem[_c]
        gamma_slices.append((g_off, g_off + Kc + 1))
        g_off += (Kc + 1)
    gamma_runners = [
        _make_jitted_runner(_make_gamma_objective(_c, Z_mats_jnp, gamma_slices))
        for _c in range(C - 1)
    ]
    return theta_objectives, theta_runners, gamma_runners


# JAX compilation cache management for static_argnames=("spec",)
_spec_seen_lc = set()
_spec_cache_threshold_lc = 50

def _call_loglik_lc(params, data, spec, indivi: bool = False):
    """Wrapper that bounds JAX compilation cache growth from spec static arg."""
    sid = id(spec)
    if sid not in _spec_seen_lc:
        _spec_seen_lc.add(sid)
        if len(_spec_seen_lc) >= _spec_cache_threshold_lc:
            import jax
            import gc
            jax.clear_caches()
            gc.collect()
            _spec_seen_lc.clear()
    return mixed_model_loglik(params, data, spec, indivi=indivi)


# Bounded cache of compiled M-step runners for repeated EM starts on the
# same training data/specification (multistart experiments and model search).
# Runners are stateless LBFGS closures; the cache only avoids rebuilding and
# recompiling them for every start.  Keys include a CRC fingerprint of the
# training arrays so changed data never reuses stale runners.
_LC_MSTEP_RUNNER_CACHE = {}
_LC_MSTEP_RUNNER_CACHE_LIMIT = 8


def _get_mstep_runners_cached(
    C, class_data, class_base_specs, Z_mats_jnp, per_class_K_mem,
    total_theta, l2_penalty,
):
    try:
        import zlib

        def _data_fingerprint(d):
            parts = []
            for name in sorted(d):
                value = d[name]
                if not hasattr(value, "shape") or not hasattr(value, "dtype"):
                    continue
                try:
                    arr = np.ascontiguousarray(np.asarray(value))
                except Exception:
                    continue
                if arr.dtype.kind not in "biufc":
                    continue
                parts.append(
                    (
                        name,
                        tuple(arr.shape),
                        str(arr.dtype),
                        int(zlib.crc32(arr.view(np.uint8))),
                    )
                )
            return tuple(parts)

        key = (
            tuple(_data_fingerprint(d) for d in class_data),
            tuple(class_base_specs),
            tuple(per_class_K_mem),
            int(C),
            int(total_theta),
            float(l2_penalty),
        )
        hash(key)
    except Exception:
        key = None
    if key is not None and key in _LC_MSTEP_RUNNER_CACHE:
        return _LC_MSTEP_RUNNER_CACHE[key]
    runners = _build_mstep_runners(
        C, class_data, class_base_specs, Z_mats_jnp,
        per_class_K_mem, total_theta, l2_penalty,
    )
    if key is not None:
        if len(_LC_MSTEP_RUNNER_CACHE) >= _LC_MSTEP_RUNNER_CACHE_LIMIT:
            oldest = next(iter(_LC_MSTEP_RUNNER_CACHE))
            _LC_MSTEP_RUNNER_CACHE.pop(oldest, None)
        _LC_MSTEP_RUNNER_CACHE[key] = runners
    return runners


@partial(jax.jit, static_argnames=("spec", "indivi"))
def mixed_model_loglik(params, data, spec: ModelSpec, indivi: bool = False):

    # ── LATENT CLASS BRANCH ─────────────────────────────────────────
    if spec.latent_classes > 1:

        C         = spec.latent_classes
        K_mem     = spec.K_membership
        models    = spec.models  # tuple of per-class model strings
        base_spec_nolc = replace(spec, latent_classes=1)

        # Compute per-class param sizes (account for per-class variable sets)
        class_K_base = []
        class_offsets = []
        offset = 0
        for c in range(C):
            _spec_c = base_spec_nolc
            if spec.class_fixed_idx and c < len(spec.class_fixed_idx):
                cfix = spec.class_fixed_idx[c]
                if len(cfix) < spec.Kf:
                    _spec_c = replace(_spec_c, Kf=len(cfix))
            _kc = build_base_index(_spec_c, model=models[c])["total_params"]
            class_K_base.append(_kc)
            class_offsets.append(offset)
            offset += _kc
        total_theta = offset

        # Class-specific outcome parameters (jagged — NOT rectangular)
        theta_all = []  # list of jnp arrays with different lengths
        for c in range(C):
            kc = class_K_base[c]
            oc = class_offsets[c]
            theta_all.append(params[oc:oc + kc])

        # ── Per-class membership gamma and Z matrices ──────────────────
        cm_idx = getattr(spec, 'class_membership_idx', ())
        if not cm_idx or len(cm_idx) != C - 1 or K_mem == 0:
            # Fallback: all membership vars for all classes (backward compat)
            cm_idx = tuple(tuple(range(K_mem)) for _ in range(C - 1))
        N = data["y"].shape[0]

        gamma_list = []   # per-class gamma arrays (list of jnp 1-d arrays)
        g_offset = total_theta
        logits_cols = []
        for _c in range(C - 1):  # _c indexes non-reference classes (1...C-1)
            idx_tup = cm_idx[_c]
            Kc = len(idx_tup)
            gamma_c = params[g_offset : g_offset + Kc + 1]  # intercept + Kc membership vars
            gamma_list.append(gamma_c)
            # Build Z_c for this class transition
            if Kc > 0:
                Z_sub = panel_mean(data["Xmem"][:, :, list(idx_tup)],
                                   data.get("mask"))  # (N, Kc)
                Z_c = jnp.concatenate([jnp.ones((N, 1)), Z_sub], axis=1)      # (N, Kc+1)
            else:
                Z_c = jnp.ones((N, 1))  # intercept only
            logits_cols.append(Z_c @ gamma_c)   # (N,)
            g_offset += (Kc + 1)

        # Individual-specific log class probabilities
        logits_i = jnp.stack(logits_cols, axis=1)            # (N, C-1)
        logits_full = jnp.concatenate(
            [jnp.zeros((N, 1)), logits_i], axis=1
        )                                                     # (N, C)
        log_pi = jax.nn.log_softmax(logits_full, axis=1)     # (N, C)

        # Per-class individual log-likelihoods (each with its own model)
        ll_classes = []
        for c in range(C):
            base_spec_c = replace(base_spec_nolc, model=models[c])
            # ── Per-class data slicing ─────────────────────────────────
            _data_c = data
            _spec_c = base_spec_c
            cfix = spec.class_fixed_idx[c] if spec.class_fixed_idx and c < len(spec.class_fixed_idx) else None
            if cfix is not None and len(cfix) < data["Xf"].shape[2]:
                # Slice Xf to only this class's columns
                Xf_c = data["Xf"][:, :, list(cfix)]
                _data_c = dict(data)
                _data_c["Xf"] = Xf_c
                _spec_c = replace(base_spec_c, Kf=len(cfix),
                                  fixed_names=tuple(
                                      data.get("_fixed_names_all", ())[i]
                                      for i in cfix if hasattr(data, '_fixed_names_all')
                                  ) or tuple(f"f{i}" for i in range(len(cfix))))
            ll_c = _loglik_by_group_draw(theta_all[c], _data_c, _spec_c)
            ll_classes.append(ll_c + log_pi[:, c, None])

        # Class membership is a property of the site, the group draw of all
        # sites in the group, so classes are mixed within each group draw.
        # The classes share the draw u_j; each has its own mean and SD for it.
        ll = jsp.special.logsumexp(jnp.stack(ll_classes, axis=1), axis=1)
        return _site_marginal(ll) if indivi else -_total_loglik(ll, data, spec)

    ll = _loglik_by_group_draw(params, data, spec)
    return _site_marginal(ll) if indivi else -_total_loglik(ll, data, spec)


@partial(jax.jit, static_argnames=("spec",))
def _loglik_by_group_draw(params, data, spec):
    """``main_hpc._loglik_by_group_draw`` with this module's site likelihood."""
    return _hpc._loglik_by_group_draw(params, data, spec, _site_loglik)


def _site_loglik(eta, data, spec, blocks):
    """Log-likelihood of each site at every draw in ``eta``: (N, P, D) -> (N, D)."""
    y    = ensure_3d(data["y"])
    mask = ensure_3d(data["mask"])

    if spec.model == "poisson":
        mu       = jnp.exp(eta)
        ll_count = poisson_loglik(y, mu)

    elif spec.model == "nb":
        alpha    = blocks["alpha"]
        ll_count = nb2_loglik(y, eta, alpha)

    elif spec.model == "nb1":
        # Linear-variance negative binomial: Var = mu * (1 + alpha).  The
        # likelihood takes the mean rather than the linear predictor.
        ll_count = nb1_loglik(y, jnp.exp(eta), blocks["alpha"])

    elif spec.model == "lognormal":
        sigma    = blocks["sigma"]
        ll_count = lognormal_loglik(y, eta, sigma)
    elif spec.model == "gaussian":
        sigma    = blocks["sigma"]
        ll_count = gaussian_loglik(y, eta, sigma)
    elif spec.model == "tobit":
        # Left-censored at 0; eta is the linear predictor for the latent Y*
        sigma    = blocks["sigma"]
        ll_count = tobit_loglik(y, eta, sigma)
    else:
        raise ValueError(f"Unknown model: {spec.model}")

    if spec.zero_inflated:
        if spec.Kzi > 0:
            eta_zi = jnp.einsum(
                "npk,k->np", data["Xzi"], blocks["beta_zi"]
            )[..., None]
        else:
            eta_zi = jnp.zeros_like(eta[..., :1])

        pi_zi = jax.nn.sigmoid(eta_zi)
        mu = jnp.exp(eta)

        if spec.model == "poisson":
            f0 = jnp.exp(-mu)
        elif spec.model == "nb":
            f0 = jnp.exp(nb2_logpmf(
                jnp.zeros_like(y), eta, blocks["alpha"]
            ))
        elif spec.model == "nb1":
            f0 = jnp.exp(nb1_loglik(
                jnp.zeros_like(y), mu, blocks["alpha"]
            ))
        elif spec.model == "lognormal":
            f0 = jnp.zeros_like(mu)
        elif spec.model == "gaussian":
            sigma = jax.nn.softplus(blocks["sigma"])
            f0 = jnp.exp(-0.5 * jnp.log(2 * jnp.pi * sigma**2) - (eta**2) / (2 * sigma**2))
        else:
            raise ValueError(f"Unknown zero-inflated model: {spec.model}")

        zero_mask = (y == 0)
        ll_zero   = jnp.log(pi_zi + (1 - pi_zi) * f0 + 1e-12)
        ll_pos    = jnp.log(1 - pi_zi + 1e-12) + ll_count
        ll        = jnp.where(zero_mask, ll_zero, ll_pos)
    else:
        ll = ll_count

    # ── Variance regularisation ───────────────────────────────────────
    # Keep random-SD / dispersion scale params from collapsing to zero.
    vr = float(getattr(spec, "variance_reg", 0.0))
    if vr and vr > 0.0:
        floor = float(getattr(spec, "variance_floor", 1e-3))
        vpen = _variance_penalty(blocks, spec, floor, vr)
        n_elem = ll.size
        # spread the (scalar) penalty evenly across observations so the
        # total regularisation added to -LL equals vpen regardless of shape
        ll = ll - (vpen / n_elem)

    return jnp.sum(ll * mask, axis=1)


_hpc.mixed_model_loglik = mixed_model_loglik


# ═══════════════════════════════════════════════════════════════════════
# 7.  fit_em — EM algorithm aware of membership covariates
#
#     The original fit_em in main_hpc.py treated params[C*K_base:] as a
#     flat (C-1,) logits vector.  With membership variables the gamma
#     section has shape (C-1, K_mem+1) — one intercept + K_mem slopes
#     per class-pair.  This replacement:
#       • E-step: computes individual-specific log_pi via per-class Z_c @ gamma_c
#       • M-step (gamma): minimises the weighted MNL cross-entropy per class
#       • M-step (theta): unchanged (weighted outcome log-lik per class)
#     When K_mem=0 the behaviour is identical to the original.
# ═══════════════════════════════════════════════════════════════════════

def fit_em(init_params, data, spec: ModelSpec,
           max_iter=100, tol=1e-6, verbose=True, return_trace=False):
    """
    EM algorithm for latent-class mixed count models.

    Improvements over baseline:
    - Progressive M-step budget: LBFGS maxiter starts at 50 and grows to 300
      as EM converges.  Early iterations only need rough M-step solutions.
    - Temperature annealing on E-step posteriors: T > 1 in early iterations
      softens the posteriors and prevents premature class collapse.
    - LL-based convergence: tracked via the full joint likelihood, not the
      max parameter change, which is scale-dependent and easily fooled.
    - Best-params tracking: the params with the highest observed LL are
      returned, guarding against the last iterate being slightly worse.
    - Deferred collapse guard: collapse check is skipped for the first 3
      iterations so classes have time to separate before being penalised.
    - Pure-JAX gamma objective: numpy arrays inside the objective function
      break autodiff gradients; all operations now use jnp.
    - Per-class model support: each class can have its own distributional
      form (poisson, nb, etc.) via spec.class_models.
    """
    from jax.nn import log_softmax as _log_softmax

    assert spec.latent_classes > 1, "EM only needed for latent classes"

    C          = spec.latent_classes
    K_mem      = spec.K_membership
    models     = spec.models  # per-class model strings
    base_spec_nolc = replace(spec, latent_classes=1)
    # ── Per-class membership indices ───────────────────────────────────
    cm_idx = getattr(spec, 'class_membership_idx', ())
    if not cm_idx or len(cm_idx) != C - 1 or K_mem == 0:
        cm_idx = tuple(tuple(range(K_mem)) for _ in range(C - 1))
    per_class_K_mem = tuple(len(idx_tup) for idx_tup in cm_idx)
    gamma_total_size = sum(Kc + 1 for Kc in per_class_K_mem)  # per-class gamma sizes including intercept

    # Compute per-class param sizes and specs (account for per-class vars)
    class_K_base = []
    class_offsets = []
    class_base_specs = []
    class_param_index = []
    offset = 0
    for c in range(C):
        _spec_c = base_spec_nolc
        if spec.class_fixed_idx and c < len(spec.class_fixed_idx):
            cfix = spec.class_fixed_idx[c]
            if len(cfix) < spec.Kf:
                _spec_c = replace(_spec_c, Kf=len(cfix))
        _pindex_c = build_base_index(_spec_c, model=models[c])
        class_K_base.append(_pindex_c["total_params"])
        class_offsets.append(offset)
        class_base_specs.append(replace(_spec_c, model=models[c]))
        class_param_index.append(_pindex_c)
        offset += _pindex_c["total_params"]
    total_theta = offset

    params = np.array(init_params)
    N = int(data["y"].shape[0])

    # Per-class data: pre-slice Xf to each class's own fixed-effect columns
    # (matching class_base_specs[c].Kf) once, up front — every per-class
    # mixed_model_loglik call below must use this, not the unsliced `data`,
    # whenever class_fixed_idx has reduced that class's Kf below the global.
    class_data = []
    for c in range(C):
        cfix = spec.class_fixed_idx[c] if spec.class_fixed_idx and c < len(spec.class_fixed_idx) else None
        if cfix is not None and len(cfix) < data["Xf"].shape[2]:
            _dc = dict(data)
            _dc["Xf"] = data["Xf"][:, :, list(cfix)]
            class_data.append(_dc)
        else:
            class_data.append(data)

    # Build per-class Z matrices (one per non-reference class) — fixed for all iters
    Zmem = np.array(panel_mean(data["Xmem"], data.get("mask")))  # (N, K_mem)
    Z_mats = []   # list of (N, Kc+1) arrays, one per non-reference class
    for _c in range(C - 1):
        idx_tup = cm_idx[_c]
        Kc = len(idx_tup)
        if Kc > 0:
            Z_sub = Zmem[:, list(idx_tup)]  # (N, Kc)
            Z_c = np.concatenate([np.ones((N, 1)), Z_sub], axis=1)  # (N, Kc+1)
        else:
            Z_c = np.ones((N, 1))  # intercept only
        Z_mats.append(Z_c)
    # Pre-convert to JAX once (used inside gamma objective)
    Z_mats_jnp = tuple(jnp.array(Z_c) for Z_c in Z_mats)

    # Stable, once-compiled M-step runners (see _build_mstep_runners)
    theta_objectives, theta_runners, gamma_runners = _get_mstep_runners_cached(
        C, class_data, class_base_specs, Z_mats_jnp,
        per_class_K_mem, total_theta, spec.l2_penalty,
    )

    # Track best params seen across all iterations
    best_params = params.copy()
    try:
        best_ll = -float(mixed_model_loglik(jnp.array(params), data, spec))
    except Exception:
        best_ll = -np.inf

    prev_ll = best_ll
    prev_params = params.copy()
    # A per-class M-step LBFGS call has no bound on how far theta can move
    # and occasionally wanders to a numerically extreme point (e.g. an
    # overflowing linear predictor), producing a params update that is
    # drastically worse than the previous iterate. Since that divergent
    # update otherwise becomes the *next* iteration's warm start, it
    # propagates forward and derails several subsequent iterations --
    # visible as large spikes in the objective trace. DIVERGENCE_TOL bounds
    # how much the LL is allowed to drop in one iteration before that
    # iterate is discarded in favour of the last good one.
    DIVERGENCE_TOL = 50.0
    trace = []  # (iteration, T, m_iters, LL, delta_LL, class_shares)

    for iteration in range(max_iter):

        # ==============================================================
        # Temperature schedule for E-step
        # ==============================================================
        warmup_frac = min(1.0, iteration / max(1, max_iter * 0.4))
        T = max(1.0, 2.0 - warmup_frac)              # 2.0 → 1.0 over first 40%

        # ==============================================================
        # M-step budget (fixed: the jitted runners compile once per class,
        # so there is nothing to gain from a progressive budget)
        # ==============================================================
        m_iters = _LC_MSTEP_MAXITER

        # ==========================================================
        # E-STEP
        # ==========================================================
        # Extract per-class thetas (jagged)
        theta_all = []
        for c in range(C):
            oc = class_offsets[c]
            kc = class_K_base[c]
            theta_all.append(params[oc:oc + kc])

        # Extract per-class gamma arrays (jagged)
        gamma_list = []
        g_offset = total_theta
        for _c in range(C - 1):
            Kc = per_class_K_mem[_c]
            gamma_list.append(params[g_offset : g_offset + Kc + 1])
            g_offset += (Kc + 1)

        # Individual-specific log class probabilities (N, C)
        logits_cols = []
        for _c in range(C - 1):
            logits_cols.append(Z_mats[_c] @ gamma_list[_c])  # (N,)
        logits_i    = np.column_stack(logits_cols)            # (N, C-1)
        logits_full = np.concatenate(
            [np.zeros((N, 1)), logits_i], axis=1
        )                                                      # (N, C)
        log_pi = np.array(_log_softmax(jnp.array(logits_full), axis=1))

        # Posterior weights of class and group draw (N, C, D), tempered by T
        logL = jnp.stack([
            _loglik_by_group_draw(
                jnp.array(theta_all[c]), class_data[c], class_base_specs[c])
            for c in range(C)], axis=1)
        w_draw = _class_weights(logL + log_pi[:, :, None], data, spec, T)
        w = np.array(w_draw.sum(axis=2))                        # (N, C)

        # Collapse guard: deferred past iter 3 so classes can separate first.
        mean_w = w.mean(axis=0)                                 # (C,)
        _raw_prop = getattr(spec, 'min_class_proportion', 0.15)
        # Scale min_prop by C: with 5 classes ~0.03 floor, 2 classes ~0.15
        min_prop = max(0.02, _raw_prop / max(1, C * 0.5))

        # Class balance Dirichlet-prior penalty: adds pseudocounts to
        # prevent extreme class imbalance (e.g. 85%/15% split).
        # When mean_w[c] < min_prop, the penalty ramps up.
        # prior_weight = 0 when balanced; grows as classes shrink below threshold.
        below_thresh = np.maximum(0.0, min_prop - mean_w)
        prior_weight = float(np.sum(below_thresh) * max(5.0, C * 2.0))

        _collapse_cutoff = max(0.005, 0.02 / C)
        if iteration >= 3 and np.any(mean_w < _collapse_cutoff):
            if verbose:
                print(f"  [EM] class collapse at iter {iteration} "
                      f"(min mean weight {mean_w.min():.4f} < {_collapse_cutoff:.4f}) — stopping early")
            break

        # ==========================================================
        # M-STEP
        # ==========================================================

        # Update class-specific outcome parameters (progressive LBFGS budget)
        theta_new = []
        for c in range(C):
            wc = w_draw[:, c]
            result = theta_runners[c](jnp.asarray(theta_all[c]), wc)
            theta_c_mle = jnp.array(result.params)
            if spec.parte_shrinkage_in_loop:
                def weighted_objective(theta_c, _wc=wc, _obj=theta_objectives[c]):
                    return _obj(theta_c, _wc)

                theta_c_mle = _parte_shrink_theta(
                    theta_c_mle, weighted_objective,
                    class_param_index[c], spec.parte_variant
                )
            theta_new.append(np.array(theta_c_mle))

        theta_new_flat = np.concatenate(theta_new)

        # ── Update each per-class gamma independently ───────────────────
        _w_jnp = jnp.asarray(w)
        gamma_all = np.concatenate(gamma_list)
        gamma_new_parts = []
        for _c in range(C - 1):
            result_gamma_c = gamma_runners[_c](
                jnp.asarray(gamma_list[_c]),
                _w_jnp,
                jnp.asarray(gamma_all),
                jnp.asarray(prior_weight),
            )
            gamma_c_new = np.asarray(result_gamma_c.params)
            gamma_list[_c] = gamma_c_new  # update for next class's optimisation
            gamma_all = np.concatenate(gamma_list)
            gamma_new_parts.append(gamma_c_new)

        gamma_new = np.concatenate(gamma_new_parts)

        params = np.concatenate([theta_new_flat, gamma_new])

        # ==========================================================
        # LL-based convergence + best-params tracking
        # ==========================================================

        try:
            current_ll = -float(mixed_model_loglik(jnp.array(params), data, spec))
        except Exception:
            current_ll = -np.inf

        if np.isfinite(current_ll) and current_ll > best_ll:
            best_ll     = current_ll
            best_params = params.copy()

        # Divergence guard: discard this iteration's update if it is
        # non-finite or drops the LL by more than DIVERGENCE_TOL, reverting
        # to the last good iterate instead of carrying a diverged M-step
        # forward as the next E-step's warm start (see note above the loop).
        if not np.isfinite(current_ll) or current_ll < prev_ll - DIVERGENCE_TOL:
            params = prev_params.copy()
            current_ll = prev_ll
        else:
            prev_params = params.copy()

        ll_delta = abs(current_ll - prev_ll) if np.isfinite(current_ll) else np.inf
        prev_ll  = current_ll

        class_shares_tuple = tuple(float(mw) for mw in mean_w)
        if trace is not None:
            trace.append((iteration, float(T), m_iters, current_ll,
                          ll_delta, class_shares_tuple))

        if verbose:
            print(f"EM iter {iteration:3d} | T={T:.2f} | M-iters={m_iters:3d} | "
                  f"LL = {current_ll:.4f} | delta_LL = {ll_delta:.2e} | "
                  f"class_shares={' '.join(f'{mw:.2f}' for mw in mean_w)}")

        if iteration >= 3 and ll_delta < tol:
            if verbose:
                print(f"  [EM] converged at iter {iteration}  "
                      f"(delta_LL={ll_delta:.2e} < tol={tol:.0e})")
            break

    # Return best params seen (guards against last iterate being slightly worse)
    if return_trace:
        return best_params, trace
    return best_params


_hpc.fit_em = fit_em          # keep original accessible as fit_em


# ═══════════════════════════════════════════════════════════════════════
# 7a-sq. fit_em_squarem
#
#   Drop-in replacement for fit_em that applies the Squared Extrapolation
#   Method (SQUAREM) of Varadhan & Roland (2008) to accelerate convergence.
#
#   Algorithm (outer loop):
#     1. Î¸₁ = F(Î¸)      — one full E+M step
#     2. Î¸₂ = F(Î¸₁)     — second full E+M step
#     3. r = Î¸₁ − Î¸,  v = Î¸₂ − 2Î¸₁ + Î¸
#     4. Î± = min(−‖r‖/‖v‖, −1)      (step length ≤ −1)
#     5. Î¸_prop = Î¸ − 2Î±·r + Î±²·v   (extrapolation)
#     6. Step-halve Î± toward −1 until LL(Î¸_prop) ≥ LL at step 1
#        or fall back to Î¸₂ if no gain.
#
#   All parameters (theta + gamma) are unconstrained reals so no projection
#   is needed after the extrapolation.
# ═══════════════════════════════════════════════════════════════════════

def fit_em_squarem(init_params, data, spec: ModelSpec,
                   max_iter=100, tol=1e-6, verbose=True, return_trace=False):
    """SQUAREM-accelerated EM for latent-class mixed count models.

    Each outer iteration executes exactly two full E+M steps (identical to
    the inner body of ``fit_em``) and then proposes a squared extrapolation.
    Convergence is reached in far fewer total E+M calls than standard EM for
    well-separated classes.

    Parameters
    ----------
    init_params, data, spec, max_iter, tol, verbose, return_trace
        Same semantics as :func:`fit_em`.

    Returns
    -------
    best_params : np.ndarray
        Parameter vector with the highest observed log-likelihood.
    trace : list of tuples, optional
        ``(outer_iter, em_calls, alpha, loglik, delta_ll, class_shares)``
        returned only when ``return_trace=True``.
    """
    from jax.nn import log_softmax as _log_softmax

    assert spec.latent_classes > 1, "SQUAREM-EM only needed for latent classes"

    C          = spec.latent_classes
    K_mem      = spec.K_membership
    models     = spec.models
    base_spec_nolc = replace(spec, latent_classes=1)
    # ── Per-class membership indices ───────────────────────────────────
    cm_idx = getattr(spec, 'class_membership_idx', ())
    if not cm_idx or len(cm_idx) != C - 1 or K_mem == 0:
        cm_idx = tuple(tuple(range(K_mem)) for _ in range(C - 1))
    per_class_K_mem = tuple(len(idx_tup) for idx_tup in cm_idx)
    gamma_total_size = sum(Kc + 1 for Kc in per_class_K_mem)

    class_K_base = []
    class_offsets = []
    class_base_specs = []
    class_param_index = []
    offset = 0
    for c in range(C):
        _spec_c = base_spec_nolc
        if spec.class_fixed_idx and c < len(spec.class_fixed_idx):
            cfix = spec.class_fixed_idx[c]
            if len(cfix) < spec.Kf:
                _spec_c = replace(_spec_c, Kf=len(cfix))
        _pindex_c = build_base_index(_spec_c, model=models[c])
        class_K_base.append(_pindex_c["total_params"])
        class_offsets.append(offset)
        class_base_specs.append(replace(_spec_c, model=models[c]))
        class_param_index.append(_pindex_c)
        offset += _pindex_c["total_params"]
    total_theta = offset

    params = np.array(init_params)
    N = int(data["y"].shape[0])

    # Per-class data: pre-slice Xf to each class's own fixed-effect columns
    # (matching class_base_specs[c].Kf) once, up front — every per-class
    # mixed_model_loglik call below must use this, not the unsliced `data`,
    # whenever class_fixed_idx has reduced that class's Kf below the global.
    class_data = []
    for c in range(C):
        cfix = spec.class_fixed_idx[c] if spec.class_fixed_idx and c < len(spec.class_fixed_idx) else None
        if cfix is not None and len(cfix) < data["Xf"].shape[2]:
            _dc = dict(data)
            _dc["Xf"] = data["Xf"][:, :, list(cfix)]
            class_data.append(_dc)
        else:
            class_data.append(data)

    # Build per-class Z matrices (fixed for all SQUAREM iters)
    Zmem = np.array(panel_mean(data["Xmem"], data.get("mask")))
    Z_mats = []
    for _c in range(C - 1):
        idx_tup = cm_idx[_c]
        Kc = len(idx_tup)
        if Kc > 0:
            Z_sub = Zmem[:, list(idx_tup)]
            Z_c = np.concatenate([np.ones((N, 1)), Z_sub], axis=1)
        else:
            Z_c = np.ones((N, 1))
        Z_mats.append(Z_c)
    Z_mats_jnp = tuple(jnp.array(Z_c) for Z_c in Z_mats)

    # ── Quick marginal loglik (no M-step) for step-halving checks ──────
    # Stable, once-compiled M-step runners (see _build_mstep_runners)
    theta_objectives, theta_runners, gamma_runners = _get_mstep_runners_cached(
        C, class_data, class_base_specs, Z_mats_jnp,
        per_class_K_mem, total_theta, spec.l2_penalty,
    )

    def _eval_loglik(p):
        try:
            return -float(mixed_model_loglik(jnp.array(p), data, spec))
        except Exception:
            return -np.inf

    best_params = params.copy()
    try:
        best_ll = _eval_loglik(params)
    except Exception:
        best_ll = -np.inf

    prev_ll = best_ll
    trace   = []
    em_calls = 0

    # ── Single E+M step (mirrors the body of fit_em's inner loop) ────────
    def _one_em_step(p, T=1.0):
        theta_all = []
        for c in range(C):
            oc = class_offsets[c]; kc = class_K_base[c]
            theta_all.append(p[oc:oc + kc])
        # Extract per-class gamma
        gamma_list = []
        g_off = total_theta
        for _c in range(C - 1):
            Kc = per_class_K_mem[_c]
            gamma_list.append(p[g_off : g_off + Kc + 1])
            g_off += (Kc + 1)

        # Per-class logits
        logits_cols = []
        for _c in range(C - 1):
            logits_cols.append(Z_mats[_c] @ gamma_list[_c])
        logits_i    = np.column_stack(logits_cols)
        logits_full = np.concatenate([np.zeros((N, 1)), logits_i], axis=1)
        log_pi = np.array(_log_softmax(jnp.array(logits_full), axis=1))

        logL = jnp.stack([
            _loglik_by_group_draw(
                jnp.array(theta_all[c]), class_data[c], class_base_specs[c])
            for c in range(C)], axis=1)
        w_draw = _class_weights(logL + log_pi[:, :, None], data, spec, T)
        w = np.array(w_draw.sum(axis=2))
        mean_w = w.mean(axis=0)

        # M-step: outcome params
        theta_new = []
        for c in range(C):
            wc = w_draw[:, c]
            result = theta_runners[c](jnp.asarray(theta_all[c]), wc)
            theta_c_mle = jnp.array(result.params)
            if spec.parte_shrinkage_in_loop:
                def weighted_objective(theta_c, _wc=wc, _obj=theta_objectives[c]):
                    return _obj(theta_c, _wc)

                theta_c_mle = _parte_shrink_theta(
                    theta_c_mle, weighted_objective,
                    class_param_index[c], spec.parte_variant
                )
            theta_new.append(np.array(theta_c_mle))

        # M-step: per-class gamma (optimise each class independently)
        _raw_prop = getattr(spec, 'min_class_proportion', 0.15)
        min_prop = max(0.02, _raw_prop / max(1, C * 0.5))
        below_thresh = np.maximum(0.0, min_prop - mean_w)
        prior_weight = float(np.sum(below_thresh) * max(5.0, C * 2.0))
        _w_jnp = jnp.asarray(w)

        gamma_new_parts = []
        _glist = [np.copy(x) for x in gamma_list]  # mutable copy for sequential updates
        gamma_all = np.concatenate(_glist)
        for _c in range(C - 1):
            result_gamma_c = gamma_runners[_c](
                jnp.asarray(_glist[_c]),
                _w_jnp,
                jnp.asarray(gamma_all),
                jnp.asarray(prior_weight),
            )
            gc_new = np.asarray(result_gamma_c.params)
            _glist[_c] = gc_new
            gamma_all = np.concatenate(_glist)
            gamma_new_parts.append(gc_new)
        gamma_new = np.concatenate(gamma_new_parts)

        new_p = np.concatenate([np.concatenate(theta_new), gamma_new])
        return new_p, mean_w

    for outer_iter in range(max_iter):
        warmup_frac = min(1.0, outer_iter / max(1, max_iter * 0.4))
        T      = max(1.0, 2.0 - warmup_frac)

        # Two full E+M steps
        params1, mean_w1 = _one_em_step(params,  T=T)
        em_calls += 1
        params2, mean_w2 = _one_em_step(params1, T=T)
        em_calls += 1

        # Collapse guard (after warmup) — threshold relaxes with more classes
        _collapse_cutoff = max(0.005, 0.02 / C)
        if outer_iter >= 3 and np.any(mean_w2 < _collapse_cutoff):
            if verbose:
                print(f"  [SQUAREM] class collapse at outer_iter {outer_iter} "
                      f"(min mean weight {mean_w2.min():.4f} < {_collapse_cutoff:.4f}) — stopping early")
            params = params2
            break

        r = params1 - params
        v = params2 - 2.0 * params1 + params
        norm_v = np.linalg.norm(v)

        if norm_v < 1e-14:
            params   = params2
            ll_cand  = _eval_loglik(params2)
            used_alpha = -1.0
        else:
            alpha  = min(-np.linalg.norm(r) / norm_v, -1.0)
            ll1    = _eval_loglik(params1)

            accepted  = False
            ll_cand   = _eval_loglik(params2)
            used_alpha = -1.0
            p_acc      = params2

            for _ in range(10):
                p_prop = params - 2.0 * alpha * r + alpha ** 2 * v
                ll_prop = _eval_loglik(p_prop)
                if np.isfinite(ll_prop) and ll_prop >= ll1:
                    p_acc      = p_prop
                    ll_cand    = ll_prop
                    used_alpha = alpha
                    accepted   = True
                    break
                alpha = (alpha + (-1.0)) / 2.0  # halve toward Î± = −1

            params = p_acc

        current_ll = _eval_loglik(params)
        if np.isfinite(current_ll) and current_ll > best_ll:
            best_ll     = current_ll
            best_params = params.copy()

        ll_delta = abs(current_ll - prev_ll) if np.isfinite(current_ll) else np.inf
        prev_ll  = current_ll

        class_shares = tuple(float(mw) for mw in mean_w2)
        if return_trace:
            trace.append((outer_iter, em_calls, float(used_alpha), current_ll,
                          ll_delta, class_shares))

        if verbose:
            print(f"SQUAREM iter {outer_iter:3d} | em_calls={em_calls:4d} | "
                  f"Î±={used_alpha:.3f} | LL={current_ll:.4f} | "
                  f"delta_LL={ll_delta:.2e} | "
                  f"shares={' '.join(f'{mw:.2f}' for mw in mean_w2)}")

        if outer_iter >= 3 and ll_delta < tol:
            if verbose:
                print(f"  [SQUAREM] converged at outer_iter {outer_iter}  "
                      f"(delta_LL={ll_delta:.2e} < tol={tol:.0e}, em_calls={em_calls})")
            break

    if return_trace:
        return best_params, trace
    return best_params


# Make SQUAREM the default EM for all callers (experiment_package, etc.)
# The original standard EM remains available as fit_em for direct use.
_hpc.fit_em = fit_em_squarem


# ---------------------------------------------------------------------------
# 7a-ms. Opt-in multi-start EM orchestration and diagnostics (PR A)
# ---------------------------------------------------------------------------

class _EMStartHandled(Exception):
    """Internal sentinel: a start failure receipt has already been populated."""


def _em_package_version() -> str:
    try:
        from ._version import __version__ as _version
    except ImportError:
        try:
            from _version import __version__ as _version
        except Exception:
            _version = "unknown"
    return str(_version)


def _em_jsonable(value):
    """Convert receipts to strict-JSON-compatible values (no NaN/Inf)."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _em_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_em_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return _em_jsonable(value.tolist())
    return str(value)


def _normalise_em_starts(starts):
    if starts is None:
        raise ValueError("starts must be a non-empty sequence of (seed, init_params, strategy) records")
    try:
        items = list(starts)
    except TypeError as exc:
        raise TypeError("starts must be an iterable of start records") from exc
    if not items:
        raise ValueError("starts must contain at least one start record")
    records = []
    for index, item in enumerate(items):
        if isinstance(item, dict):
            if "init_params" in item:
                init_params = item["init_params"]
            elif "initial_params" in item:
                init_params = item["initial_params"]
            elif "params" in item:
                init_params = item["params"]
            else:
                raise ValueError(f"start record {index} is missing init_params")
            seed = item.get("seed", index)
            strategy = str(item.get("strategy", "explicit"))
            start_id = str(item.get("start_id", f"start_{index:02d}"))
        else:
            try:
                seed, init_params, strategy = item
            except Exception as exc:
                raise ValueError(
                    f"start record {index} must be (seed, init_params, strategy)"
                ) from exc
            strategy = str(strategy)
            start_id = f"start_{index:02d}"
        records.append(
            {
                "start_id": start_id,
                "seed": _em_jsonable(seed),
                "strategy": strategy,
                "init_params": init_params,
            }
        )
    return records


def generate_em_starts(
    init_params,
    seeds,
    *,
    strategy="perturbed_initialisation",
    scale=0.05,
):
    """Generate reproducible explicit starts for :func:`fit_em_multistart`.

    Each seed owns an independent ``numpy.random.Generator``; only the
    initialisation differs between starts.  The return value is a list of
    ``(seed, init_params, strategy)`` tuples accepted by
    :func:`fit_em_multistart`.
    """
    base = np.asarray(init_params, dtype=float).reshape(-1)
    scale_f = float(scale)
    if not np.isfinite(scale_f) or scale_f < 0:
        raise ValueError("scale must be a finite nonnegative number")
    records = []
    for seed in seeds:
        seed_i = int(seed)
        rng = np.random.default_rng(seed_i)
        proposal = base + rng.normal(0.0, scale_f, size=base.shape)
        records.append((seed, proposal, str(strategy)))
    return records


def fit_em_multistart(
    data,
    spec: ModelSpec,
    starts,
    *,
    max_iter=100,
    tol=1e-6,
    min_effective_share=None,
    selection="training_loglik",
    return_diagnostics=True,
    selection_policy="best_valid",
    gradient_fn=None,
    gradient_tol=1e-3,
):
    """Run independent latent-class EM starts and select on training likelihood.

    Parameters
    ----------
    data, spec
        The same training ``data`` and latent-class ``spec`` passed to every
        start.  The existing :func:`fit_em` remains the per-start EM engine and
        is not modified.
    starts
        Sequence of explicit ``(seed, init_params, strategy)`` records (or
        mappings with the same fields).  Use :func:`generate_em_starts` to
        build reproducible starts.
    max_iter, tol
        Identical EM iteration budget and convergence tolerance for every
        start.
    min_effective_share
        Diagnostic threshold for near-empty classes.  It is observational
        only and never clips responsibilities or parameters.
    selection
        Only ``"training_loglik"`` is supported.  Candidate selection evaluates
        the unpenalised training log-likelihood; held-out outcomes are never
        accepted or accessed.
    return_diagnostics
        When True (default), return a dictionary containing the selected
        parameters, diagnostics and per-start receipts.  When False, return
        only the selected parameter vector.
    selection_policy
        ``"best_valid"`` (default) selects the highest finite unchanged
        training likelihood among admissible starts; ``"converged_only"``
        restricts selection to starts with ``termination_reason ==
        "CONVERGED"``.  Both the best numerically valid and best converged
        winners are always recorded, so a higher-likelihood MAX_ITER result is
        never silently treated as equivalent to a converged result.
    gradient_fn, gradient_tol
        Optional callable ``gradient_fn(params, data, spec) -> array``.  When
        omitted the receipt records ``gradient_status="NOT_MEASURED"`` rather
        than pretending stationarity was checked.
    """
    if selection != "training_loglik":
        raise ValueError(
            "selection must be 'training_loglik'; held-out/predictive "
            "selection is outside PR A"
        )
    if selection_policy not in {"best_valid", "converged_only"}:
        raise ValueError(
            "selection_policy must be 'best_valid' or 'converged_only'"
        )
    threshold = 0.05 if min_effective_share is None else float(min_effective_share)
    threshold_diag = class_responsibility_diagnostics(
        np.full((2, 2), 0.5, dtype=float), min_effective_share=threshold
    )
    del threshold_diag  # validates threshold without mutating responsibilities
    max_iter_i = int(max_iter)
    tol_f = float(tol)
    if max_iter_i < 1:
        raise ValueError("max_iter must be a positive integer")
    if not np.isfinite(tol_f) or tol_f < 0:
        raise ValueError("tol must be a finite nonnegative number")

    records = _normalise_em_starts(starts)
    try:
        expected_params = int(build_param_index(spec)["total_params"])
    except Exception:
        expected_params = None

    spec_dict = serialise_model_spec(spec)
    spec_hash = model_spec_sha256(spec)
    package_version = _em_package_version()
    attempts = []
    selected_params_by_id = {}
    seen_init_hashes = {}

    def _evaluate_loglik(params_array):
        try:
            value = -float(mixed_model_loglik(jnp.array(params_array), data, spec))
        except Exception:
            return None
        return float(value) if np.isfinite(value) else None

    for record in records:
        start_id = record["start_id"]
        seed = record["seed"]
        strategy = record["strategy"]
        started = __import__("time").perf_counter()
        receipt = {
            "start_id": start_id,
            "seed": seed,
            "strategy": strategy,
            "initial_parameters_sha256": None,
            "final_parameters_sha256": None,
            "initial_loglik": None,
            "training_loglik": None,
            "objective_start": None,
            "objective_end": None,
            "objective_monotonic": None,
            "iterations": 0,
            "termination_reason": "EXCEPTION",
            "max_iter": max_iter_i,
            "tol": tol_f,
            "max_iter_hit": False,
            "final_delta_ll": None,
            "convergence_criterion_met": False,
            "converged": False,
            "gradient_status": "NOT_MEASURED",
            "stationarity_status": "NOT_MEASURED",
            "gradient_max_abs": None,
            "gradient_tol": float(gradient_tol),
            "stationary": None,
            "parameter_finite": False,
            "initial_parameters_finite": False,
            "posterior_valid": False,
            "effective_class_sizes": [],
            "effective_class_shares": [],
            "effective_class_count": None,
            "minimum_class_share": None,
            "collapse_warning": False,
            "numerical_failure": False,
            "effective_counts": [],
            "effective_shares": [],
            "hard_counts": [],
            "prior_probability_min": None,
            "prior_probability_max": None,
            "min_effective_share": threshold,
            "collapsed_classes": [],
            "near_empty_classes": [],
            "has_collapse": False,
            "has_class_collapse": False,
            "admissible": False,
            "selected": False,
            "selected_best_valid": False,
            "selected_best_converged": False,
            "rejection_reason": None,
            "error": None,
            "elapsed_seconds": None,
            "package_version": package_version,
            "model_spec": spec_dict,
            "spec_fingerprint": spec_hash,
            "selection_data": "training_only",
        }

        try:
            raw_init = record["init_params"]
            try:
                init_array = np.asarray(raw_init, dtype=float).reshape(-1)
            except Exception as exc:
                raise TypeError(f"init_params could not be converted to float: {exc}") from exc
            init_hash = initial_parameters_sha256(init_array)
            receipt["initial_parameters_sha256"] = init_hash
            if init_hash in seen_init_hashes:
                receipt["duplicate_initial_parameters"] = True
                receipt["duplicate_of_start_id"] = seen_init_hashes[init_hash]
            else:
                receipt["duplicate_initial_parameters"] = False
                receipt["duplicate_of_start_id"] = None
                seen_init_hashes[init_hash] = start_id
            init_finite = bool(init_array.size > 0 and np.isfinite(init_array).all())
            receipt["initial_parameters_finite"] = init_finite
            if not init_finite:
                receipt["termination_reason"] = "NUMERICAL_FAILURE"
                receipt["error"] = "non-finite initial parameters"
                receipt["rejection_reason"] = "numerical failure: non-finite initial parameters"
                raise _EMStartHandled()
            if expected_params is not None and init_array.size != expected_params:
                receipt["termination_reason"] = "EXCEPTION"
                receipt["error"] = (
                    f"initial parameter length {init_array.size} does not match "
                    f"model parameter count {expected_params}"
                )
                receipt["rejection_reason"] = receipt["error"]
                raise _EMStartHandled()

            init_ll = _evaluate_loglik(init_array)
            receipt["initial_loglik"] = init_ll
            receipt["objective_start"] = init_ll

            try:
                em_output = fit_em(
                    init_array.copy(),
                    data,
                    spec,
                    max_iter=max_iter_i,
                    tol=tol_f,
                    verbose=False,
                    return_trace=True,
                )
            except Exception as exc:
                receipt["termination_reason"] = "EXCEPTION"
                receipt["error"] = f"{type(exc).__name__}: {exc}"
                receipt["rejection_reason"] = f"exception: {receipt['error']}"
                raise _EMStartHandled()

            if isinstance(em_output, tuple) and len(em_output) == 2:
                final_params_raw, trace = em_output
            else:
                final_params_raw, trace = em_output, []
            if hasattr(final_params_raw, "params"):
                final_params_raw = final_params_raw.params
            try:
                final_params = np.asarray(final_params_raw, dtype=float).reshape(-1)
            except Exception as exc:
                receipt["termination_reason"] = "NUMERICAL_FAILURE"
                receipt["error"] = f"fit_em returned non-numeric parameters: {exc}"
                receipt["rejection_reason"] = receipt["error"]
                raise _EMStartHandled()

            receipt["iterations"] = int(len(trace)) if trace is not None else 0
            receipt["final_parameters_sha256"] = initial_parameters_sha256(final_params)
            params_finite = bool(
                final_params.size > 0 and np.isfinite(final_params).all()
            )
            receipt["parameter_finite"] = params_finite
            if params_finite:
                selected_params_by_id[start_id] = final_params.copy()

            training_ll = None
            if params_finite and (
                expected_params is None or final_params.size == expected_params
            ):
                training_ll = _evaluate_loglik(final_params)
            receipt["training_loglik"] = training_ll
            receipt["objective_end"] = training_ll

            if not params_finite:
                receipt["termination_reason"] = "NUMERICAL_FAILURE"
                receipt["error"] = "non-finite parameters returned by fit_em"
                receipt["rejection_reason"] = (
                    "numerical failure: non-finite parameters returned by fit_em"
                )
                raise _EMStartHandled()
            if training_ll is None:
                receipt["termination_reason"] = "NUMERICAL_FAILURE"
                receipt["error"] = "training log-likelihood is non-finite or unavailable"
                receipt["rejection_reason"] = receipt["error"]
                raise _EMStartHandled()

            gradient = None
            if gradient_fn is not None:
                try:
                    gradient = gradient_fn(final_params, data, spec)
                except Exception as exc:
                    receipt["gradient_error"] = f"{type(exc).__name__}: {exc}"
                    gradient = None
            classification = classify_em_termination(
                trace,
                max_iter=max_iter_i,
                tol=tol_f,
                params=final_params,
                training_loglik=training_ll,
                gradient=gradient,
                gradient_tol=gradient_tol,
            )
            receipt.update(classification)
            receipt["parameter_finite"] = bool(classification.get("params_finite", True))
            receipt["objective_monotonic"] = classification.get("objective_monotonic")
            if receipt["objective_start"] is None:
                receipt["objective_start"] = classification.get("trace_loglik_start")
            receipt["trace_loglik_start"] = classification.get("trace_loglik_start")
            receipt["trace_loglik_end"] = classification.get("trace_loglik_end")

            # Observational class diagnostics.  Failure to compute posterior
            # diagnostics is recorded but does not silently alter the
            # optimisation objective or parameters.
            try:
                posterior, log_pi, _logL = compute_lc_posteriors(
                    final_params, data, spec
                )
                responsibility = class_responsibility_diagnostics(
                    posterior, min_effective_share=threshold
                )
                prior_prob = np.exp(np.asarray(log_pi, dtype=float))
                if not np.isfinite(prior_prob).all():
                    raise ValueError("prior class probabilities are non-finite")
                receipt.update(
                    {
                        "posterior_valid": True,
                        "effective_class_sizes": responsibility["effective_class_sizes"],
                        "effective_class_shares": responsibility["effective_class_shares"],
                        "effective_counts": responsibility["effective_counts"],
                        "effective_shares": responsibility["effective_shares"],
                        "hard_counts": responsibility["hard_counts"],
                        "prior_probability_min": float(np.min(prior_prob)),
                        "prior_probability_max": float(np.max(prior_prob)),
                        "min_effective_share": threshold,
                        "collapsed_classes": responsibility["collapsed_classes"],
                        "near_empty_classes": responsibility["near_empty_classes"],
                        "has_collapse": responsibility["has_collapse"],
                        "has_class_collapse": responsibility["has_class_collapse"],
                        "collapse_warning": responsibility["has_collapse"],
                        "effective_class_count": int(
                            sum(
                                float(share) >= threshold
                                for share in responsibility["effective_class_shares"]
                            )
                        ),
                        "minimum_class_share": float(
                            min(responsibility["effective_class_shares"])
                        ),
                    }
                )
            except Exception as exc:
                receipt["posterior_valid"] = False
                receipt["class_diagnostics_error"] = f"{type(exc).__name__}: {exc}"

            if classification["termination_reason"] in {"NUMERICAL_FAILURE", "EXCEPTION"}:
                receipt["admissible"] = False
                receipt["rejection_reason"] = (
                    receipt.get("error")
                    or f"termination reason {classification['termination_reason']}"
                )
            else:
                receipt["admissible"] = True
                receipt["rejection_reason"] = None

        except _EMStartHandled:
            pass
        except Exception as exc:
            receipt["termination_reason"] = "EXCEPTION"
            receipt["error"] = f"{type(exc).__name__}: {exc}"
            receipt["rejection_reason"] = f"exception: {receipt['error']}"
            receipt["admissible"] = False
        finally:
            receipt["elapsed_seconds"] = float(
                __import__("time").perf_counter() - started
            )
            receipt["numerical_failure"] = bool(
                receipt.get("termination_reason") in {"NUMERICAL_FAILURE", "EXCEPTION"}
                or receipt.get("parameter_finite") is False
            )
            receipt = _em_jsonable(receipt)
            attempts.append(receipt)

    def _winner_sort_key(receipt):
        return (
            -float(receipt["training_loglik"]),
            str(receipt.get("initial_parameters_sha256") or ""),
            str(receipt.get("strategy") or ""),
            str(receipt.get("seed")),
            str(receipt.get("start_id")),
        )

    admissible = [
        a
        for a in attempts
        if a.get("admissible") is True
        and a.get("training_loglik") is not None
        and np.isfinite(float(a["training_loglik"]))
    ]
    best_valid_receipt = (
        sorted(admissible, key=_winner_sort_key)[0] if admissible else None
    )
    converged_candidates = [
        a
        for a in admissible
        if a.get("termination_reason") == "CONVERGED"
    ]
    best_converged_receipt = (
        sorted(converged_candidates, key=_winner_sort_key)[0]
        if converged_candidates
        else None
    )
    if selection_policy == "best_valid":
        selected_receipt = best_valid_receipt
    else:
        selected_receipt = best_converged_receipt

    if selected_receipt is not None:
        for attempt in attempts:
            attempt["selected"] = attempt is selected_receipt
            attempt["selected_best_valid"] = attempt is best_valid_receipt
            attempt["selected_best_converged"] = (
                attempt is best_converged_receipt
            )
            if attempt is selected_receipt:
                attempt["rejection_reason"] = None
            elif attempt.get("admissible") is True:
                if attempt is best_valid_receipt or attempt is best_converged_receipt:
                    attempt["rejection_reason"] = (
                        "not_selected: selection_policy="
                        f"{selection_policy} selected {selected_receipt['start_id']}"
                    )
                elif float(attempt["training_loglik"]) < float(
                    selected_receipt["training_loglik"]
                ):
                    attempt["rejection_reason"] = (
                        "not_selected: lower training_loglik than selected start"
                    )
                else:
                    attempt["rejection_reason"] = (
                        "not_selected: deterministic tie-break"
                    )
    else:
        for attempt in attempts:
            if not attempt.get("rejection_reason"):
                if attempt.get("termination_reason") == "MAX_ITER" and selection_policy == "converged_only":
                    attempt["rejection_reason"] = (
                        "not_selected: no admissible converged start "
                        "(MAX_ITER excluded by selection_policy)"
                    )
                else:
                    attempt["rejection_reason"] = "inadmissible final state"

    selected_index = (
        attempts.index(selected_receipt) if selected_receipt is not None else None
    )
    selected_params = None
    if selected_receipt is not None:
        selected_params = selected_params_by_id.get(selected_receipt["start_id"])

    n_attempts = max(1, len(attempts))
    convergence_rate = sum(
        1 for a in attempts if a.get("termination_reason") == "CONVERGED"
    ) / n_attempts
    max_iter_rate = sum(
        1 for a in attempts if a.get("termination_reason") == "MAX_ITER"
    ) / n_attempts
    failure_rate = sum(
        1
        for a in attempts
        if a.get("termination_reason") in {"NUMERICAL_FAILURE", "EXCEPTION"}
    ) / n_attempts
    class_collapse_rate = sum(
        1 for a in attempts if a.get("has_class_collapse") is True
    ) / n_attempts
    finite_lls = [
        float(a["training_loglik"])
        for a in attempts
        if a.get("training_loglik") is not None
    ]
    total_runtime = sum(
        float(a.get("elapsed_seconds") or 0.0) for a in attempts
    )

    diagnostics = {
        "schema": "em_multistart_diagnostics_v1",
        "package_version": package_version,
        "model_spec": spec_dict,
        "spec_fingerprint": spec_hash,
        "selection": selection,
        "selection_policy": selection_policy,
        "selection_objective": "unpenalized_training_loglik",
        "selection_data": "training_only",
        "max_iter": max_iter_i,
        "tol": tol_f,
        "min_effective_share": threshold,
        "starts_requested": int(len(records)),
        "starts_attempted": int(len(attempts)),
        "starts_admissible": int(len(admissible)),
        "selected_start_id": (
            selected_receipt["start_id"] if selected_receipt is not None else None
        ),
        "selected_start_index": selected_index,
        "selected_termination_reason": (
            selected_receipt.get("termination_reason")
            if selected_receipt is not None
            else None
        ),
        "best_valid_start_id": (
            best_valid_receipt["start_id"]
            if best_valid_receipt is not None
            else None
        ),
        "best_valid_training_loglik": (
            best_valid_receipt.get("training_loglik")
            if best_valid_receipt is not None
            else None
        ),
        "best_valid_termination_reason": (
            best_valid_receipt.get("termination_reason")
            if best_valid_receipt is not None
            else None
        ),
        "best_converged_start_id": (
            best_converged_receipt["start_id"]
            if best_converged_receipt is not None
            else None
        ),
        "best_converged_training_loglik": (
            best_converged_receipt.get("training_loglik")
            if best_converged_receipt is not None
            else None
        ),
        "best_converged_termination_reason": (
            best_converged_receipt.get("termination_reason")
            if best_converged_receipt is not None
            else None
        ),
        "selected_is_best_valid": bool(
            selected_receipt is not None
            and selected_receipt is best_valid_receipt
        ),
        "selected_is_best_converged": bool(
            selected_receipt is not None
            and selected_receipt is best_converged_receipt
        ),
        "max_iter_outranks_converged": bool(
            best_valid_receipt is not None
            and best_converged_receipt is not None
            and best_valid_receipt is not best_converged_receipt
            and float(best_valid_receipt["training_loglik"])
            > float(best_converged_receipt["training_loglik"])
        ),
        "selected_seed": (
            selected_receipt.get("seed") if selected_receipt is not None else None
        ),
        "selected_strategy": (
            selected_receipt.get("strategy") if selected_receipt is not None else None
        ),
        "selected_training_loglik": (
            selected_receipt.get("training_loglik")
            if selected_receipt is not None
            else None
        ),
        "best_training_loglik": (
            selected_receipt.get("training_loglik")
            if selected_receipt is not None
            else None
        ),
        "mean_finite_training_loglik": (
            float(np.mean(finite_lls)) if finite_lls else None
        ),
        "convergence_rate": float(convergence_rate),
        "max_iter_rate": float(max_iter_rate),
        "failure_rate": float(failure_rate),
        "class_collapse_rate": float(class_collapse_rate),
        "runtime_seconds": float(total_runtime),
        "all_starts_failed": bool(selected_receipt is None),
        "attempts": attempts,
        "receipts": attempts,
    }
    diagnostics = _em_jsonable(diagnostics)

    if selected_receipt is None:
        if selection_policy == "converged_only" and best_valid_receipt is not None:
            message = (
                "no admissible converged multi-start EM start under "
                "selection_policy='converged_only' "
                f"({len(attempts)} attempted; {len(admissible)} valid)"
            )
        else:
            message = (
                "all multi-start EM attempts failed or were inadmissible "
                f"({len(attempts)} attempted)"
            )
        error = EMAllStartsFailedError(message, diagnostics)
        raise error

    if not return_diagnostics:
        if selected_params is None:
            # Defensive fallback: rerun? Should be impossible.
            raise RuntimeError("internal error: selected parameters were not retained")
        return selected_params

    result = {
        "params": selected_params,
        "selected_params": selected_params,
        "selected_start_id": selected_receipt["start_id"],
        "diagnostics": diagnostics,
        "attempts": diagnostics["attempts"],
        "receipts": diagnostics["attempts"],
        "selected_receipt": diagnostics["attempts"][selected_index],
        "attempt_params": {
            str(start_id): np.asarray(arr, dtype=float)
            for start_id, arr in selected_params_by_id.items()
        },
    }
    return result


# ═══════════════════════════════════════════════════════════════════════
# 7b. _seed_classes_from_clusters
#
#     Given a single-class warm-start theta_1, cluster observations in
#     the space of (fixed covariates, per-obs LL) and fit a per-cluster
#     weighted model.  Returns C genuinely differentiated theta vectors,
#     which prevents EM from collapsing all classes onto the same solution.
# ═══════════════════════════════════════════════════════════════════════

def _seed_classes_from_clusters(
    theta_1: np.ndarray,
    data: dict,
    base_spec: ModelSpec,
    C: int,
    K_base: int,      # default K_base (for the first class); may differ per class
    rng: np.random.Generator,
    class_K_base: list = None,   # per-class K_base (optional; if provided, overrides K_base per class)
) -> list:
    """
    Returns a list of C numpy arrays (each with its own shape) to use as
    per-class starting parameters.

    Strategy
    --------
    1. Compute per-observation log-likelihoods under the single-class fit.
    2. Build a feature matrix from the mean fixed-effect covariates Xf
       and the individual LLs.
    3. K-means cluster observations into C groups.
    4. For each cluster, shift only the intercept (params[0]) by the
       log-ratio of cluster mean outcome to overall mean outcome.
       All other parameters stay at theta_1 + small noise.
       This is numerically stable and avoids per-cluster LBFGS divergence.
    """
    from sklearn.cluster import KMeans

    ll_ind = np.array(
        mixed_model_loglik(theta_1, data, base_spec, indivi=True)
    )                                                       # (N,)

    def _cluster_obj(theta_c_jax, w_hard):
        ll_c = mixed_model_loglik(theta_c_jax, data, base_spec, indivi=True)
        return -jnp.sum(w_hard * ll_c)

    _cluster_runner = jax.jit(
        LBFGS(fun=_cluster_obj, maxiter=30, implicit_diff=False).run
    )

    Xf = np.array(data["Xf"])                              # (N, P, Kf)
    if Xf.ndim == 3:
        Xf_mean = Xf.mean(axis=1)                          # (N, Kf)
    else:
        Xf_mean = Xf

    features = np.concatenate([Xf_mean, ll_ind[:, None]], axis=1)
    col_std  = features.std(0) + 1e-8
    features_scaled = (features - features.mean(0)) / col_std

    try:
        km = KMeans(
            n_clusters=C,
            n_init=10,
            max_iter=300,
            random_state=int(rng.integers(2**31)),
        )
        labels = km.fit_predict(features_scaled)
    except Exception:
        labels = np.arange(features_scaled.shape[0]) % C

    # Overall mean outcome (collapse panel dimension first)
    y_all = np.array(data["y"])                            # (N, P, 1) or (N,)
    if y_all.ndim == 3:
        y_all = y_all.mean(axis=1).squeeze(-1)             # (N,)
    elif y_all.ndim == 2:
        y_all = y_all.mean(axis=1)
    y_global_mean = float(np.maximum(y_all.mean(), 1e-3))

    # Normalise class_K_base if not provided
    if class_K_base is None:
        class_K_base = [K_base] * C

    thetas = []
    for c in range(C):
        in_cluster = labels == c
        n_c = int(in_cluster.sum())
        kc = class_K_base[c]

        # Start from theta_1, truncate or pad to match this class's K_base
        if len(theta_1) >= kc:
            theta_c = theta_1[:kc].copy()
        else:
            theta_c = np.zeros(kc)
            theta_c[:len(theta_1)] = theta_1

        if n_c >= 3:
            y_c_mean = float(np.maximum(y_all[in_cluster].mean(), 1e-3))
            # Shift intercept so the class predicts y_c_mean at the
            # global covariate average — prevents EM collapse.
            delta_intercept = np.log(y_c_mean) - np.log(y_global_mean)
            theta_c[0] = theta_c[0] + delta_intercept
        else:
            theta_c[0] = theta_c[0] + rng.normal(0, 0.3)

        # Small noise on all other structural parameters (not dispersion)
        n_struct = min(kc - 1, base_spec.Kf - 1)
        if n_struct > 0:
            theta_c[1:1 + n_struct] += rng.normal(0, 0.05, n_struct)

        # Warm weighted-LBFGS per cluster (only if same model and sufficient data)
        if n_c >= 10 and len(theta_1) == kc:
            try:
                # Hard cluster weights: 1.0 inside cluster, 0.0 outside
                w_hard = np.zeros(ll_ind.shape[0], dtype=float)
                w_hard[in_cluster] = 1.0

                # Stable objective + once-compiled runner: weights are a
                # dynamic argument so every cluster reuses one compilation.
                _sol = _cluster_runner(jnp.asarray(theta_c), jnp.asarray(w_hard))
                theta_c = np.asarray(_sol.params)
            except Exception:
                pass  # Keep intercept-shifted theta_c on failure

        thetas.append(theta_c)

    return thetas


# ═══════════════════════════════════════════════════════════════════════
# 8.  print_summary — extended with membership gamma section
# ═══════════════════════════════════════════════════════════════════════

def print_summary(result, objective, data, spec: ModelSpec,
                  param_index, se=None, return_df=None, cov=None):
    """
    Full model summary.  For LC models with membership variables the
    gamma matrix is printed as a proper table (one column per membership
    variable, one row per class).
    """

    # ── LC DISPATCH ─────────────────────────────────────────────────
    if spec.latent_classes > 1:
        C         = spec.latent_classes
        K_mem     = spec.K_membership
        models    = spec.models  # per-class model strings
        base_spec_nolc = replace(spec, latent_classes=1)

        # Compute per-class param sizes
        class_K_base = list(param_index.get("class_K_base", [build_base_index(base_spec_nolc)["total_params"]] * C))
        class_offsets = list(param_index.get("class_offsets", [i * class_K_base[0] for i in range(C)]))
        class_models = list(param_index.get("class_models", models))

        params_np = np.asarray(result.params if hasattr(result, "params")
                               else result.x)

        if se is None:
            se_np, cov = compute_standard_errors(params_np, objective,
                                                 return_covariance=True)
            se_np = np.asarray(se_np)
        else:
            se_np = np.asarray(se)

        # Extract per-class thetas (jagged)
        theta_all = []
        se_all = []
        for c in range(C):
            oc = class_offsets[c]
            kc = class_K_base[c]
            theta_all.append(params_np[oc:oc + kc])
            se_all.append(se_np[oc:oc + kc])

        total_theta = class_offsets[-1] + class_K_base[-1] if C > 0 else 0
        # ── Per-class gamma extraction (jagged) ─────────────────────────
        cm_idx = getattr(spec, 'class_membership_idx', ())
        if not cm_idx or len(cm_idx) != C - 1 or K_mem == 0:
            cm_idx = tuple(tuple(range(K_mem)) for _ in range(C - 1))
        gamma_list = []
        se_gamma_list = []
        g_off = total_theta
        for _c in range(C - 1):
            Kc = len(cm_idx[_c])
            gamma_list.append(params_np[g_off : g_off + Kc + 1])
            se_gamma_list.append(se_np[g_off : g_off + Kc + 1])
            g_off += (Kc + 1)

        # Compute marginal class probabilities with per-class Z mats
        Zmem = np.array(panel_mean(data["Xmem"], data.get("mask")))
        N = int(data["y"].shape[0])
        logits_cols = []
        for _c in range(C - 1):
            idx_tup = cm_idx[_c]
            if len(idx_tup) > 0:
                Z_sub = Zmem[:, list(idx_tup)]
                Z_c = np.concatenate([np.ones((N, 1)), Z_sub], axis=1)
            else:
                Z_c = np.ones((N, 1))
            logits_cols.append(Z_c @ gamma_list[_c])
        logits_i    = np.column_stack(logits_cols)
        logits_full = np.concatenate([np.zeros((N, 1)), logits_i], axis=1)
        # Max-subtracted softmax: identical probabilities, but stable when
        # the membership logits are large (raw np.exp overflows to NaN).
        pi = np.exp(logits_full - logits_full.max(axis=1, keepdims=True))
        pi /= pi.sum(axis=1, keepdims=True)
        pi_mean = pi.mean(axis=0)  # marginal class probs

        print("\n" + "=" * 65)
        print("   LATENT CLASS MIXED MODEL SUMMARY")
        if K_mem > 0:
            print(f"   Membership covariates: {list(spec.membership_names)}")
            for _c in range(C - 1):
                idx_tup = cm_idx[_c]
                if idx_tup:
                    class_vars = [spec.membership_names[j] for j in idx_tup if j < len(spec.membership_names)]
                    print(f"     Class {_c+2} membership vars: {class_vars}")
        print(f"   Per-class distributions: {list(models)}")
        print("=" * 65)

        # ── Per-class outcome params ──────────────────────────────
        class DummyRes:
            pass

        for c in range(C):
            _model_c = models[c]
            _theta_c = theta_all[c]  # per-class outcome params only

            # Build per-class spec with correct Kf/fixed_names when
            # class_fixed_idx is used (each class may use different variables).
            _spec_c = base_spec_nolc
            _data_c = data
            cfix = spec.class_fixed_idx[c] if spec.class_fixed_idx and c < len(spec.class_fixed_idx) else None
            if cfix is not None and len(cfix) < data["Xf"].shape[2]:
                _fn_all = list(spec.fixed_names) if spec.fixed_names else []
                _fn_c = tuple(_fn_all[i] for i in cfix if i < len(_fn_all))
                _spec_c = replace(_spec_c, Kf=len(cfix), fixed_names=_fn_c)
                _data_c = dict(data)
                _data_c["Xf"] = data["Xf"][:, :, list(cfix)]
            _spec_c = replace(_spec_c, model=_model_c, latent_classes=1)
            _base_idx_c = build_base_index(_spec_c, model=_model_c)

            print(f"\n{'#' * 20}  CLASS {c+1}  (pi = {float(pi_mean[c]):.4f})  "
                  f"[{_model_c.upper()}]  {'#' * 20}\n")
            dummy       = DummyRes()
            dummy.params = _theta_c
            dummy.x      = _theta_c

            obj_c = partial(
                mixed_model_loglik, data=_data_c,
                spec=_spec_c
            )
            try:
                print_summary(
                    result=dummy, objective=obj_c, data=_data_c,
                    spec=_spec_c,
                    param_index=_base_idx_c, se=se_all[c],
                    cov=(None if cov is None else
                         cov[class_offsets[c]:class_offsets[c] + class_K_base[c],
                             class_offsets[c]:class_offsets[c] + class_K_base[c]])
                )
            except Exception as exc:
                print(f"\n  [fitness error] {exc}")
                # Fallback: print raw params without SEs
                for i, val in enumerate(_theta_c):
                    print(f"  param[{i}] = {float(val):+.6f}")
                print()

# ── Membership gamma (per-class) ──────────────────────────
        # This whole block is display-only.  Wrap it so that any
        # (e.g. formatting) failure cannot abort the fit — the fitted
        # model and its quality metrics are reported regardless.
        try:
            print("\n" + "=" * 65)
            print("   CLASS-MEMBERSHIP EQUATION")
            print("   log[pi_c(n) / pi_1(n)] = g_c0  +  sum_k g_ck * z_nk")
            print("   (Class 1 is the reference; all coefficients vs class 1)")
            print("=" * 65)

            for _c in range(C - 1):
                class_num = _c + 2
                idx_tup   = cm_idx[_c]
                Kc        = len(idx_tup)
                if Kc > 0:
                    col_names = [spec.membership_names[j] for j in idx_tup if j < len(spec.membership_names)]
                else:
                    col_names = []
                col_names_full = ["(intercept)"] + col_names
                # Back to the units of the membership variables, which the
                # optimiser standardises.
                g_at = total_theta + sum(len(g) for g in gamma_list[:_c])
                g_at = slice(g_at, g_at + Kc + 1)
                g_cov = (np.diag(se_np ** 2) if cov is None
                         else np.asarray(cov, dtype=float))[g_at, g_at]
                gamma_c, g_cov = _report.delta_method(
                    lambda g, cols=col_names: _report.membership_parameters(
                        g, cols, data.get("scaler")),
                    np.ravel(gamma_list[_c]), g_cov)
                se_c = np.sqrt(np.diag(g_cov))

                print(f"\n  --- Class {class_num} vs Class 1 ---")
                print(f"  {'Parameter':>18}  {'Estimate':>10}  {'SE':>8}  {'z':>7}  {'p':>8}")
                print("  " + "-" * 55)
                for k, cn in enumerate(col_names_full):
                    g     = float(gamma_c[k]) if k < len(gamma_c) else float("nan")
                    sg    = float(se_c[k])    if k < len(se_c)    else float("nan")
                    z_val = float(g / sg) if sg > 1e-12 else 0.0
                    p_val = float(2 * (1 - scipy_stats.norm.cdf(abs(z_val))))
                    stars = "***" if p_val < 0.01 else "**" if p_val < 0.05 \
                            else "*" if p_val < 0.10 else ""
                    print(f"  {cn:>18}  {g:>+10.4f}  {sg:>8.4f}  {z_val:>7.3f}  {p_val:>7.4f}{' '+stars}")

            print(f"\n  NOTE: g_c0 is the class-c log-odds intercept vs class 1.")
            if K_mem > 0:
                print("  g_ck > 0: higher value of z_k -> higher probability of class c+1.")

            # ── Class shares ─────────────────────────────────────────
            print("\n" + "-" * 65)
            print("  MARGINAL CLASS PROBABILITIES (at sample-mean covariates)\n")
            for c in range(C):
                print(f"  pi_{c+1} = {float(pi_mean[c]):.6f}")

            print("\n" + "=" * 65 + "\n")
        except Exception as exc:
            print(f"\n  [fitness error] membership summary: {exc}")
            print("  (model still fitted; continuing with raw results)")

        # ── Build summary dict for LC models ─────────────────────
        lc_ll = float(-objective(params_np))
        lc_k  = len(params_np)
        lc_n  = data["y"].shape[0]
        return {
            "loglik":    lc_ll,
            "num_parm":  lc_k,
            "n_obs":     lc_n,
            "aic":       2 * lc_k - 2 * lc_ll,
            "bic":       lc_k * np.log(lc_n) - 2 * lc_ll,
            "latent_classes": C,
            "class_probs":    pi_mean.tolist(),
        }

    # ── SINGLE-CLASS SUMMARY (delegate to main_hpc's print_summary) ─
    _orig_print = _hpc.__dict__.get("_orig_print_summary")
    if _orig_print is None:
        # Fall back: minimal inline summary
        params_np = np.asarray(result.params if hasattr(result, "params")
                               else result.x)
        if se is None:
            se_np = np.asarray(compute_standard_errors(params_np, objective))
        else:
            se_np = np.asarray(se)

        z_vals = params_np / np.where(se_np > 1e-12, se_np, 1e-12)
        p_vals = 2 * (1 - scipy_stats.norm.cdf(np.abs(z_vals)))

        final_ll = float(-objective(params_np))
        k, n     = len(params_np), data["y"].shape[0]

        df_out = pd.DataFrame({
            "Estimate": params_np,
            "Std.Err":  se_np,
            "z-value":  z_vals,
            "p-value":  p_vals,
        })

        print("\n================ MODEL SUMMARY ================\n")
        print(df_out.to_string(float_format="%.4f"))
        print(f"\nLog-Likelihood: {final_ll:.4f}")
        print(f"AIC: {2*k - 2*final_ll:.4f}")
        print(f"BIC: {k*np.log(n) - 2*final_ll:.4f}\n")

        return {
            "loglik":   final_ll,
            "num_parm": k,
            "n_obs":    n,
            "aic":      2 * k - 2 * final_ll,
            "bic":      k * np.log(n) - 2 * final_ll,
        }
    else:
        # `return_df` is the single-class printer's only way of handing back
        # the NAMED parameter table (Parameter/Estimate/Std.Err/z-value/
        # p-value, already un-standardised to raw data units).  It used to be
        # dropped here, so fit_manual_model() had no machine-readable
        # coefficient names at all and downstream callers resorted to
        # re-parsing the printed summary text.  Forward it.
        _named_df = None
        try:
            _named_df = _orig_print(
                result, objective, data, spec, param_index, se=se,
                return_df=True, cov=cov
            )
        except TypeError:
            _orig_print(result, objective, data, spec, param_index, se=se)
        params_np = np.asarray(result.params if hasattr(result, "params")
                               else result.x)
        final_ll = float(-objective(params_np))
        k, n = len(params_np), data["y"].shape[0]
        # The delegated printer already applied PARTE and recorded the
        # likelihood at the PARTE vector (``loglik_parte``, plus aic_parte /
        # bic_parte and the SE diagnostics) in its fit-stats dict.  Rebuilding
        # the dict from scratch below used to drop all of that, so callers
        # could not tell a shrunken vector from a collapsed one; keep the
        # MLE-based entries above and carry the rest over.
        inherited: dict = {}
        if _named_df is not None:
            inherited = dict(getattr(_named_df, "attrs", {}).get("fit_stats") or {})
        stats_out = {
            "loglik":   final_ll,
            "num_parm": k,
            "n_obs":    n,
            "aic":      2 * k - 2 * final_ll,
            "bic":      k * np.log(n) - 2 * final_ll,
        }
        for _key, _val in inherited.items():
            stats_out.setdefault(_key, _val)
        if return_df is not None and return_df and _named_df is not None:
            # Carry the fit-stats dict along on the DataFrame so callers can
            # get BOTH from one (expensive) summary call -- the Hessian-based
            # SEs make a second call far from free on large fits.
            _named_df = _named_df.copy()
            _named_df.attrs["fit_stats"] = stats_out
            return _named_df
        return stats_out


# Keep the original print_summary available under a private alias so the
# LC dispatcher can delegate back to it.
_hpc._orig_print_summary = _hpc.print_summary
_hpc.print_summary       = print_summary


# ═══════════════════════════════════════════════════════════════════════
# 9.  unpack_lc_params — helper for extracting per-class thetas + gamma
# ═══════════════════════════════════════════════════════════════════════

def unpack_lc_params(params, spec: ModelSpec):
    """
    Extract per-class theta arrays and gamma list from flat LC params.

    Returns
    -------
    theta_list : list of np.ndarray   (one per class, lengths may differ)
    gamma_list : list of np.ndarray   (one per non-reference class, lengths may differ)
    pindex     : dict                 param index with class_offsets/class_K_base
    """
    import numpy as _np
    C     = spec.latent_classes
    K_mem = spec.K_membership
    pindex = build_param_index(spec)
    class_offsets = list(pindex["class_offsets"])
    class_K_base  = list(pindex["class_K_base"])
    params_np = _np.asarray(params)

    theta_list = []
    for c in range(C):
        oc = class_offsets[c]
        kc = class_K_base[c]
        theta_list.append(params_np[oc:oc + kc])

    total_theta = class_offsets[-1] + class_K_base[-1] if C > 0 else 0
    gamma_list = []
    # Per-class gamma: use class_gamma_sizes from pindex
    g_offsets = pindex.get("class_gamma_offsets", ())
    g_sizes   = pindex.get("class_gamma_sizes", ())
    if g_offsets and g_sizes:
        for _c in range(C - 1):
            g_off = g_offsets[_c]
            g_sz = g_sizes[_c]
            gamma_list.append(params_np[g_off : g_off + g_sz])
    else:
        # Fallback: rectangular gamma
        gamma_flat = params_np[total_theta:]
        for _c in range(C - 1):
            gamma_c = gamma_flat[_c * (K_mem + 1) : (_c + 1) * (K_mem + 1)]
            gamma_list.append(gamma_c)

    return theta_list, gamma_list, pindex


def compute_lc_posteriors(params, data, spec: ModelSpec):
    """
    Compute posterior class probabilities for an LC model.

    Returns
    -------
    posterior  : np.ndarray  (N, C)  class probabilities given all the data;
                 with grouped coefficients, the other sites in the group
                 inform the group effect and so this site's class
    log_pi     : np.ndarray  (N, C)  prior log class probabilities
    logL       : np.ndarray  (N, C)  per-class log-likelihoods of each site
    """
    import numpy as _np

    C     = spec.latent_classes
    K_mem = spec.K_membership
    models  = spec.models
    base_spec_nolc = replace(spec, latent_classes=1)

    theta_list, gamma_list, pindex = unpack_lc_params(params, spec)

    N = int(data["y"].shape[0])

    # Prior log-probabilities using per-class Z matrices
    cm_idx = getattr(spec, 'class_membership_idx', ())
    if not cm_idx or len(cm_idx) != C - 1 or K_mem == 0:
        cm_idx = tuple(tuple(range(K_mem)) for _ in range(C - 1))
    Zmem = _np.array(panel_mean(data["Xmem"], data.get("mask")))
    logits_cols = []
    for _c in range(C - 1):
        idx_tup = cm_idx[_c]
        if len(idx_tup) > 0:
            Z_sub = Zmem[:, list(idx_tup)]
            Z_c = _np.concatenate([_np.ones((N, 1)), Z_sub], axis=1)
        else:
            Z_c = _np.ones((N, 1))
        logits_cols.append(Z_c @ gamma_list[_c])
    logits_i    = _np.column_stack(logits_cols)
    logits_full = _np.concatenate([_np.zeros((N, 1)), logits_i], axis=1)
    log_pi = _np.array(jax.nn.log_softmax(jnp.array(logits_full), axis=1))

    # Per-class individual log-likelihoods
    by_draw = []
    for c in range(C):
        _data_c = data
        _base_spec_c = base_spec_nolc
        cfix = spec.class_fixed_idx[c] if spec.class_fixed_idx and c < len(spec.class_fixed_idx) else None
        if cfix is not None and len(cfix) < data["Xf"].shape[2]:
            _data_c = dict(data)
            _data_c["Xf"] = data["Xf"][:, :, list(cfix)]
            _base_spec_c = replace(_base_spec_c, Kf=len(cfix))
        base_spec_c = replace(_base_spec_c, model=models[c])
        by_draw.append(_loglik_by_group_draw(
            jnp.array(theta_list[c]), _data_c, base_spec_c))

    by_draw = jnp.stack(by_draw, axis=1)                         # (N, C, D)
    logL = _np.array(_site_marginal(by_draw))
    posterior = _np.array(_class_weights(
        by_draw + log_pi[:, :, None], data, spec).sum(axis=2))

    return posterior, log_pi, logL


# ═══════════════════════════════════════════════════════════════════════
_hpc.fit_em_multistart = fit_em_multistart
_hpc.generate_em_starts = generate_em_starts


# Public re-exports for experiment_package.py
# ═══════════════════════════════════════════════════════════════════════

__all__ = [
    "ModelSpec",
    "build_param_index",
    "build_jax_data",
    "build_model_from_manual_spec",
    "parse_manual_spec",
    "mixed_model_loglik",
    "mixed_model_loglik_reg",
    "_l2_penalty",
    "fit_em",
    "fit_em_squarem",
    "fit_em_multistart",
    "generate_em_starts",
    "EMAllStartsFailedError",
    "classify_em_termination",
    "class_responsibility_diagnostics",
    "print_summary",
    "unpack_lc_params",
    "compute_lc_posteriors",
]
