"""Focused diagnostics for MetaCount issue #75 (RP-NB2 and HB proxy).

All synthetic fixtures are explicitly synthetic and deterministic.  This
module is intended for clean-environment capability verification and local
synthetic recovery/integration checks before any HPC run.  Zero-inflated
specifications are excluded by policy and by :func:`assert_no_zero_inflation`.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as importlib_metadata
import inspect
import json
import math
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import gammaln

from .experiment_package import ExperimentBuilder
from .exposure_audit import (
    ExposureValidationError,
    diagnose_predictions,
    validate_raw_exposure,
)
from .main_hpc import (
    CountModel,
    build_model_from_manual_spec,
    compute_scaler,
    jnp,
    nb2_loglik,
    predict_model,
)
from .main_hpc_lc_patch import build_param_index, parse_manual_spec
from .nb_parameterization import nb2_dispersion, nb2_logpmf
from .significance import covariance_from_hessian

__all__ = [
    "NO_ZERO_INFLATION_POLICY",
    "assert_no_zero_inflation",
    "capability_report",
    "write_capability_report",
    "make_rp_dataset",
    "make_hb_proxy_dataset",
    "run_rp_recovery",
    "run_hb_proxy_integration",
    "boundary_lrt_bootstrap",
]


NO_ZERO_INFLATION_POLICY = (
    "Issue #75 diagnostic specifications forbid zero-inflated components: "
    "zi_terms must be empty and zero_inflated must be False/absent."
)


def assert_no_zero_inflation(manual_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed if a diagnostic specification requests zero inflation."""

    if not isinstance(manual_spec, Mapping):
        raise TypeError("manual_spec must be a mapping")
    zi_terms = list(manual_spec.get("zi_terms", ()) or ())
    flag = bool(manual_spec.get("zero_inflated", False))
    if zi_terms or flag:
        raise ValueError(
            "zero-inflated specifications are excluded from issue #75 "
            f"diagnostics: zi_terms={zi_terms!r}, zero_inflated={flag!r}"
        )
    return {"zi_terms": [], "zero_inflated": False, "excluded": True}


def _safe_check(fn) -> dict[str, Any]:
    try:
        detail = fn()
        return {"ok": True, "detail": detail}
    except Exception as exc:  # pragma: no cover - diagnostics report failures
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _pypi_release_version(timeout: float = 5.0) -> Optional[str]:
    try:
        import requests

        response = requests.get(
            "https://pypi.org/pypi/metacountregressor/json",
            timeout=float(timeout),
        )
        response.raise_for_status()
        return str(response.json().get("info", {}).get("version"))
    except Exception:
        return None


def _distribution_wheel_sha256(dist: Any) -> Optional[str]:
    path = getattr(dist, "_path", None)
    if path is None:
        return None
    candidate = Path(path)
    if candidate.suffix == ".whl" and candidate.exists():
        return hashlib.sha256(candidate.read_bytes()).hexdigest()
    if candidate.is_dir():
        for wheel in candidate.parent.glob("*.whl"):
            if "metacountregressor" in wheel.name.lower():
                return hashlib.sha256(wheel.read_bytes()).hexdigest()
    return None


def capability_report(
    *,
    run_prediction_probe: bool = True,
    query_pypi: bool = True,
) -> dict[str, Any]:
    """Build a machine-readable installed-package capability report."""

    import metacountregressor as package

    try:
        dist = importlib_metadata.distribution("metacountregressor")
        dist_version = dist.version
        dist_path = str(getattr(dist, "_path", ""))
        wheel_sha = _distribution_wheel_sha256(dist)
    except Exception:
        dist = None
        dist_version = None
        dist_path = None
        wheel_sha = None
    module_file = Path(getattr(package, "__file__", "")).resolve()
    source_tree = bool(
        (Path.cwd() / "metacountregressor").resolve() in module_file.parents
        or "site-packages" not in str(module_file).lower()
    )
    pypi_version = _pypi_release_version() if query_pypi else None
    report: dict[str, Any] = {
        "schema": "mcr75_capability_report_v1",
        "generated_at_unix": float(time.time()),
        "package_version": str(getattr(package, "__version__", "unknown")),
        "distribution_version": dist_version,
        "pypi_resolved_version": pypi_version,
        "version_matches_pypi": (
            None
            if pypi_version is None or dist_version is None
            else str(dist_version) == str(pypi_version)
        ),
        "module_file": str(module_file),
        "distribution_path": dist_path,
        "wheel_sha256": wheel_sha,
        "imported_from_source_tree": source_tree,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "zero_inflation_policy": NO_ZERO_INFLATION_POLICY,
        "zero_inflated_models_disabled": True,
        "checks": {},
        "details": {},
    }

    def _check_nb2():
        import metacountregressor.nb_parameterization as nbp
        import metacountregressor.main_hpc as hpc

        assert callable(nbp.nb2_logpmf)
        assert callable(nbp.nb2_dispersion)
        assert callable(hpc.nb2_loglik)
        return {
            "nb2_logpmf": str(nbp.__file__),
            "nb2_dispersion": str(nbp.__file__),
            "nb2_loglik": str(hpc.__file__),
            "count_model": str(inspect.getsourcefile(CountModel) or ""),
        }

    def _check_build():
        assert callable(build_model_from_manual_spec)
        return {"module": str(inspect.getsourcefile(build_model_from_manual_spec))}

    def _check_search_algorithms():
        from types import SimpleNamespace

        sm = importlib.import_module("metacountregressor.Solvers_METAJAX")
        dummy = SimpleNamespace(
            vars=["x"],
            max_latent_classes=1,
            family="count",
            allowed_roles={"x": [0, 1]},
            allowed_distributions={"x": ["normal"]},
        )
        instantiated = {}
        # Constructor-only smoke: no search is executed here.
        instantiated["AdvancedSimulatedAnnealing"] = type(
            sm.AdvancedSimulatedAnnealing(dummy, 1, max_iter=1)
        ).__name__
        instantiated["AdaptiveDE"] = type(
            sm.AdaptiveDE(F=0.5, CR=0.7)
        ).__name__
        instantiated["DynamicHarmony"] = type(
            sm.DynamicHarmony(
                hmcr=0.9, par_min=0.1, par_max=0.9, bw_min=1, bw_max=3
            )
        ).__name__
        instantiated["MultiStartSA"] = type(
            sm.MultiStartSA(dummy, 1, n_starts=1, max_iter=1)
        ).__name__
        return instantiated

    def _check_rp_apis():
        spec = {
            "fixed_terms": ["x"],
            "rdm_terms": ["z:normal"],
            "rdm_cor_terms": [],
            "zi_terms": [],
            "dispersion": 1,
        }
        assert_no_zero_inflation(spec)
        parsed = parse_manual_spec(spec)
        assert "z" in list(parsed[1])
        assert any(
            isinstance(item, list) and "normal" in item for item in parsed
        )
        assert callable(build_param_index)
        return {
            "parse_manual_spec_random_terms": list(parsed[1]),
            "random_parameter_module": str(
                inspect.getsourcefile(
                    importlib.import_module(
                        "metacountregressor.random_parameter_structure"
                    )
                )
            ),
        }

    def _check_prediction_probe():
        rng = np.random.default_rng(75)
        n = 48
        df = pd.DataFrame(
            {
                "ID": np.arange(n),
                "x": rng.normal(size=n),
                "OFFSET": rng.normal(0.0, 0.2, size=n),
            }
        )
        eta = 0.3 + 0.4 * df["x"].to_numpy() + df["OFFSET"].to_numpy()
        alpha = 0.5
        mu = np.exp(eta)
        df["y"] = rng.negative_binomial(
            1.0 / alpha,
            (1.0 / alpha) / (1.0 / alpha + mu),
        ).astype(float)
        spec = {
            "fixed_terms": ["x"],
            "dispersion": 1,
            "latent_classes": 1,
            "zi_terms": [],
        }
        assert_no_zero_inflation(spec)
        builder = ExperimentBuilder(
            df=df, id_col="ID", y_col="y", offset_col="OFFSET"
        )
        fit = builder.fit_manual_model(
            manual_spec=spec,
            model="nb",
            R=1,
            print_report=False,
            use_prefit_start=True,
            continuous_de_warm_start=False,
            use_slsqp=False,
        )
        data, model_spec = build_model_from_manual_spec(
            df,
            spec,
            id_col="ID",
            y_col="y",
            offset_col="OFFSET",
            R=1,
            standardize=False,
        )
        params = np.asarray(fit["result"].params, dtype=float)
        pred = np.asarray(
            predict_model(jnp.asarray(params), data, model_spec, level="population")
        ).reshape(-1)
        return {
            "loglik": float(fit["summary"].get("loglik", float("nan"))),
            "finite_predictions": bool(np.isfinite(pred).all()),
            "n_predictions": int(pred.size),
            "zero_inflation": assert_no_zero_inflation(spec),
        }

    checks = {
        "nb2_estimation_imports": _safe_check(_check_nb2),
        "build_model_from_manual_spec": _safe_check(_check_build),
        "search_algorithms_instantiable": _safe_check(_check_search_algorithms),
        "random_parameter_apis": _safe_check(_check_rp_apis),
        "zero_inflated_models_disabled": {"ok": True, "detail": NO_ZERO_INFLATION_POLICY},
    }
    if run_prediction_probe:
        checks["prediction_from_fitted_estimator"] = _safe_check(_check_prediction_probe)
    report["checks"] = {name: bool(entry.get("ok")) for name, entry in checks.items()}
    report["details"] = checks
    report["capability_status"] = (
        "pass" if all(report["checks"].values()) else "fail"
    )
    return report


def write_capability_report(
    output_path: str | Path,
    *,
    run_prediction_probe: bool = True,
    query_pypi: bool = True,
) -> dict[str, Any]:
    report = capability_report(
        run_prediction_probe=run_prediction_probe, query_pypi=query_pypi
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Phase 2: synthetic RP-NB2 recovery
# ---------------------------------------------------------------------------


def make_rp_dataset(
    *,
    seed: int = 75,
    n: int = 120,
    overdispersion: float = 0.4,
    rp_sd: float = 0.45,
) -> pd.DataFrame:
    """Synthetic NB2 panel with an independent random slope on ``z``.

    The data are explicitly synthetic.  ``x`` is fixed and ``z`` is the
    heterogeneous predictor; the true random slope distribution is Normal.
    """

    rng = np.random.default_rng(int(seed))
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    b_z = 0.35 + float(rp_sd) * rng.normal(size=n)
    eta = 0.25 + 0.45 * x + b_z * z
    mu = np.exp(np.clip(eta, -20.0, 20.0))
    alpha = float(overdispersion)
    r = 1.0 / alpha
    probability = r / (r + mu)
    y = rng.negative_binomial(r, probability).astype(float)
    return pd.DataFrame(
        {
            "ID": np.arange(n),
            "y": y,
            "x": x,
            "z": z,
            "true_random_slope_z": b_z,
        }
    )


def _fit_diagnostic(
    frame: pd.DataFrame,
    manual_spec: Mapping[str, Any],
    *,
    family: str,
    R: int,
    offset_col: Optional[str] = None,
    quick: bool = True,
) -> tuple[dict[str, Any], Optional[ExperimentBuilder], Optional[dict[str, Any]]]:
    assert_no_zero_inflation(manual_spec)
    builder = ExperimentBuilder(
        df=frame,
        id_col="ID",
        y_col="y",
        offset_col=offset_col,
    )
    started = time.time()
    try:
        fit = builder.fit_manual_model(
            manual_spec=dict(manual_spec),
            model=family,
            R=int(R),
            print_report=False,
            standardize=False,
            use_prefit_start=True,
            continuous_de_warm_start=False,
            use_slsqp=False,
            latent_fast_mode=quick,
        )
    except Exception as exc:
        return (
            {
                "status": "fit_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": float(time.time() - started),
            },
            builder,
            None,
        )
    table = fit.get("coef_table")
    se_finite = False
    n_finite_se = 0
    if hasattr(table, "columns") and "Std.Err" in table.columns:
        se_vals = pd.to_numeric(table["Std.Err"], errors="coerce").to_numpy(float)
        n_finite_se = int(np.isfinite(se_vals).sum())
        se_finite = n_finite_se > 0
    # Validate covariance/curvature at the fitted optimum when feasible.
    covariance_valid = None
    try:
        data = fit["data"]
        spec = fit["spec"]
        params = np.asarray(fit["result"].params, dtype=float)
        p_len = params.size
        if p_len <= 12:
            import jax

            hess = np.asarray(
                jax.hessian(
                    lambda q: __import__(
                        "metacountregressor.main_hpc", fromlist=["mixed_model_loglik"]
                    ).mixed_model_loglik(jnp.asarray(q), data, spec)
                )(jnp.asarray(params)),
                dtype=float,
            )
            _cov, diag = covariance_from_hessian(hess)
            covariance_valid = bool(diag.get("available", False))
    except Exception:
        covariance_valid = False
    spec = fit["spec"]
    disp_idx = fit.get("param_index", {}).get("dispersion")
    dispersion_param = None
    if disp_idx is not None:
        dispersion_param = float(np.asarray(fit["result"].params)[int(disp_idx)])
    result = {
        "status": "ok",
        "loglik": float(fit["summary"].get("loglik", float("nan"))),
        "bic": float(fit["summary"].get("bic", float("nan"))),
        "n_params": int(len(np.asarray(fit["result"].params))),
        "dispersion_parameter": dispersion_param,
        "dispersion_alpha": (
            float(math.exp(np.clip(dispersion_param, -12.0, 12.0)))
            if dispersion_param is not None
            else None
        ),
        "n_finite_se": n_finite_se,
        "finite_se_available": se_finite,
        "covariance_valid": covariance_valid,
        "random_parameter_identified": bool(
            fit.get("random_parameter_identified", True)
        ),
        "random_parameter_reason": str(
            fit.get("random_parameter_identification_reason", "")
        ),
        "distributions": {
            "rdm_terms": list(manual_spec.get("rdm_terms", ()) or ()),
            "rdm_cor_terms": list(manual_spec.get("rdm_cor_terms", ()) or ()),
        },
        "random_diagnostics": dict(fit.get("random_parameter_diagnostics") or {}),
        "elapsed_seconds": float(time.time() - started),
    }
    return result, builder, fit


def run_rp_recovery(
    *,
    seeds: Sequence[int] = (75,),
    R_values: Sequence[int] = (20,),
    n: int = 90,
    output_path: Optional[str | Path] = None,
    quick: bool = True,
) -> pd.DataFrame:
    """Run fixed/independent/correlated RP-NB2 synthetic diagnostics.

    The default settings are a compact local diagnostic; pass the full issue
    settings (for example ``seeds=(0,1,2,3,4)`` and
    ``R_values=(200,500,1000)``) for a release/HPC receipt.
    """

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        frame = make_rp_dataset(seed=int(seed), n=int(n))
        specs = [
            (
                "RP-01_fixed_nb2",
                {
                    "fixed_terms": ["x", "z"],
                    "rdm_terms": [],
                    "rdm_cor_terms": [],
                    "dispersion": 1,
                    "zi_terms": [],
                },
            ),
            (
                "RP-02_independent_rp",
                {
                    "fixed_terms": ["x"],
                    "rdm_terms": ["z:normal"],
                    "rdm_cor_terms": [],
                    "dispersion": 1,
                    "zi_terms": [],
                },
            ),
            (
                "RP-03_correlated_rp",
                {
                    "fixed_terms": [],
                    "rdm_terms": [],
                    "rdm_cor_terms": ["x:normal", "z:normal"],
                    "dispersion": 1,
                    "zi_terms": [],
                },
            ),
        ]
        for R in R_values:
            for case, spec in specs:
                result, _builder, _fit = _fit_diagnostic(
                    frame,
                    spec,
                    family="nb",
                    R=int(R),
                    quick=quick,
                )
                rows.append(
                    {
                        "case": case,
                        "seed": int(seed),
                        "R": int(R),
                        "n_obs": int(len(frame)),
                        "synthetic": True,
                        **result,
                    }
                )
    table = pd.DataFrame(rows)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
    return table


def boundary_lrt_bootstrap(
    *,
    frame: pd.DataFrame,
    null_spec: Mapping[str, Any],
    alt_spec: Mapping[str, Any],
    R: int = 20,
    bootstrap_samples: int = 1,
    seed: int = 0,
    offset_col: Optional[str] = None,
    family: str = "nb",
) -> dict[str, Any]:
    """Lightweight parametric-bootstrap boundary-LR helper.

    Fits null and alternative specifications on the observed data and on
    synthetic datasets simulated from the fitted null NB2 model.  For
    ``bootstrap_samples=0`` the result reports the observed LR and the
    boundary-mixture p-value from :func:`metacountregressor.significance.boundary_lrt_pvalue`.
    The full RP boundary bootstrap requires many replicates; keep the default
    compact for local diagnostics and report the chosen B explicitly.
    """

    from .significance import boundary_lrt_pvalue

    assert_no_zero_inflation(null_spec)
    assert_no_zero_inflation(alt_spec)
    null_result, _null_builder, null_fit = _fit_diagnostic(
        frame, null_spec, family=family, R=R, offset_col=offset_col
    )
    alt_result, _alt_builder, alt_fit = _fit_diagnostic(
        frame, alt_spec, family=family, R=R, offset_col=offset_col
    )
    if null_fit is None or alt_fit is None:
        return {
            "status": "fit_unavailable",
            "null": null_result,
            "alt": alt_result,
        }
    ll_null = float(null_result["loglik"])
    ll_alt = float(alt_result["loglik"])
    lr = max(0.0, 2.0 * (ll_alt - ll_null))
    rng = np.random.default_rng(int(seed))
    boot_lrs: list[float] = []
    if bootstrap_samples > 0:
        # Simulate from the fitted null model and refit both specifications.
        data = null_fit["data"]
        spec = null_fit["spec"]
        params = np.asarray(null_fit["result"].params, dtype=float)
        from .main_hpc import build_eta, unpack_params, nb2_loglik

        blocks = unpack_params(params, spec)
        eta = build_eta(params, data, spec)
        if eta.ndim == 2:
            eta = eta[:, :, None]
        y_hat = np.asarray(data["y"])
        alpha = float(np.exp(np.clip(blocks["alpha"], -12.0, 12.0)))
        base_frame = frame.copy()
        for _b in range(int(bootstrap_samples)):
            mu = np.exp(np.clip(np.asarray(eta)[:, 0, 0], -20.0, 20.0))
            r = 1.0 / max(alpha, 1e-8)
            prob = r / (r + mu)
            sim_y = rng.negative_binomial(r, prob).astype(float)
            sim_frame = base_frame.copy()
            sim_frame["y"] = sim_y
            nr, _, nf = _fit_diagnostic(
                sim_frame, null_spec, family=family, R=R, offset_col=offset_col
            )
            ar, _, af = _fit_diagnostic(
                sim_frame, alt_spec, family=family, R=R, offset_col=offset_col
            )
            if nf is not None and af is not None:
                boot_lrs.append(
                    max(0.0, 2.0 * (float(ar["loglik"]) - float(nr["loglik"])))
                )
    p_boot = (
        float((1.0 + sum(v >= lr for v in boot_lrs)) / (1.0 + len(boot_lrs)))
        if boot_lrs
        else None
    )
    return {
        "status": "ok",
        "observed_lr": float(lr),
        "null_loglik": ll_null,
        "alt_loglik": ll_alt,
        "boundary_mixture_p": float(boundary_lrt_pvalue(lr)),
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_lrs": boot_lrs,
        "bootstrap_p": p_boot,
    }


# ---------------------------------------------------------------------------
# Phase 3: observed hard-braking proxy integration
# ---------------------------------------------------------------------------


def make_hb_proxy_dataset(
    *,
    seed: int = 75,
    n: int = 260,
    gamma: float = 0.8,
    overdispersion: float = 0.35,
) -> pd.DataFrame:
    """Synthetic crash panel with separate crash and telematics exposures."""

    rng = np.random.default_rng(int(seed))
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    crash_exposure = np.exp(rng.normal(0.0, 0.5, size=n))
    hb_exposure = np.exp(rng.normal(0.0, 0.6, size=n))
    # Zeros are genuine observed zero-HB events when coverage is positive.
    rate = np.exp(-1.2 + 0.3 * x1) * hb_exposure
    hard_braking = rng.poisson(rate).astype(float)
    hard_braking[0] = 0.0
    hb_exposure[0] = float(np.exp(0.4))
    # Missing telematics coverage is represented by missing H/E_H, not zero.
    missing_rows = np.arange(n - 8, n)
    coverage = np.ones(n, dtype=bool)
    coverage[missing_rows] = False
    hard_braking[missing_rows] = np.nan
    hb_exposure[missing_rows] = np.nan
    hb_proxy = np.full(n, np.nan, dtype=float)
    valid = coverage & np.isfinite(hard_braking) & np.isfinite(hb_exposure) & (hb_exposure > 0)
    hb_proxy[valid] = np.log1p(hard_braking[valid] / hb_exposure[valid])
    eta = (
        0.3
        + 0.35 * x1
        - 0.25 * x2
        + float(gamma) * np.nan_to_num(hb_proxy, nan=0.0)
        + np.log(crash_exposure)
    )
    alpha = float(overdispersion)
    r = 1.0 / alpha
    mu = np.exp(np.clip(eta, -20.0, 20.0))
    probability = r / (r + mu)
    y = rng.negative_binomial(r, probability).astype(float)
    return pd.DataFrame(
        {
            "ID": np.arange(n),
            "y": y,
            "x1": x1,
            "x2": x2,
            "crash_exposure": crash_exposure,
            "log_crash_exposure": np.log(crash_exposure),
            "hb_exposure": hb_exposure,
            "hard_braking": hard_braking,
            "hb_proxy": hb_proxy,
            "hb_coverage": coverage,
        }
    )


def _nb2_holdout_loglik(y: Any, mu: Any, log_alpha: float) -> float:
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)
    alpha = float(np.exp(np.clip(log_alpha, -12.0, 12.0)))
    r = 1.0 / alpha
    return float(
        np.sum(
            gammaln(y + r)
            - gammaln(r)
            - gammaln(y + 1.0)
            + r * np.log(r / (r + mu))
            + y * np.log(mu / (r + mu))
        )
    )


def _fit_predict_nb2(
    train: pd.DataFrame,
    test: pd.DataFrame,
    manual_spec: Mapping[str, Any],
    *,
    offset_col: str,
    R: int,
    quick: bool = True,
) -> dict[str, Any]:
    assert_no_zero_inflation(manual_spec)
    b = ExperimentBuilder(
        df=train, id_col="ID", y_col="y", offset_col=offset_col
    )
    fit = b.fit_manual_model(
        manual_spec=dict(manual_spec),
        model="nb",
        R=int(R),
        print_report=False,
        standardize=False,
        use_prefit_start=True,
        continuous_de_warm_start=False,
        use_slsqp=False,
        latent_fast_mode=quick,
    )
    params = np.asarray(fit["result"].params, dtype=float)
    spec = fit["spec"]
    pidx = fit["param_index"]
    disp_idx = pidx.get("dispersion")
    log_alpha = float(params[int(disp_idx)]) if disp_idx is not None else 0.0
    # Build the held-out frame without looking at held-out outcomes beyond
    # the final evaluation below.
    test_work = test.copy()
    if "y" not in test_work.columns:
        test_work["y"] = 0.0
    data_test, _spec_test = build_model_from_manual_spec(
        test_work,
        dict(manual_spec),
        id_col="ID",
        y_col="y",
        offset_col=offset_col,
        R=int(R),
        standardize=False,
    )
    pred = np.asarray(
        predict_model(jnp.asarray(params), data_test, _spec_test, level="population")
    ).reshape(-1)
    y_test = test["y"].to_numpy(dtype=float)
    loglik = _nb2_holdout_loglik(y_test, pred, log_alpha)
    mae = float(np.mean(np.abs(pred - y_test)))
    calibration = float(np.sum(y_test) / max(float(np.sum(pred)), 1e-12))
    top_n = max(1, int(math.ceil(0.1 * len(y_test))))
    top_idx = np.argsort(-pred, kind="mergesort")[:top_n]
    top_capture = float(np.sum(y_test[top_idx]) / max(float(np.sum(y_test)), 1e-12))
    coeffs = fit.get("params") or {}
    gamma_est = None
    for key, value in coeffs.items():
        if "hb_proxy" in str(key):
            gamma_est = float(value)
            break
    diagnostics = diagnose_predictions(
        y_test,
        pred,
        row_ids=test["ID"].tolist(),
        exposure=test["crash_exposure"].to_numpy(dtype=float)
        if "crash_exposure" in test.columns
        else None,
    )
    return {
        "status": "ok",
        "loglik_train": float(fit["summary"].get("loglik", float("nan"))),
        "bic_train": float(fit["summary"].get("bic", float("nan"))),
        "heldout_loglik": float(loglik),
        "heldout_mae": float(mae),
        "heldout_calibration": float(calibration),
        "heldout_top_decile_capture": float(top_capture),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "dispersion_alpha": float(np.exp(np.clip(log_alpha, -12.0, 12.0))),
        "gamma_estimate": gamma_est,
        "random_parameter_identified": bool(
            fit.get("random_parameter_identified", True)
        ),
        "max_prediction": float(diagnostics["max_prediction"]),
    }


def run_hb_proxy_integration(
    *,
    seed: int = 75,
    n: int = 260,
    gamma: float = 0.8,
    R: int = 20,
    output_path: Optional[str | Path] = None,
    quick: bool = True,
) -> pd.DataFrame:
    """Run synthetic M1/M2 and fixed/random/correlated HB proxy checks."""

    frame = make_hb_proxy_dataset(seed=seed, n=n, gamma=gamma)
    coverage = frame["hb_coverage"].to_numpy(dtype=bool)
    valid_rows = coverage & np.isfinite(frame["hb_proxy"].to_numpy(dtype=float))
    missing_rows = int((~coverage).sum())
    zero_hb_with_coverage = int(
        ((frame["hard_braking"].to_numpy(dtype=float) == 0.0) & coverage).sum()
    )
    # Split complete-coverage rows into train/test so M1 and M2 use identical
    # held-out observations.
    complete = frame.loc[valid_rows].reset_index(drop=True)
    rng = np.random.default_rng(int(seed) + 1)
    order = rng.permutation(len(complete))
    n_train = max(20, int(round(0.75 * len(complete))))
    train = complete.iloc[order[:n_train]].reset_index(drop=True)
    test = complete.iloc[order[n_train:]].reset_index(drop=True)
    rows: list[dict[str, Any]] = []

    cases = [
        (
            "M1_geometry_only",
            {
                "fixed_terms": ["x1", "x2"],
                "dispersion": 1,
                "zi_terms": [],
            },
        ),
        (
            "M2_hb_fixed",
            {
                "fixed_terms": ["x1", "x2", "hb_proxy"],
                "dispersion": 1,
                "zi_terms": [],
            },
        ),
        (
            "M2_hb_random_independent",
            {
                "fixed_terms": ["x1", "x2"],
                "rdm_terms": ["hb_proxy:normal"],
                "dispersion": 1,
                "zi_terms": [],
            },
        ),
        (
            "M2_hb_correlated_geometry",
            {
                "fixed_terms": ["x2"],
                "rdm_terms": [],
                "rdm_cor_terms": ["hb_proxy:normal", "x1:normal"],
                "dispersion": 1,
                "zi_terms": [],
            },
        ),
    ]
    for case, spec in cases:
        assert_no_zero_inflation(spec)
        try:
            result = _fit_predict_nb2(
                train,
                test,
                spec,
                offset_col="log_crash_exposure",
                R=int(R),
                quick=quick,
            )
        except Exception as exc:
            result = {
                "status": "fit_failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        rows.append(
            {
                "case": case,
                "synthetic": True,
                "family": "nb2",
                "offset": "log_crash_exposure",
                "proxy": "log1p(hard_braking / hb_exposure)",
                "separate_exposures": True,
                "missing_hb_rows_flagged": missing_rows,
                "zero_hb_with_positive_coverage_retained": zero_hb_with_coverage,
                **result,
            }
        )
    table = pd.DataFrame(rows)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
    return table
