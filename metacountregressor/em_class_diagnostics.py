"""Read-only latent-class EM diagnostics and multi-start provenance helpers.

Nothing in this module modifies posterior responsibilities, E-step weights or
model parameters.  The helpers classify EM termination from the existing EM
trace, summarise effective class occupancy, hash initial parameter vectors and
provide a typed exception for an all-failed multi-start experiment.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

EM_TERMINATION_STATUSES = (
    "CONVERGED",
    "MAX_ITER",
    "NUMERICAL_FAILURE",
    "EXCEPTION",
    "NOT_MEASURED",
)

GRADIENT_STATUSES = ("MEASURED", "NOT_MEASURED", "NONFINITE")


class EMAllStartsFailedError(RuntimeError):
    """Raised when every multi-start EM attempt is inadmissible."""

    def __init__(self, message: str, diagnostics: Mapping[str, Any]):
        super().__init__(message)
        self.diagnostics = dict(diagnostics)
        self.attempts = list(self.diagnostics.get("attempts", ()))
        self.receipts = self.attempts


def _jsonable(value: Any) -> Any:
    """Convert numpy/dataclass-like values to strict JSON-serialisable data."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    return str(value)


def _finite_float_or_none(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def initial_parameters_sha256(params: Any) -> str:
    """Stable SHA-256 fingerprint of an initial parameter vector."""
    array = np.ascontiguousarray(np.asarray(params, dtype=np.float64).reshape(-1))
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.astype("<f8", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def class_responsibility_diagnostics(
    responsibilities: Any,
    *,
    min_effective_share: float = 0.05,
) -> dict[str, Any]:
    """Summarise a posterior responsibility matrix without altering it."""
    tau = np.asarray(responsibilities, dtype=float)
    if tau.ndim != 2 or tau.shape[0] == 0 or tau.shape[1] < 2:
        raise ValueError("responsibilities must be a nonempty N x C matrix (C >= 2)")
    if not np.isfinite(tau).all() or (tau < 0).any() or (tau > 1).any():
        raise ValueError("responsibilities must be finite probabilities")
    if not np.allclose(tau.sum(axis=1), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("responsibility rows must sum to one")
    threshold = float(min_effective_share)
    if not np.isfinite(threshold) or threshold < 0 or threshold > 1:
        raise ValueError("min_effective_share must lie in [0,1]")
    counts = tau.sum(axis=0)
    shares = counts / tau.shape[0]
    hard = np.bincount(np.argmax(tau, axis=1), minlength=tau.shape[1])
    collapsed = [int(i) for i in np.flatnonzero(shares < threshold)]
    return {
        "n": int(tau.shape[0]),
        "n_classes": int(tau.shape[1]),
        "effective_counts": [float(v) for v in counts],
        "effective_class_sizes": [float(v) for v in counts],
        "effective_shares": [float(v) for v in shares],
        "effective_class_shares": [float(v) for v in shares],
        "hard_counts": [int(v) for v in hard],
        "min_effective_share": threshold,
        "collapsed_classes": collapsed,
        "near_empty_classes": collapsed,
        "has_collapse": bool(collapsed),
        "has_class_collapse": bool(collapsed),
    }


def classify_em_termination(
    trace: Optional[Sequence[Any]],
    *,
    max_iter: int,
    tol: float,
    params: Any = None,
    training_loglik: Optional[float] = None,
    gradient: Any = None,
    gradient_tol: float = 1e-3,
) -> dict[str, Any]:
    """Classify an EM run from its trace and optional numerical evidence.

    Existing ``fit_em`` and ``fit_em_squarem`` traces both store the outer
    iteration count implicitly as the trace length, the log-likelihood at
    index 3 and the absolute log-likelihood delta at index 4.  A returned
    parameter vector alone is never treated as proof of convergence: reaching
    ``max_iter`` is always ``MAX_ITER`` and a missing/unusable trace is
    ``NOT_MEASURED``.
    """
    max_iter_i = int(max_iter)
    tol_f = float(tol)
    if max_iter_i < 1:
        raise ValueError("max_iter must be a positive integer")
    if not math.isfinite(tol_f) or tol_f < 0:
        raise ValueError("tol must be a finite nonnegative number")

    if params is not None:
        try:
            param_array = np.asarray(params, dtype=float)
            params_finite = bool(param_array.size > 0 and np.isfinite(param_array).all())
            param_size = int(param_array.size)
            param_max_abs = (
                float(np.max(np.abs(param_array))) if params_finite else None
            )
        except (TypeError, ValueError):
            params_finite = False
            param_size = None
            param_max_abs = None
    else:
        params_finite = True
        param_size = None
        param_max_abs = None

    ll_finite = training_loglik is None or _finite_float_or_none(training_loglik) is not None
    trace_rows = list(trace) if trace is not None else []
    iterations = int(len(trace_rows))

    trace_lls: list[float] = []
    trace_deltas: list[float] = []
    trace_usable = True
    trace_numeric_failure = False
    for row in trace_rows:
        try:
            if len(row) < 5:
                trace_usable = False
                continue
            raw_ll = float(row[3])
            raw_delta = float(row[4])
            ll_value = _finite_float_or_none(raw_ll)
            delta_value = _finite_float_or_none(raw_delta)
        except Exception:
            trace_usable = False
            continue
        if ll_value is None or delta_value is None:
            trace_numeric_failure = True
            trace_usable = False
            continue
        trace_lls.append(ll_value)
        trace_deltas.append(abs(delta_value))

    final_delta_ll = trace_deltas[-1] if trace_deltas else None
    criterion_met = bool(
        trace_usable
        and final_delta_ll is not None
        and iterations < max_iter_i
        and final_delta_ll < tol_f
    )

    if not params_finite or not ll_finite or trace_numeric_failure:
        termination_reason = "NUMERICAL_FAILURE"
    elif iterations == 0 or not trace_usable:
        termination_reason = "NOT_MEASURED"
    elif iterations >= max_iter_i:
        termination_reason = "MAX_ITER"
    elif criterion_met:
        termination_reason = "CONVERGED"
    else:
        termination_reason = "NOT_MEASURED"

    gradient_status = "NOT_MEASURED"
    gradient_max_abs: Optional[float] = None
    stationary: Optional[bool] = None
    if gradient is not None:
        try:
            grad = np.asarray(gradient, dtype=float)
            if grad.size == 0 or not np.isfinite(grad).all():
                gradient_status = "NONFINITE"
            else:
                gradient_status = "MEASURED"
                gradient_max_abs = float(np.max(np.abs(grad)))
                stationary = bool(gradient_max_abs <= float(gradient_tol))
        except (TypeError, ValueError):
            gradient_status = "NONFINITE"

    objective_monotonic: Optional[bool] = None
    if len(trace_lls) >= 2:
        objective_monotonic = bool(
            all(b >= a - 1e-6 for a, b in zip(trace_lls[:-1], trace_lls[1:]))
        )
    elif len(trace_lls) == 1:
        objective_monotonic = True

    return {
        "termination_reason": termination_reason,
        "termination_statuses": list(EM_TERMINATION_STATUSES),
        "iterations": iterations,
        "max_iter": max_iter_i,
        "max_iter_hit": bool(iterations >= max_iter_i and iterations > 0),
        "tol": tol_f,
        "final_delta_ll": final_delta_ll,
        "convergence_criterion_met": criterion_met,
        "converged": bool(termination_reason == "CONVERGED"),
        "trace_usable": trace_usable,
        "objective_monotonic": objective_monotonic,
        "trace_loglik_start": trace_lls[0] if trace_lls else None,
        "trace_loglik_end": trace_lls[-1] if trace_lls else None,
        "params_finite": bool(params_finite),
        "param_size": param_size,
        "param_max_abs": param_max_abs,
        "gradient_status": gradient_status,
        "stationarity_status": gradient_status,
        "gradient_statuses": list(GRADIENT_STATUSES),
        "gradient_max_abs": gradient_max_abs,
        "gradient_tol": float(gradient_tol),
        "stationary": stationary,
    }


def serialise_model_spec(spec: Any) -> dict[str, Any]:
    """Return a JSON-serialisable dictionary of a ModelSpec-like object."""
    if hasattr(spec, "__dataclass_fields__"):
        data = {
            name: getattr(spec, name)
            for name in spec.__dataclass_fields__  # type: ignore[attr-defined]
        }
    elif isinstance(spec, Mapping):
        data = dict(spec)
    else:
        data = {
            name: getattr(spec, name)
            for name in dir(spec)
            if not name.startswith("_") and not callable(getattr(spec, name))
        }
    return _jsonable(data)


def model_spec_sha256(spec: Any) -> str:
    """Deterministic SHA-256 fingerprint of a serialisable model spec."""
    payload = json.dumps(
        serialise_model_spec(spec),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "EMAllStartsFailedError",
    "EM_TERMINATION_STATUSES",
    "GRADIENT_STATUSES",
    "classify_em_termination",
    "class_responsibility_diagnostics",
    "initial_parameters_sha256",
    "model_spec_sha256",
    "serialise_model_spec",
]
