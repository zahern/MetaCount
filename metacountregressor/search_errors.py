"""Failure classification and diagnostics for model search.

Search loops must distinguish three kinds of failures:

* invalid model specifications detected before estimation,
* recoverable numerical estimation failures (non-finite likelihood,
  singular Hessian, non-convergence), and
* fatal environment/dependency failures (JAX or native libraries missing or
  broken).

Unexpected exceptions (``AttributeError``, ``TypeError``, ``IndexError``,
shape errors, ...) are never converted to a fitness penalty.  They propagate
to the caller with their original traceback.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import sys
import threading
import traceback
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

__all__ = [
    "InvalidSpecificationError",
    "NumericalEstimationError",
    "EnvironmentDependencyError",
    "FailureRecord",
    "SearchFailureTracker",
    "CATEGORY_INVALID_SPECIFICATION",
    "CATEGORY_NUMERICAL_ESTIMATION",
    "CATEGORY_ENVIRONMENT_DEPENDENCY",
    "EXPECTED_FAILURE_CATEGORIES",
    "classify_exception",
    "environment_error_from",
    "numerical_error_from",
    "invalid_error_from",
    "translate_estimation_exception",
    "expected_failure",
    "check_optimizer_convergence",
    "validate_specification",
    "failure_fingerprint",
    "candidate_fingerprint",
    "get_failure_tracker",
    "record_failure",
    "failure_penalty",
    "evaluate_safely",
    "attach_failure_diagnostics",
]


class InvalidSpecificationError(ValueError):
    """A candidate model specification is invalid before estimation starts."""


class NumericalEstimationError(RuntimeError):
    """Numerical estimation failed (non-finite likelihood/Hessian/non-convergence)."""


class EnvironmentDependencyError(RuntimeError):
    """JAX or a native dependency is unavailable or broken; search cannot continue."""


CATEGORY_INVALID_SPECIFICATION = "invalid_specification"
CATEGORY_NUMERICAL_ESTIMATION = "numerical_estimation"
CATEGORY_ENVIRONMENT_DEPENDENCY = "environment_dependency"

EXPECTED_FAILURE_CATEGORIES = (
    CATEGORY_INVALID_SPECIFICATION,
    CATEGORY_NUMERICAL_ESTIMATION,
)


def _short_exception_message(exc: BaseException, limit: int = 240) -> str:
    text = str(exc).strip()
    if text:
        text = text.splitlines()[0].strip()
    if not text:
        text = type(exc).__name__
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


def _normalize_fingerprint(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)


@dataclass(init=False)
class FailureRecord:
    """One repeated group of identical expected search failures."""

    category: str
    exception_type: str
    short_message: str
    fingerprint: Optional[str] = None
    count: int = 1

    def __init__(
        self,
        category: str,
        exception_type: Optional[str] = None,
        short_message: Optional[str] = None,
        fingerprint: Optional[str] = None,
        count: int = 1,
    ) -> None:
        if exception_type is None:
            exception_type = "Exception"
        if short_message is None:
            short_message = ""
        self.category = category
        self.exception_type = exception_type
        self.short_message = short_message
        self.fingerprint = _normalize_fingerprint(fingerprint)
        self.count = int(count)

    @property
    def effective_spec_fingerprint(self) -> Optional[str]:
        """Alias for :attr:`fingerprint` (effective-spec fingerprint if known)."""
        return self.fingerprint

    @property
    def message(self) -> str:
        return self.short_message

    @property
    def exception(self) -> str:
        return self.exception_type

    # Mapping-style access keeps diagnostics friendly to JSON/dict consumers
    # while attribute access remains available for structured use.
    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "effective_spec_fingerprint": self.fingerprint,
            "fingerprint": self.fingerprint,
            "exception_type": self.exception_type,
            "short_message": self.short_message,
            "count": int(self.count),
        }


def classify_exception(exc: BaseException) -> Optional[str]:
    """Return the expected failure category for *exc*, or ``None``."""
    if isinstance(exc, InvalidSpecificationError):
        return CATEGORY_INVALID_SPECIFICATION
    if isinstance(exc, NumericalEstimationError):
        return CATEGORY_NUMERICAL_ESTIMATION
    if isinstance(exc, EnvironmentDependencyError):
        return CATEGORY_ENVIRONMENT_DEPENDENCY
    return None


_ENV_NATIVE_MARKERS = (
    "dll load failed",
    "cannot open shared object",
    "cannot load library",
    "could not load library",
    "libcudart",
    "libcublas",
    "libcudnn",
    "libnccl",
    "libxla",
    "jaxlib",
    "xla_",
    "xlaextension",
    "cuda driver",
    "cuda driver library",
    "cudnn",
    "mkl",
    "libopenblas",
    "opencv",
    "shared object file",
)

def _dependency_install_hint(missing: Optional[str] = None) -> str:
    name = (missing or "").split(".")[0].lower()
    if name in {"jax", "jaxlib", "jaxopt"}:
        return "Install the backend with: pip install jax jaxlib jaxopt"
    if name == "numba":
        return "Install the optional engine with: pip install 'metacountregressor[numba]'"
    if name:
        return f"Install the missing dependency with: pip install {missing}"
    return "Install the JAX backend with: pip install jax jaxlib jaxopt"


def environment_error_from(
    exc: BaseException,
    *,
    context: str = "model search",
    dependency: Optional[str] = None,
) -> Optional[EnvironmentDependencyError]:
    """Return an actionable environment error for import/native failures."""
    if isinstance(exc, EnvironmentDependencyError):
        return exc

    if isinstance(exc, ImportError):
        missing = getattr(exc, "name", None)
        if not missing:
            msg = str(exc)
            marker = "No module named "
            if marker in msg:
                missing = msg.split(marker, 1)[1].strip().strip("'\"")
        hint = _dependency_install_hint(missing or dependency)
        dep = dependency or missing or "required dependency"
        return EnvironmentDependencyError(
            f"Missing dependency while {context}: {dep} could not be imported "
            f"({_short_exception_message(exc)}). {hint}."
        )

    if isinstance(exc, OSError):
        text = str(exc).lower()
        if any(marker in text for marker in _ENV_NATIVE_MARKERS):
            dep = dependency or "native"
            hint = _dependency_install_hint(dependency)
            return EnvironmentDependencyError(
                f"Native dependency failure while {context}: {_short_exception_message(exc)}. "
                f"Check the {dep} installation or reinstall a compatible build. {hint}."
            )

    return None


_NUMERICAL_MARKERS = (
    "nonfinite",
    "non-finite",
    "not finite",
    "nan detected",
    "objective is nan",
    "log-likelihood is nan",
    "loglik is nan",
    "did not converge",
    "failed to converge",
    "failed convergence",
    "non-convergence",
    "non-converged",
    "not converged",
    "maximum iterations",
    "max iterations",
    "maxiter",
    "iteration limit",
    "singular hessian",
    "singular matrix",
    "singular information",
    "hessian is singular",
    "hessian singular",
    "positive-definite",
    "positive definite",
    "invalid fit",
    "all random-parameter starts produced invalid fits",
    "optimization failed",
    "optimizer failed",
)


def numerical_error_from(
    exc: BaseException,
    *,
    context: str = "model estimation",
) -> Optional[NumericalEstimationError]:
    """Wrap recognisable numerical failures as ``NumericalEstimationError``.

    Only specific numerical failure types/messages are converted.  Ordinary
    programming errors (shape mismatches, attribute/type/index errors, ...)
    return ``None`` so the caller re-raises them unchanged.
    """
    if isinstance(exc, NumericalEstimationError):
        return exc

    # Import numpy lazily so search_errors remains importable without it.
    try:
        import numpy as _np
    except Exception:  # pragma: no cover
        _np = None
    lin_alg_error = getattr(_np.linalg, "LinAlgError", None) if _np is not None else None
    if lin_alg_error is not None and isinstance(exc, lin_alg_error):
        return NumericalEstimationError(
            f"Singular matrix/Hessian during {context}: {_short_exception_message(exc)}"
        )
    if isinstance(exc, (FloatingPointError, OverflowError, ZeroDivisionError)):
        return NumericalEstimationError(
            f"Floating-point failure during {context}: {_short_exception_message(exc)}"
        )

    if isinstance(exc, (RuntimeError, ValueError)):
        text = str(exc).lower()
        if any(marker in text for marker in _NUMERICAL_MARKERS):
            return NumericalEstimationError(
                f"Numerical estimation failure during {context}: {_short_exception_message(exc)}"
            )

    return None


_INVALID_SPEC_MARKERS = (
    "unknown model",
    "unknown zero-inflated model",
    "appears under multiple roles",
    "multiple roles",
    "non-identified",
    "non identified",
    "grouped effects require",
    "requires group_id_col",
    "zero-inflated model",
    "invalid model specification",
    "invalid specification",
    "wrong number of levels",
    "must be a positive integer",
    "dispersion must be in",
    "at least one variable",
    "no variables selected",
)


def invalid_error_from(
    exc: BaseException,
    *,
    context: str = "model specification",
) -> Optional[InvalidSpecificationError]:
    """Wrap recognisable specification errors as ``InvalidSpecificationError``."""
    if isinstance(exc, InvalidSpecificationError):
        return exc
    if isinstance(exc, (ValueError, KeyError)):
        text = str(exc).lower()
        if any(marker in text for marker in _INVALID_SPEC_MARKERS):
            return InvalidSpecificationError(
                f"Invalid model specification during {context}: {_short_exception_message(exc)}"
            )
    return None


def translate_estimation_exception(
    exc: BaseException,
    *,
    context: str = "model estimation",
    dependency: Optional[str] = None,
) -> BaseException:
    """Translate known failure kinds; return *exc* unchanged for unexpected errors."""
    if isinstance(
        exc,
        (InvalidSpecificationError, NumericalEstimationError, EnvironmentDependencyError),
    ):
        return exc

    env = environment_error_from(exc, context=context, dependency=dependency)
    if env is not None:
        return env

    invalid = invalid_error_from(exc, context=context)
    if invalid is not None:
        return invalid

    numerical = numerical_error_from(exc, context=context)
    if numerical is not None:
        return numerical

    return exc


def expected_failure(
    exc: BaseException,
    *,
    context: str = "model search",
    dependency: Optional[str] = None,
) -> Optional[BaseException]:
    """Translate *exc* to a recoverable failure, or return None.

    Environment failures raise :class:`EnvironmentDependencyError`.  Unexpected
    exceptions return ``None`` so the caller re-raises the original exception
    with its traceback.
    """
    translated = translate_estimation_exception(
        exc, context=context, dependency=dependency
    )
    if isinstance(translated, EnvironmentDependencyError):
        raise translated from (exc if translated is not exc else None)
    if isinstance(translated, (InvalidSpecificationError, NumericalEstimationError)):
        if translated is exc:
            # Clone only to avoid a self-referential exception cause when
            # callers chain ``raise expected from exc``; keep the traceback.
            translated = type(exc)(str(exc))
        else:
            translated.__cause__ = exc
        if exc.__traceback__ is not None:
            translated = translated.with_traceback(exc.__traceback__)
        return translated
    return None


def check_optimizer_convergence(
    result: Any,
    *,
    maxiter: int,
    tol: float,
    context: str,
    subject: Optional[str] = None,
    check_maxiter: bool = True,
) -> None:
    """Raise ``NumericalEstimationError`` for a non-converged optimizer state.

    The rule is shared by count, latent-class and survival fits: reject a
    non-finite gradient norm, an explicit ``success=False``, and an
    iteration-limit stop whose gradient norm is still above
    ``max(tol * 10, 1.0)``.
    """
    state = getattr(result, "state", None)
    if state is None:
        return
    subject = subject or "optimizer"

    err = getattr(state, "error", None)
    err_val = None
    if err is not None:
        try:
            import numpy as _np
        except Exception:  # pragma: no cover
            _np = None
        if _np is not None:
            try:
                err_arr = _np.asarray(err, dtype=float).reshape(-1)
                err_val = float(err_arr[0]) if err_arr.size else None
            except Exception:
                err_val = None
        if err_val is not None and not bool(_np.isfinite(err_val)):
            raise NumericalEstimationError(
                f"non-finite optimizer gradient norm after {context}"
            )

    success = getattr(state, "success", None)
    if success is not None and not bool(success):
        raise NumericalEstimationError(
            f"{subject} reported non-convergence (success=False)"
        )

    iter_num = getattr(state, "iter_num", None)
    if (
        check_maxiter
        and iter_num is not None
        and err_val is not None
        and int(iter_num) >= int(maxiter)
        and err_val > max(float(tol) * 10.0, 1.0)
    ):
        raise NumericalEstimationError(
            f"{subject} reached max iterations ({iter_num}) without convergence; "
            f"gradient norm={err_val:.3g}"
        )


def validate_specification(
    spec_dict: Any,
    *,
    group_id_col: Optional[str] = None,
) -> None:
    """Validate a decoded/manual specification before any estimator call.

    Raises :class:`InvalidSpecificationError` with a concise reason.  This is
    deliberately structural only: it does not touch the data or estimator.
    """
    if spec_dict is None:
        raise InvalidSpecificationError("Invalid model specification: no specification")
    if not isinstance(spec_dict, Mapping):
        raise InvalidSpecificationError(
            f"Invalid model specification: expected a mapping, got {type(spec_dict).__name__}"
        )

    list_fields = (
        "fixed_terms",
        "rdm_terms",
        "rdm_cor_terms",
        "grouped_terms",
        "hetro_in_means",
        "hetro_in_variances",
        "zi_terms",
        "membership_terms",
    )
    for field in list_fields:
        value = spec_dict.get(field, [])
        if value is not None and not isinstance(value, (list, tuple, set)):
            raise InvalidSpecificationError(
                f"Invalid model specification: {field} must be a list, "
                f"got {type(value).__name__}"
            )

    def _base(term: Any) -> str:
        return str(term).split(":")[0].strip()

    role_lists = (
        ("fixed_terms", "fixed"),
        ("rdm_terms", "random"),
        ("rdm_cor_terms", "correlated_random"),
        ("grouped_terms", "grouped"),
        ("hetro_in_means", "heterogeneity_means"),
        ("hetro_in_variances", "heterogeneity_variances"),
        ("zi_terms", "zero_inflation"),
    )
    roles: dict[str, set[str]] = {}
    for field, role in role_lists:
        for term in spec_dict.get(field, []) or []:
            roles.setdefault(_base(term), set()).add(role)
    clashes = {v: sorted(rs) for v, rs in roles.items() if len(rs) > 1}
    if clashes:
        raise InvalidSpecificationError(
            "Non-identified model specification: variable(s) appear under "
            "multiple roles: "
            + ", ".join(f"{v!r} -> {rs}" for v, rs in clashes.items())
        )

    grouped = spec_dict.get("grouped_terms", []) or []
    effective_group_col = group_id_col or spec_dict.get("group_id_col")
    if grouped and not effective_group_col:
        raise InvalidSpecificationError(
            "Invalid model specification: grouped effects require group_id_col"
        )

    try:
        latent = int(spec_dict.get("latent_classes", 1))
    except (TypeError, ValueError) as exc:
        raise InvalidSpecificationError(
            "Invalid model specification: latent_classes must be a positive integer"
        ) from exc
    if latent < 1:
        raise InvalidSpecificationError(
            "Invalid model specification: latent_classes must be a positive integer"
        )

    try:
        dispersion = float(spec_dict.get("dispersion", 0))
    except (TypeError, ValueError) as exc:
        raise InvalidSpecificationError(
            "Invalid model specification: dispersion must be 0 or 1"
        ) from exc
    if dispersion < 0 or dispersion not in (0.0, 1.0):
        raise InvalidSpecificationError(
            "Invalid model specification: dispersion must be 0 or 1"
        )

    model = spec_dict.get("model")
    allowed_models = {
        "poisson",
        "nb",
        "nb1",
        "nb2",
        "lognormal",
        "gaussian",
        "tobit",
        "weibull",
        "loglogistic",
        "weibull_ph",
    }
    if model is not None:
        if str(model) not in allowed_models:
            raise InvalidSpecificationError(
                f"Invalid model specification: unknown model {model!r}"
            )
        if (spec_dict.get("zi_terms") or []).__len__() > 0 and str(model) not in {
            "poisson",
            "nb",
            "nb1",
            "nb2",
        }:
            raise InvalidSpecificationError(
                f"Invalid model specification: zero-inflation is not supported "
                f"for model {model!r}"
            )


def failure_fingerprint(value: Any) -> Optional[str]:
    """Return a short deterministic fingerprint for a spec/decision value."""
    if value is None:
        return None
    if isinstance(value, str):
        raw = value
    else:
        try:
            raw = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
        except Exception:
            raw = repr(value)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class SearchFailureTracker:
    """Aggregate identical expected failures and provide diagnostics."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[tuple[str, str, str], FailureRecord] = {}
        self._order: list[tuple[str, str, str]] = []
        self._reported: dict[tuple[str, str, str], int] = {}
        self.total = 0

    def record(
        self,
        exc: Optional[BaseException] = None,
        *,
        category: Optional[str] = None,
        fingerprint: Any = None,
        short_message: Optional[str] = None,
        exception_type: Optional[str] = None,
        detail: Optional[str] = None,
        context: str = "model search",
    ) -> FailureRecord:
        """Record one expected failure, grouping identical ones together."""
        if exc is not None:
            cat = category or classify_exception(exc)
            if cat is None:
                num = numerical_error_from(exc, context=context)
                if num is not None:
                    exc = num
                    cat = CATEGORY_NUMERICAL_ESTIMATION
                else:
                    inv = invalid_error_from(exc, context=context)
                    if inv is not None:
                        exc = inv
                        cat = CATEGORY_INVALID_SPECIFICATION
            if cat == CATEGORY_ENVIRONMENT_DEPENDENCY:
                raise EnvironmentDependencyError(str(exc))
            if cat is None:
                raise ValueError(
                    f"Unexpected {type(exc).__name__} cannot be recorded as an expected search failure"
                )
            exc_type = exception_type or type(exc).__name__
            short = short_message or _short_exception_message(exc)
            if detail is None:
                detail = "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                )
        else:
            if category not in EXPECTED_FAILURE_CATEGORIES:
                raise ValueError(f"Unknown or fatal failure category: {category!r}")
            exc_type = exception_type or "Exception"
            short = short_message or "unknown failure"
            cat = category
            if detail is None:
                detail = f"{exc_type}: {short}"

        fp = _normalize_fingerprint(fingerprint)
        with self._lock:
            rec = self._accumulate_record(cat, exc_type, short, fp, 1)
            logger.debug(
                "Search failure [%s] %s: %s (fingerprint=%s, count=%d)\n%s",
                cat,
                exc_type,
                short,
                rec.fingerprint,
                rec.count,
                detail,
            )
            return rec

    def _accumulate_record(
        self,
        category: str,
        exception_type: str,
        short_message: str,
        fingerprint: Optional[str],
        count: int,
    ) -> FailureRecord:
        """Add *count* to a grouped record while the caller holds the lock."""
        key = (category, exception_type, short_message)
        rec = self._records.get(key)
        if rec is None:
            rec = FailureRecord(
                category=category,
                exception_type=exception_type,
                short_message=short_message,
                fingerprint=fingerprint,
                count=count,
            )
            self._records[key] = rec
            self._order.append(key)
        else:
            rec.count += count
            if rec.fingerprint is None and fingerprint is not None:
                rec.fingerprint = fingerprint
        self.total += count
        return rec

    def records(self) -> list[FailureRecord]:
        with self._lock:
            return [
                FailureRecord(
                    category=self._records[k].category,
                    exception_type=self._records[k].exception_type,
                    short_message=self._records[k].short_message,
                    fingerprint=self._records[k].fingerprint,
                    count=self._records[k].count,
                )
                for k in self._order
            ]

    def counts(self, *, include_zero: bool = False) -> dict[str, int]:
        out: dict[str, int] = {}
        if include_zero:
            for cat in (
                CATEGORY_INVALID_SPECIFICATION,
                CATEGORY_NUMERICAL_ESTIMATION,
                CATEGORY_ENVIRONMENT_DEPENDENCY,
            ):
                out[cat] = 0
        with self._lock:
            for key in self._order:
                rec = self._records[key]
                out[rec.category] = out.get(rec.category, 0) + int(rec.count)
        return out

    @staticmethod
    def _format_record(record: FailureRecord) -> str:
        return (
            f"[search failures] {record.category}: {record.exception_type}: "
            f"{record.short_message} (x{record.count})"
        )

    def summary_lines(self) -> list[str]:
        return [self._format_record(rec) for rec in self.records()]

    def summarize(
        self,
        *,
        stream: Any = None,
        force: bool = False,
        print_summary: bool = True,
    ) -> list[str]:
        """Print one console line per repeated failure group (new/changed only)."""
        lines: list[str] = []
        pending: list[tuple[tuple[str, str, str], int]] = []
        with self._lock:
            for key in self._order:
                rec = self._records[key]
                previous = self._reported.get(key)
                if force or previous != rec.count:
                    lines.append(self._format_record(rec))
                    pending.append((key, rec.count))
        if print_summary and lines:
            out = stream if stream is not None else sys.stdout
            for line in lines:
                print(line, file=out)
        with self._lock:
            for key, count in pending:
                self._reported[key] = count
        return lines

    def diagnostics(self) -> dict[str, Any]:
        records = self.records()
        return {
            "failure_counts": self.counts(),
            "failures": [r.to_dict() for r in records],
            "total_failures": int(self.total),
        }

    def __getstate__(self) -> dict[str, Any]:
        with self._lock:
            return {
                "_records": copy.deepcopy(self._records),
                "_order": list(self._order),
                "_reported": dict(self._reported),
                "total": int(self.total),
            }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._lock = threading.RLock()
        self.__dict__.update(state)

    def merge_records(self, records: Sequence[Any]) -> None:
        """Merge failure records from another process without losing counts."""
        with self._lock:
            for item in records or ():
                if isinstance(item, Mapping):
                    category = item.get("category")
                    exception_type = item.get("exception_type") or "Exception"
                    short_message = item.get("short_message") or "unknown failure"
                    fingerprint = _normalize_fingerprint(item.get("fingerprint"))
                    count = int(item.get("count", 1))
                else:
                    category = getattr(item, "category", None)
                    exception_type = getattr(item, "exception_type", None) or "Exception"
                    short_message = getattr(item, "short_message", None) or "unknown failure"
                    fingerprint = _normalize_fingerprint(
                        getattr(item, "fingerprint", None)
                    )
                    count = int(getattr(item, "count", 1))
                if category not in EXPECTED_FAILURE_CATEGORIES:
                    raise ValueError(
                        f"Unknown or fatal failure category: {category!r}"
                    )
                if count <= 0:
                    continue
                self._accumulate_record(
                    category,
                    exception_type,
                    short_message,
                    fingerprint,
                    count,
                )

    def reset(self) -> None:
        with self._lock:
            self._records.clear()
            self._order.clear()
            self._reported.clear()
            self.total = 0


def get_failure_tracker(obj: Any) -> Optional[SearchFailureTracker]:
    """Return the tracker attached to *obj* (creating one when possible)."""
    if obj is None:
        return None
    if isinstance(obj, SearchFailureTracker):
        return obj
    tracker = getattr(obj, "failure_tracker", None)
    if tracker is None:
        tracker = SearchFailureTracker()
        setattr(obj, "failure_tracker", tracker)
        return tracker
    if isinstance(tracker, SearchFailureTracker):
        return tracker
    raise TypeError(
        f"failure_tracker on {type(obj).__name__} must be a SearchFailureTracker, "
        f"got {type(tracker).__name__}"
    )


def candidate_fingerprint(evaluator: Any, decision: Any = None) -> Optional[str]:
    """Fingerprint the effective specification if available, else the decision."""
    if evaluator is not None:
        try:
            sig_fn = getattr(evaluator, "structural_signature", None)
            build_spec = getattr(evaluator, "build_spec", None)
            if callable(sig_fn) and callable(build_spec):
                spec = build_spec(decision)
                if spec is not None:
                    return failure_fingerprint(sig_fn(spec))
        except Exception:
            pass
    if decision is not None:
        try:
            if hasattr(decision, "tolist"):
                decision = decision.tolist()
            return failure_fingerprint(decision)
        except Exception:
            return failure_fingerprint(repr(decision))
    return None


def record_failure(
    obj: Any,
    exc: BaseException,
    *,
    decision: Any = None,
    fingerprint: Any = None,
    context: str = "model search",
) -> Optional[FailureRecord]:
    """Record an expected failure on *obj*'s tracker, if one is available."""
    tracker = get_failure_tracker(obj)
    if tracker is None:
        return None
    if fingerprint is None and decision is not None:
        fingerprint = candidate_fingerprint(obj, decision)
    return tracker.record(exc, fingerprint=fingerprint, context=context)


def failure_penalty(evaluator: Any, *, penalty: Any = None) -> Any:
    """Penalty returned for a failed candidate, matching evaluator mode."""
    if penalty is not None:
        return penalty
    mode = getattr(evaluator, "mode", "single")
    if mode == "multi":
        return [1e12, 1e12]
    return 1e12


def _failure_penalty_value(evaluator: Any, penalty: Any = None) -> Any:
    pen = failure_penalty(evaluator, penalty=penalty)
    if isinstance(pen, list):
        try:
            import numpy as _np

            return _np.asarray(pen, dtype=float)
        except Exception:  # pragma: no cover
            return pen
    return pen


def _fitness_is_finite(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, Mapping):
        return True
    import numpy as _np

    arr = _np.asarray(value, dtype=float)
    return bool(_np.all(_np.isfinite(arr)))


def evaluate_safely(
    evaluator: Any,
    decision: Any,
    *,
    tracker: Any = None,
    penalty: Any = None,
    context: str = "search evaluation",
) -> Any:
    """Call ``evaluator.fitness(decision)`` and apply failure policy.

    Expected failures and non-finite fitness values are recorded and mapped to
    the evaluator's penalty.  Environment failures raise
    ``EnvironmentDependencyError``; all other errors propagate unchanged.
    """
    target = tracker if tracker is not None else evaluator
    fp = candidate_fingerprint(evaluator, decision)
    try:
        value = evaluator.fitness(decision)
    except Exception as exc:
        expected = expected_failure(exc, context=context)
        if expected is None:
            raise
        record_failure(
            target, expected, decision=decision, fingerprint=fp, context=context
        )
        return _failure_penalty_value(evaluator, penalty=penalty)

    if not _fitness_is_finite(value):
        exc = NumericalEstimationError(
            f"non-finite fitness value returned by evaluator: {value!r}"
        )
        record_failure(
            target, exc, decision=decision, fingerprint=fp, context=context
        )
        return _failure_penalty_value(evaluator, penalty=penalty)
    return value


def attach_failure_diagnostics(
    result: Any,
    evaluator: Any = None,
    *,
    trackers: Optional[Sequence[Any]] = None,
    summarize: bool = True,
    stream: Any = None,
) -> Any:
    """Attach failure counts/records to a search result dict and print summary."""
    if not isinstance(result, dict):
        return result
    collected = []
    candidates = []
    if trackers:
        candidates.extend(trackers)
    if evaluator is not None:
        candidates.append(evaluator)
    for obj in candidates:
        tr = get_failure_tracker(obj)
        if tr is not None and tr not in collected:
            collected.append(tr)
    if not collected:
        return result

    counts: dict[str, int] = {}
    record_objs: list[FailureRecord] = []
    total = 0
    for tr in collected:
        for cat, n in tr.counts().items():
            counts[cat] = counts.get(cat, 0) + int(n)
        record_objs.extend(tr.records())
        total += int(tr.total)
    if summarize:
        for tr in collected:
            tr.summarize(stream=stream, print_summary=True)
    diagnostics = {
        "failure_counts": counts,
        "failures": [rec.to_dict() for rec in record_objs],
        "total_failures": total,
        "summary": [ln for tr in collected for ln in tr.summary_lines()],
    }
    result["failure_counts"] = counts
    result["failures"] = record_objs
    result["failure_diagnostics"] = diagnostics
    return result
