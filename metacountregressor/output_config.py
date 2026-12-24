from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class SearchOutputConfig:
    output_dir: str = "results"
    experiment_name: str = "experiment"
    search_description: str = ""
    save_json: bool = True
    # Best-so-far checkpointing during the search (release valve for walltime
    # kills): write the incumbent decision vector + score every N SA
    # generations. 0 disables checkpointing. The file is written atomically
    # (tmp + os.replace) so a kill mid-write never corrupts it, and a later
    # run can warm-start from it via init_solutions=[checkpoint["best_decision"]].
    checkpoint_every: int = 0
    checkpoint_name: str = ""   # defaults to "{experiment_name}_checkpoint.json"


def checkpoint_path(config: SearchOutputConfig) -> Path:
    name = config.checkpoint_name or f"{config.experiment_name}_checkpoint.json"
    return Path(config.output_dir) / name


def save_search_checkpoint(
    config: SearchOutputConfig,
    payload: dict[str, Any],
) -> Path:
    """Atomically write the best-so-far checkpoint for a running search.

    Unlike ``save_search_result`` (one timestamped file at the end of a run),
    this overwrites a single well-known file during the search so that a
    walltime kill / OOM leaves a resumable incumbent behind. The payload is
    normalised the same way as the final result JSON.
    """
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_path(config)

    body = {
        "config": asdict(config),
        "timestamp_iso": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "checkpoint": _normalize(payload),
    }
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(body, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return target


def _normalize(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if hasattr(value, "__dict__"):
        return _normalize(vars(value))
    return value


def save_search_result(
    result: dict[str, Any],
    config: SearchOutputConfig,
    family: str,
    algorithm: str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write the search result JSON.

    `metadata` is an optional dict for run context that isn't part of
    `result` itself -- e.g. hyperparameters actually used, candidate
    variable names, objective/criterion name(s), elapsed wall time, and
    train/test split details. Callers (ExperimentBuilder.run()) populate
    this from what they already have on hand; the field is additive and
    backward compatible (old payloads without it still parse fine).
    """
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = output_dir / f"{config.experiment_name}_{family}_{algorithm}_{timestamp}.json"

    payload = {
        "config": asdict(config),
        "family": family,
        "algorithm": algorithm,
        "metadata": _normalize(metadata or {}),
        "result": _normalize(result),
    }
    if isinstance(result, dict) and "final_model" in result:
        payload["result"]["final_model"] = _to_json(result["final_model"])
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# The fitted final model: record, save, reopen
# ---------------------------------------------------------------------------

FINAL_MODEL_SCHEMA = 1
#: A refit whose next Newton step would still raise the log-likelihood by more
#: than this has not converged.
CONVERGENCE_TOLERANCE = 0.01


def _package_version() -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("metacountregressor")
    except PackageNotFoundError:
        return None


def failed_model_record(error: Any) -> dict[str, Any]:
    """Record of a final refit that produced no model."""
    return {"schema": FINAL_MODEL_SCHEMA, "status": "failed", "error": str(error)}


def final_model_record(params, objective, data, spec, manual_spec, table,
                       summary_text="", draws=None) -> dict[str, Any]:
    """Everything needed to reopen, reprint and check a fitted model.

    Holds the optimiser's vector and covariance as well as the reported ones,
    so either can be recomputed.  ``status`` is ``"ok"``, ``"not converged"``
    or ``"failed"`` (non-finite likelihood).
    """
    import jax
    import jax.numpy as jnp

    params = np.asarray(params, dtype=float)
    loglik = float(-objective(jnp.asarray(params)))
    record: dict[str, Any] = {
        "schema": FINAL_MODEL_SCHEMA,
        "status": "ok",
        "error": None,
        "package_version": _package_version(),
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": spec.model,
        "latent_classes": int(getattr(spec, "latent_classes", 1) or 1),
        "manual_spec": manual_spec,
        "draws": draws or {},
        "scaler": dict(data.get("scaler") or {}),
        "raw_parameters": params,
        "loglik": loglik,
        "summary_text": summary_text,
    }
    if not np.isfinite(loglik) or not np.isfinite(params).all():
        record.update(status="failed", error="non-finite likelihood or parameters")
        return record

    if hasattr(table, "columns"):
        details = table.attrs["report"]
        gradient = np.asarray(jax.grad(objective)(jnp.asarray(params)), dtype=float)
        covariance = np.asarray(details.raw_covariance, dtype=float)
        usable = np.isfinite(np.diag(covariance))
        step = gradient[usable]
        gain = 0.5 * float(step @ covariance[np.ix_(usable, usable)] @ step)
        record.update(
            parameter_names=list(table["Parameter"]),
            raw_covariance=covariance,
            parameters=table.to_dict("list"),
            covariance=details.covariance,
            random_effects=details.random_effects.to_dict("list"),
            zero_inflation_constant=details.zero_inflation_constant,
            fit_stats=dict(table.attrs.get("fit_stats") or {}),
            convergence={"max_abs_gradient": float(np.abs(gradient).max()),
                         "expected_loglik_gain": gain},
        )
        if not gain <= CONVERGENCE_TOLERANCE:
            record["status"] = "not converged"
    elif isinstance(table, dict):               # latent-class report
        record["fit_stats"] = dict(table)
    return record


def _to_json(value: Any) -> Any:
    """JSON-safe copy: arrays to lists, non-finite numbers to null."""
    import pandas as pd

    if isinstance(value, pd.DataFrame):
        return {"__dataframe__": True, "index": _to_json(value.index.tolist()),
                "columns": [str(c) for c in value.columns],
                "data": _to_json(value.to_numpy())}
    if isinstance(value, dict):
        return {str(k): _to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json(v) for v in value]
    if isinstance(value, np.ndarray) or type(value).__module__.startswith("jax"):
        return _to_json(np.asarray(value).tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_fit(fit: dict[str, Any], path: str | os.PathLike) -> Path:
    """Save a fitted model as JSON; reopen it with :func:`load_fit`.

    ``fit`` is the result of ``ExperimentBuilder.fit_manual_model()`` or the
    ``final_model`` entry of a search result.  A failed fit raises
    ``ValueError`` and writes nothing.
    """
    record = fit.get("final_model", fit)
    if "raw_parameters" not in record or record.get("status") == "failed":
        raise ValueError("There is no fitted model to save: "
                         f"{record.get('error') or 'no final_model record'}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(_to_json(record), indent=2, allow_nan=False),
                         encoding="utf-8")
    os.replace(temporary, target)
    return target


def load_fit(path: str | os.PathLike) -> dict[str, Any]:
    """Reopen a model written by :func:`save_fit` or by a search.

    Printing the result gives the original report.  ``params``, ``bse`` and
    ``pvalues`` are named mappings, ``coef_table`` and ``random_effects`` are
    DataFrames, and ``final_model`` is the full record.
    """
    import pandas as pd

    try:
        from .experiment_package import FitResult
    except ImportError:
        from experiment_package import FitResult

    record = json.loads(Path(path).read_text(encoding="utf-8"))
    record = record.get("result", record)
    record = record.get("final_model", record)
    if record.get("schema") != FINAL_MODEL_SCHEMA:
        raise ValueError(f"{path} does not hold a saved final model.")
    if record["status"] == "failed" or "raw_parameters" not in record:
        raise ValueError(f"The saved refit has no model (status "
                         f"{record['status']!r}): {record.get('error')}")

    def array(value):
        return np.array(value, dtype=float)     # null becomes NaN

    def table(columns):
        return pd.DataFrame({
            name: values if name in {"Parameter", "Distribution", "Inference"}
            else array(values) for name, values in columns.items()})

    for key in ("raw_parameters", "raw_covariance", "covariance"):
        if key in record:
            record[key] = array(record[key])
    scores = (record.get("manual_spec") or {}).get("gse_scores")
    if isinstance(scores, dict):
        scores = pd.DataFrame(scores["data"], index=scores["index"],
                              columns=scores["columns"])
    elif scores is not None:
        scores = array(scores)
    if scores is not None:
        record["manual_spec"]["gse_scores"] = scores

    out = {"final_model": record, "manual_spec": record["manual_spec"],
           "summary": record.get("fit_stats", {}),
           "_summary_text": record["summary_text"]}
    if "parameters" in record:
        coefficients = table(record["parameters"])
        estimate = ("Estimate (PARTE)" if "Estimate (PARTE)" in coefficients
                    else "Estimate")
        names = list(coefficients["Parameter"])
        out.update(
            coef_table=coefficients, coefficient_names=names,
            random_effects=table(record["random_effects"]),
            **{key: dict(zip(names, coefficients[column])) for key, column in (
                ("params", estimate), ("bse", "Std.Err"),
                ("tvalues", "z-value"), ("pvalues", "p-value"))})
    return FitResult(out)
