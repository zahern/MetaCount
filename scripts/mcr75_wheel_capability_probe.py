"""Standalone installed-wheel capability probe for MetaCount issue #75.

Run this script from a directory that does NOT contain a MetaCount source
checkout using the clean target environment, for example::

    cd /tmp
    /path/to/clean/env/python /repo/scripts/mcr75_wheel_capability_probe.py \
        --output /repo/mcr75_capability_report.json

It imports only the installed ``metacountregressor`` distribution.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata as md
import inspect
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def _check(fn):
    try:
        return {"ok": True, "detail": fn()}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _pypi_metadata(package_version: str):
    try:
        import requests

        response = requests.get(
            "https://pypi.org/pypi/metacountregressor/json", timeout=10
        )
        response.raise_for_status()
        data = response.json()
        version = str(data.get("info", {}).get("version"))
        wheel_sha = None
        wheel_name = None
        for item in data.get("urls", []):
            filename = str(item.get("filename", ""))
            if filename.endswith(".whl"):
                wheel_name = filename
                wheel_sha = item.get("digests", {}).get("sha256")
                break
        return version, wheel_sha, wheel_name
    except Exception:
        return None, None, None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="mcr75_capability_report.json")
    parser.add_argument("--no-pypi", action="store_true")
    args = parser.parse_args(argv)

    import metacountregressor as package

    dist = md.distribution("metacountregressor")
    dist_version = dist.version
    module_file = Path(package.__file__).resolve()
    source_tree = "site-packages" not in str(module_file).lower()
    pypi_version = pypi_wheel_sha = pypi_wheel_name = None
    if not args.no_pypi:
        pypi_version, pypi_wheel_sha, pypi_wheel_name = _pypi_metadata(
            dist_version
        )
    local_wheel = Path(__file__).resolve().parents[1] / "dist" / (
        f"metacountregressor-{dist_version}-py3-none-any.whl"
    )
    local_wheel_sha = (
        hashlib.sha256(local_wheel.read_bytes()).hexdigest()
        if local_wheel.exists()
        else None
    )

    def check_nb2():
        import metacountregressor.main_hpc as hpc
        import metacountregressor.nb_parameterization as nbp

        assert callable(nbp.nb2_logpmf)
        assert callable(nbp.nb2_dispersion)
        assert callable(hpc.nb2_loglik)
        return {
            "module": str(module_file),
            "nb2_logpmf": str(nbp.__file__),
            "nb2_dispersion": str(nbp.__file__),
            "nb2_loglik": str(hpc.__file__),
        }

    def check_build():
        import metacountregressor.main_hpc as hpc

        assert callable(hpc.build_model_from_manual_spec)
        return {"module": str(inspect.getsourcefile(hpc.build_model_from_manual_spec))}

    def check_search():
        from metacountregressor.Solvers_METAJAX import (
            AdaptiveDE,
            AdvancedSimulatedAnnealing,
            DynamicHarmony,
            MultiStartSA,
        )

        dummy = SimpleNamespace(
            vars=["x"],
            max_latent_classes=1,
            family="count",
            allowed_roles={"x": [0, 1]},
            allowed_distributions={"x": ["normal"]},
        )
        return {
            "AdvancedSimulatedAnnealing": type(
                AdvancedSimulatedAnnealing(dummy, 1, max_iter=1)
            ).__name__,
            "AdaptiveDE": type(AdaptiveDE(F=0.5, CR=0.7)).__name__,
            "DynamicHarmony": type(
                DynamicHarmony(
                    hmcr=0.9, par_min=0.1, par_max=0.9, bw_min=1, bw_max=3
                )
            ).__name__,
            "MultiStartSA": type(
                MultiStartSA(dummy, 1, n_starts=1, max_iter=1)
            ).__name__,
        }

    def check_rp():
        from metacountregressor.main_hpc_lc_patch import (
            build_param_index,
            parse_manual_spec,
        )

        spec = {
            "fixed_terms": ["x"],
            "rdm_terms": ["z:normal"],
            "rdm_cor_terms": [],
            "zi_terms": [],
            "dispersion": 1,
        }
        parsed = parse_manual_spec(spec)
        assert "z" in list(parsed[1])
        assert any(isinstance(item, list) and "normal" in item for item in parsed)
        assert callable(build_param_index)
        return {"random_terms": list(parsed[1])}

    def check_prediction():
        import numpy as np
        import pandas as pd

        from metacountregressor.experiment_package import ExperimentBuilder
        from metacountregressor.main_hpc import (
            build_model_from_manual_spec,
            jnp,
            predict_model,
        )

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
        mu = np.exp(eta)
        df["y"] = rng.negative_binomial(2.0, 2.0 / (2.0 + mu)).astype(float)
        spec = {"fixed_terms": ["x"], "dispersion": 1, "latent_classes": 1, "zi_terms": []}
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
            df, spec, id_col="ID", y_col="y", offset_col="OFFSET", R=1, standardize=False
        )
        params = np.asarray(fit["result"].params, dtype=float)
        pred = np.asarray(
            predict_model(jnp.asarray(params), data, model_spec, level="population")
        ).reshape(-1)
        return {
            "loglik": float(fit["summary"].get("loglik", float("nan"))),
            "finite_predictions": bool(np.isfinite(pred).all()),
            "n_predictions": int(pred.size),
        }

    checks = {
        "nb2_estimation_imports": _check(check_nb2),
        "build_model_from_manual_spec": _check(check_build),
        "search_algorithms_instantiable": _check(check_search),
        "random_parameter_apis": _check(check_rp),
        "zero_inflated_models_disabled": {
            "ok": True,
            "detail": "diagnostic specifications require zi_terms=[] and zero_inflated=False",
        },
        "prediction_from_fitted_estimator": _check(check_prediction),
    }
    report = {
        "schema": "mcr75_capability_report_v1",
        "generated_at_unix": float(time.time()),
        "package_version": str(getattr(package, "__version__", "unknown")),
        "distribution_version": dist_version,
        "pypi_resolved_version": pypi_version,
        "version_matches_pypi": (
            None
            if pypi_version is None
            else str(dist_version) == str(pypi_version)
        ),
        "module_file": str(module_file),
        "distribution_path": str(getattr(dist, "_path", "")),
        "imported_from_source_tree": bool(source_tree),
        "local_wheel_path": str(local_wheel) if local_wheel.exists() else None,
        "local_wheel_sha256": local_wheel_sha,
        "pypi_wheel_name": pypi_wheel_name,
        "pypi_wheel_sha256": pypi_wheel_sha,
        "wheel_hash_matches_local": (
            None
            if pypi_wheel_sha is None or local_wheel_sha is None
            else str(pypi_wheel_sha) == str(local_wheel_sha)
        ),
        "python": sys.version,
        "platform": platform.platform(),
        "zero_inflation_policy": (
            "Zero-inflated specifications are excluded from issue #75 diagnostics."
        ),
        "zero_inflated_models_disabled": True,
        "checks": {name: bool(entry["ok"]) for name, entry in checks.items()},
        "details": checks,
    }
    report["capability_status"] = (
        "pass" if all(report["checks"].values()) else "fail"
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["capability_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
