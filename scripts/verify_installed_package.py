"""Smoke-test the installed wheel outside the repository.

Run this with the Python from the clean environment, from a directory outside
the checkout. It proves that the package resolves from ``site-packages`` and
that the public entry points for the supported model families import.
"""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import pandas as pd


def _check_install_location() -> None:
    import metacountregressor

    package_path = Path(metacountregressor.__file__).resolve()
    if package_path.name != "__init__.py":
        raise AssertionError(f"unexpected package file: {package_path}")
    if "site-packages" not in package_path.parts:
        raise AssertionError(f"package does not resolve from site-packages: {package_path}")
    checkout = os.environ.get("GITHUB_WORKSPACE")
    if checkout:
        checkout_path = Path(checkout).resolve()
        if checkout_path == package_path or checkout_path in package_path.parents:
            raise AssertionError(f"package resolves from the checkout: {package_path}")
    if not re.fullmatch(r"\d+\.\d+\.\d+", metacountregressor.__version__):
        raise AssertionError(f"bad version: {metacountregressor.__version__!r}")
    print(f"installed package: {package_path}")
    print(f"version: {metacountregressor.__version__}")


def _check_public_imports() -> None:
    from metacountregressor import (
        AFT_FAMILIES,
        PH_FAMILIES,
        AFTFitter,
        BayesianModel,
        BayesianModelError,
        CMFExperimentBuilder,
        DurationSearchProblem,
        ExperimentBuilder,
        HierarchicalCMFSpec,
        LinearSearchProblem,
        MultivariateCountRegressor,
        MultivariateSearchProblem,
        SurvivalModel,
        SurvivalSearchProblem,
        TemporalRandomParameterRegressor,
        build_bayesian_model,
        load_example_crash_data,
        load_example_duration_data,
        load_example_linear_data,
        make_synthetic_count_data,
        resolve_search_spec,
    )
    from metacountregressor.cmf_hierarchy import fit_fixed_cmf
    from metacountregressor.main_hpc import (
        CountModel,
        build_base_index,
        compute_standard_errors,
    )

    # Count: generate the tutorial data, not just import a symbol.
    frame = make_synthetic_count_data(n_obs=24, n_periods=2, seed=7)
    if len(frame) != 48:
        raise AssertionError(f"unexpected synthetic count rows: {len(frame)}")
    crash = load_example_crash_data()
    if crash.empty:
        raise AssertionError("example crash data is empty")

    # CMF, duration, linear and multivariate.
    for obj in (
        CMFExperimentBuilder,
        HierarchicalCMFSpec,
        fit_fixed_cmf,
        DurationSearchProblem,
        LinearSearchProblem,
        MultivariateCountRegressor,
        MultivariateSearchProblem,
        TemporalRandomParameterRegressor,
    ):
        if not callable(obj):
            raise AssertionError(f"not callable: {obj!r}")

    # Duration and linear example data.
    if load_example_duration_data().empty:
        raise AssertionError("example duration data is empty")
    if load_example_linear_data().empty:
        raise AssertionError("example linear data is empty")

    # Survival and latent class.
    for name, obj in (
        ("SurvivalModel", SurvivalModel),
        ("SurvivalSearchProblem", SurvivalSearchProblem),
        ("AFTFitter", AFTFitter),
    ):
        if not callable(obj):
            raise AssertionError(f"survival entry point is not callable: {name}")
    for name, families in (
        ("AFT_FAMILIES", AFT_FAMILIES),
        ("PH_FAMILIES", PH_FAMILIES),
    ):
        if not families:
            raise AssertionError(f"empty survival family set: {name}")
    if not callable(CMFExperimentBuilder.build_latent_class_evaluator):
        raise AssertionError("latent-class builder is not callable")

    # Tobit resolves through the same public compiler path. Build the PyMC
    # graph only when the optional Bayesian extra is installed.
    spec = {
        "family": "tobit",
        "model_spec": {
            "fixed_terms": ["x"],
            "dispersion": 0,
            "latent_classes": 1,
        },
    }
    resolved = resolve_search_spec(spec, family="tobit")
    if resolved["family"] != "tobit":
        raise AssertionError(f"tobit family was not resolved: {resolved!r}")
    if importlib.util.find_spec("pymc") is not None:
        compiled = build_bayesian_model(
            spec,
            df=pd.DataFrame({"y": [0.0, 1.5, 2.0, 3.5], "x": [0.1, 0.2, 0.3, 0.4]}),
            y_col="y",
        )
        if compiled.model is None:
            raise AssertionError("Bayesian compiler returned no model")
        print("Bayesian compiler: tobit graph built")
    else:
        try:
            build_bayesian_model(
                spec,
                df=pd.DataFrame({"y": [0.0, 1.5], "x": [0.1, 0.2]}),
                y_col="y",
            )
        except ImportError:
            print("Bayesian compiler: optional PyMC extra is not installed")
        except BayesianModelError as exc:
            raise AssertionError(f"tobit compiler failed before PyMC import: {exc}") from exc
        else:
            raise AssertionError("tobit compiler built without PyMC")

    # HPC-facing entry points stay importable from the wheel.
    for name, obj in (
        ("CountModel", CountModel),
        ("build_base_index", build_base_index),
        ("compute_standard_errors", compute_standard_errors),
        ("ExperimentBuilder", ExperimentBuilder),
        ("BayesianModel", BayesianModel),
    ):
        if not callable(obj):
            raise AssertionError(f"HPC/public entry point is not callable: {name}")
    print("public imports: count, CMF, duration, linear, Tobit, survival,")
    print("multivariate, latent-class, Bayesian compiler, HPC")


def main() -> int:
    _check_install_location()
    _check_public_imports()
    print("installed-wheel smoke test: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
