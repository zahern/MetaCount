"""Solver/family dispatch tests (copilot, Delphos, CMF, survival)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metacountregressor import ExperimentBuilder
from metacountregressor.copilot.runner import run_search
from metacountregressor.copilot.schema import ExperimentSpec, VariableDecision


def _write_csv(df, tmp_path, name):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return str(path)


def _variables(*names):
    return [VariableDecision(name=n, include=True) for n in names]


def test_copilot_routes_linear_family(tmp_path):
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({
        "ID": np.arange(n),
        "Y": rng.normal(2.0, 1.0, n),
        "X": rng.normal(size=n),
        "Z": rng.normal(size=n),
    })
    spec = ExperimentSpec(
        data_path=_write_csv(df, tmp_path, "linear.csv"),
        response="Y",
        id_col="ID",
        family="linear",
        algo="sa",
        max_iter=1,
        R=3,
        max_latent_classes=1,
        output_dir=str(tmp_path),
        variables=_variables("X", "Z"),
    )
    result = run_search(spec)
    assert result["family"] == "linear"
    assert result["best_spec"]["model"] == "gaussian"
    assert result["best_score"] < 1e11


def test_copilot_routes_survival_family(tmp_path):
    rng = np.random.default_rng(1)
    n = 20
    t_event = rng.exponential(5.0, n)
    t_censor = rng.exponential(10.0, n)
    df = pd.DataFrame({
        "ID": np.arange(n),
        "Y": np.minimum(t_event, t_censor),
        "EVENT": (t_event <= t_censor).astype(int),
        "X": rng.normal(size=n),
        "Z": rng.normal(size=n),
    })
    spec = ExperimentSpec(
        data_path=_write_csv(df, tmp_path, "survival.csv"),
        response="Y",
        id_col="ID",
        event_col="EVENT",
        family="survival",
        algo="sa",
        max_iter=1,
        R=3,
        max_latent_classes=1,
        output_dir=str(tmp_path),
        variables=_variables("X", "Z"),
    )
    result = run_search(spec)
    assert result["family"].startswith("survival")
    assert result["best_spec"]["model"] == "weibull_ph"
    assert result["best_score"] < 1e11


def test_copilot_delphos_routes_linear_family(tmp_path):
    rng = np.random.default_rng(2)
    n = 30
    df = pd.DataFrame({
        "ID": np.arange(n),
        "Y": rng.normal(2.0, 1.0, n),
        "X": rng.normal(size=n),
        "Z": rng.normal(size=n),
    })
    spec = ExperimentSpec(
        data_path=_write_csv(df, tmp_path, "linear_delphos.csv"),
        response="Y",
        id_col="ID",
        family="linear",
        algo="delphos_rl",
        max_iter=1,
        R=3,
        max_latent_classes=1,
        output_dir=str(tmp_path),
        variables=_variables("X", "Z"),
    )
    result = run_search(spec)
    assert result["algorithm"] == "delphos_rl"
    assert result["best_score"] < 1e11
    assert result["best_spec"] is not None


def test_copilot_routes_multivariate_family(tmp_path):
    rng = np.random.default_rng(4)
    n = 30
    df = pd.DataFrame({
        "ID": np.arange(n),
        "A1": rng.poisson(2.0, n),
        "A2": rng.poisson(1.0, n),
        "X": rng.normal(size=n),
        "Z": rng.normal(size=n),
    })
    spec = ExperimentSpec(
        data_path=_write_csv(df, tmp_path, "multivariate.csv"),
        response="A1",
        id_col="ID",
        family="multivariate",
        algo="sa",
        max_iter=2,
        R=3,
        output_dir=str(tmp_path),
        activity_cols=["A1", "A2"],
        variables=_variables("X", "Z"),
    )
    result = run_search(spec)
    assert result["family"] == "multivariate"
    assert result["best_score"] < 1e11
    assert "selected_per_activity" in result["best_spec"]


def test_copilot_routes_pavement_family(tmp_path):
    df = pd.DataFrame({
        "ID": np.repeat(np.arange(6), 3),
        "PSI": np.tile([5.0, 4.5, 4.0], 6),
        "age": np.tile([1.0, 2.0, 3.0], 6),
        "aadt": 1000.0,
        "treat": 0,
    })
    spec = ExperimentSpec(
        data_path=_write_csv(df, tmp_path, "pavement.csv"),
        response="PSI",
        id_col="ID",
        family="pavement",
        algo="sa",
        max_iter=1,
        output_dir=str(tmp_path),
        variables=_variables("age", "aadt"),
        pavement={
            "psi_col": "PSI",
            "cont_vars": ["age", "aadt"],
            "cat_vars": [],
            "generations": 1,
            "pop_size": 4,
            "min_cluster_size": 1,
            "enable_markov": False,
            "enable_hazard": False,
            "enable_temporal": False,
        },
    )
    result = run_search(spec)
    assert result["family"] == "pavement"
    assert result["best_spec"]["family"] == "pavement"
    assert result["best_score"] < 1e11


def test_copilot_delphos_routes_multivariate_family(tmp_path):
    rng = np.random.default_rng(5)
    n = 24
    df = pd.DataFrame({
        "ID": np.arange(n),
        "A1": rng.poisson(2.0, n),
        "A2": rng.poisson(1.0, n),
        "X": rng.normal(size=n),
        "Z": rng.normal(size=n),
    })
    spec = ExperimentSpec(
        data_path=_write_csv(df, tmp_path, "multivariate_delphos.csv"),
        response="A1",
        id_col="ID",
        family="multivariate",
        algo="delphos_rl",
        max_iter=1,
        R=3,
        output_dir=str(tmp_path),
        activity_cols=["A1", "A2"],
        variables=_variables("X", "Z"),
    )
    result = run_search(spec)
    assert result["algorithm"] == "delphos_rl"
    assert result["family"] == "multivariate"
    assert result["best_spec"]["family"] == "multivariate"


def test_copilot_delphos_routes_pavement_family(tmp_path):
    df = pd.DataFrame({
        "ID": np.repeat(np.arange(6), 3),
        "PSI": np.tile([5.0, 4.5, 4.0], 6),
        "age": np.tile([1.0, 2.0, 3.0], 6),
        "aadt": 1000.0,
        "treat": 0,
    })
    spec = ExperimentSpec(
        data_path=_write_csv(df, tmp_path, "pavement_delphos.csv"),
        response="PSI",
        id_col="ID",
        family="pavement",
        algo="delphos_rl",
        max_iter=1,
        R=3,
        output_dir=str(tmp_path),
        variables=_variables("age", "aadt"),
        pavement={
            "psi_col": "PSI",
            "cont_vars": ["age", "aadt"],
            "cat_vars": [],
            "min_cluster_size": 1,
            "enable_markov": False,
            "enable_hazard": False,
            "enable_temporal": False,
        },
    )
    result = run_search(spec)
    assert result["algorithm"] == "delphos_rl"
    assert result["family"] == "pavement"
    assert result["best_spec"]["family"] == "pavement"


def test_cmf_family_search_accepts_delphos_algo(tmp_path):
    rng = np.random.default_rng(3)
    n = 30
    df = pd.DataFrame({
        "ID": np.arange(n),
        "Y": rng.poisson(2.0, n),
        "AADT": rng.uniform(1000.0, 5000.0, n),
        "X": rng.normal(size=n),
        "Z": rng.normal(size=n),
    })
    builder = ExperimentBuilder(df, id_col="ID", y_col="Y")
    problem = builder.build_search(
        model_family="cmf",
        aadt_col="AADT",
        baseline_vars=["X"],
        local_vars=["Z"],
        max_latent_classes=1,
        R=3,
    )
    result = problem.run(algo="delphos_rl", max_iter=1, seed=0)
    assert result["driver"] == "delphos_rl"
    assert result["family"].startswith("cmf")
    assert result["best_score"] < 1e11
