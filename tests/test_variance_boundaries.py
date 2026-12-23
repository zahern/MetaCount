"""A14 / P0.5: a boundary random variance is flagged as not identified.

Fits a production random-slope model to homogeneous synthetic count data.
"""

import numpy as np
import pandas as pd
import pytest

from metacountregressor import ExperimentBuilder
from metacountregressor.main_hpc import (
    random_parameter_identification_status,
)


def test_a14_boundary_random_variance_is_flagged_not_identified():
    rng = np.random.default_rng(31)
    n = 300
    frame = pd.DataFrame(
        {
            "ID": np.arange(n),
            "x": rng.normal(size=n),
            "Y": rng.poisson(np.exp(0.5), size=n),
        }
    )
    builder = ExperimentBuilder(df=frame, id_col="ID", y_col="Y")
    spec = builder.make_manual_spec(
        fixed_terms=[], rdm_terms=["x:normal"]
    )
    fit = builder.fit_manual_model(
        manual_spec=spec, model="poisson", R=8, print_report=False
    )

    diagnostics = fit["random_parameter_diagnostics"]
    assert diagnostics["has_random_parameters"] is True
    assert diagnostics["boundary_parameters"] == ["sd(x)"]
    assert diagnostics["scales"]["sd(x)"] <= 0.002
    assert any(
        "boundary" in warning.lower()
        for warning in diagnostics["warnings"]
    )
    assert fit["random_parameter_identified"] is False
    assert fit["random_parameter_identification_reason"] == (
        "random SD at boundary: sd(x)"
    )

    identified, reason = random_parameter_identification_status(diagnostics)
    assert identified is False
    assert reason == "random SD at boundary: sd(x)"
    parameter_names = fit["coef_table"]["Parameter"].tolist()
    assert {"mean(x)", "sd(x)"}.issubset(set(parameter_names))
    assert np.isfinite(fit["summary"]["loglik"])
    assert np.isfinite(fit["summary"]["bic"])


# ---------------------------------------------------------------------------
# Projected-gradient rule for fits that stop at the iteration limit
# ---------------------------------------------------------------------------
from types import SimpleNamespace

import jax.numpy as jnp

from metacountregressor.main_hpc import (
    _boundary_projected_gradient,
    build_param_index,
)
import metacountregressor.main_hpc_lc_patch as _lc


def _rp_spec():
    rng = np.random.default_rng(5)
    frame = pd.DataFrame({"ID": np.arange(40), "x": rng.normal(size=40),
                          "Y": rng.poisson(1.5, size=40)})
    _, spec = _lc.build_model_from_manual_spec(
        df=frame, manual_spec={"fixed_terms": [], "rdm_terms": ["x:normal"]},
        id_col="ID", y_col="Y", offset_col=None, R=4)
    return spec, build_param_index(spec)


def _capped(iters=100):
    return SimpleNamespace(state=SimpleNamespace(iter_num=iters))


def _params(index, log_sd):
    p = np.zeros(index["total_params"])
    p[index["ind_sd"][0]] = log_sd
    return p


def test_boundary_gradient_is_projected_out_at_iteration_limit():
    spec, index = _rp_spec()
    sd_i = index["ind_sd"][0]
    p = _params(index, np.log(1e-3))                 # SD at the floor
    # gradient only along the boundary log-SD (pushing into the barrier)
    objective = lambda q: 5.0 * q[sd_i]
    out = _boundary_projected_gradient(_capped(), p, objective, spec, index, 100, 1e-6)
    assert out["boundary_parameters"] == ["sd(x)"]
    assert out["gradient_norm"] == pytest.approx(5.0)
    assert out["projected_gradient_norm"] == pytest.approx(0.0)
    assert out["accepted"] is True


def test_non_boundary_gradient_still_rejects():
    spec, index = _rp_spec()
    mean_i = index["ind_mean"][0]
    p = _params(index, np.log(1e-3))
    objective = lambda q: 5.0 * q[mean_i]            # large interior gradient
    out = _boundary_projected_gradient(_capped(), p, objective, spec, index, 100, 1e-6)
    assert out["projected_gradient_norm"] == pytest.approx(5.0)
    assert out["accepted"] is False


def test_projection_only_applies_at_limit_and_boundary():
    spec, index = _rp_spec()
    sd_i = index["ind_sd"][0]
    objective = lambda q: 5.0 * q[sd_i]
    interior = _params(index, np.log(0.5))
    assert _boundary_projected_gradient(_capped(), interior, objective, spec, index, 100, 1e-6) is None
    boundary = _params(index, np.log(1e-3))
    assert _boundary_projected_gradient(_capped(10), boundary, objective, spec, index, 100, 1e-6) is None
