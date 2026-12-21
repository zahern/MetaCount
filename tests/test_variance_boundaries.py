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
