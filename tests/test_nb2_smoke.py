"""The doctor's NB2 smoke fit uses the production estimator and checks it."""

from __future__ import annotations

import numpy as np
import pytest

import metacountregressor
from metacountregressor import installation_checks as checks


def test_production_nb2_smoke_fit():
    result = checks.check_nb2_smoke()
    assert result.status == checks.OK, result.detail
    assert "4 finite coefficients, 200 finite predictions" in result.detail


GOOD = {
    "summary": {"loglik": -10.0},
    "params": dict.fromkeys("abcd", 1.0),
    "predictions": np.ones((100, 2)),
}


@pytest.mark.parametrize("change, message", [
    ({"summary": {"loglik": np.nan}}, "log-likelihood is nan"),
    ({"params": {**GOOD["params"], "a": np.inf}}, "expected 4 finite"),
    ({"predictions": np.ones((100, 1))}, r"shape \(100, 1\)"),
    ({"predictions": np.full((100, 2), np.nan)}, "not finite"),
])
def test_bad_fits_are_rejected(monkeypatch, change, message):
    class Builder:
        def __init__(self, *args, **kwargs):
            pass

        def fit_manual_model(self, spec, *, model, **kwargs):
            assert model == "nb"
            return {**GOOD, **change}

    monkeypatch.setattr(metacountregressor, "ExperimentBuilder", Builder, raising=False)
    with pytest.raises(RuntimeError, match=message):
        checks._probe_nb2()
