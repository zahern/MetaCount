"""PR A EMA01-03, EMA07-08: contract-first tests.

Intentional RED tests until the opt-in multistart implementation exists.
Replace TODO fixtures with real package builders, not fake passing results.
"""
import inspect
import numpy as np
import pytest

from metacountregressor import main_hpc_lc_patch as lc


def _multistart():
    fn = getattr(lc, "fit_em_multistart", None)
    assert callable(fn), "PR A not implemented: fit_em_multistart is missing"
    return fn


@pytest.fixture
def lc2_data_spec():
    pytest.fail("TODO: construct deterministic LC2 NB2 data/spec using build_model_from_manual_spec")


def test_ema01_legacy_fit_em_signature_and_outputs(lc2_data_spec):
    assert list(inspect.signature(lc.fit_em).parameters)[:3] == ["init_params", "data", "spec"]
    # TODO: compare old and new disabled-path parameters, objective and predictions.
    pytest.fail("EMA01: legacy baseline comparison not implemented")


def test_ema02_independent_reproducible_starts(lc2_data_spec):
    fn = _multistart()
    # TODO: three distinct explicit (seed, init_params, strategy) starts;
    # rerun and compare per-start hashes, parameters and selected ID.
    pytest.fail("EMA02: independent-start receipts not implemented")


def test_ema03_same_objective_and_budget_for_each_start(lc2_data_spec):
    fn = _multistart()
    # TODO: instrument fit_em calls and assert same data/spec/tol/max_iter.
    pytest.fail("EMA03: matched-start settings not implemented")


def test_ema07_failed_starts_retained_and_excluded(lc2_data_spec, monkeypatch):
    fn = _multistart()
    # TODO: inject one valid, one NaN, one exception and one MAX_ITER result;
    # assert all receipts retained and invalid starts cannot be selected.
    # Also test typed all-failed exception with complete diagnostics.
    pytest.fail("EMA07: failure-path assertions not implemented")


def test_ema08_best_admissible_training_objective_selected(lc2_data_spec):
    fn = _multistart()
    # TODO: inject admissible objectives -510, -495, -505; expect -495;
    # permute start order and verify deterministic tie policy.
    # No held-out outcomes may enter candidate selection.
    pytest.fail("EMA08: objective-only selection assertions not implemented")
