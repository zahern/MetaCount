"""Acceptance tests for MetaCount's bounded temporal SLSQP fallback.

Run: python -m pytest tests/test_temporal_slsqp_fallback_acceptance.py -v

These are production-helper contract tests using a scripted estimator. They do not
claim to establish numerical quality of a real SLSQP fit; that is covered by
test_temporal_slsqp_fallback_integration.py.
"""

import pytest

from metacountregressor.temporal_fitting import _fit_manual_with_retry


class ScriptedBuilder:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def fit_manual_model(self, manual_spec, **kwargs):
        self.calls.append((manual_spec, kwargs))
        assert len(self.calls) <= 3, "fallback must be bounded to three fits"
        outcome = self.outcomes[len(self.calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def execute(outcomes, *, init_params=(0.1, -0.2)):
    builder = ScriptedBuilder(outcomes)
    spec = {"fixed_terms": ["x"]}
    try:
        result = _fit_manual_with_retry(
            builder, spec, family="nb", R=4, init_params=init_params
        )
        return builder, spec, result
    except Exception as exc:
        exc.builder = builder
        raise


def assert_common(calls, spec):
    for passed_spec, kwargs in calls:
        # The production helper protects the caller's mapping with dict(spec).
        assert passed_spec == spec
        assert kwargs["model"] == "nb"
        assert kwargs["R"] == 4
        assert kwargs["print_report"] is False
        assert kwargs["standardize"] is False
        assert kwargs["continuous_de_warm_start"] is False
        assert kwargs["use_slsqp"] is True


def test_slsqp_01_first_attempt_success_does_not_retry():
    fitted = object()
    builder, spec, (result, attempt) = execute([fitted])
    assert result is fitted
    assert attempt == 1
    assert len(builder.calls) == 1
    assert_common(builder.calls, spec)
    kwargs = builder.calls[0][1]
    assert kwargs["init_params"] == (0.1, -0.2)
    assert kwargs["use_prefit_start"] is True
    assert kwargs["_fallback_slsqp"] is False


def test_slsqp_02_convergence_failure_uses_second_lbfgs_attempt():
    fitted = object()
    builder, spec, (result, attempt) = execute(
        [RuntimeError("LBFGS did not converge"), fitted]
    )
    assert result is fitted
    assert attempt == 2
    assert len(builder.calls) == 2
    assert_common(builder.calls, spec)
    kwargs = builder.calls[1][1]
    assert kwargs["init_params"] is None
    assert kwargs["use_prefit_start"] is False
    assert kwargs["_fallback_slsqp"] is False


def test_slsqp_03_persistent_failure_enables_slsqp_only_on_third_attempt():
    fitted = object()
    builder, spec, (result, attempt) = execute(
        [RuntimeError("max iterations"), RuntimeError("failed to converge"), fitted]
    )
    assert result is fitted
    assert attempt == 3
    assert len(builder.calls) == 3
    assert_common(builder.calls, spec)
    assert [c[1]["_fallback_slsqp"] for c in builder.calls] == [False, False, True]
    assert builder.calls[2][1]["init_params"] is None
    assert builder.calls[2][1]["use_prefit_start"] is True


def test_slsqp_04_nonconvergence_unrelated_exception_is_not_retried():
    with pytest.raises(ValueError, match="unknown model family") as caught:
        execute([ValueError("unknown model family")])
    assert len(caught.value.builder.calls) == 1


def test_slsqp_05_second_attempt_unrelated_error_is_not_masked():
    with pytest.raises(TypeError, match="invalid model specification") as caught:
        execute([RuntimeError("did not converge"), TypeError("invalid model specification")])
    assert len(caught.value.builder.calls) == 2


def test_slsqp_06_all_attempts_fail_without_unbounded_retry():
    with pytest.raises(RuntimeError, match="non-finite objective") as caught:
        execute([
            RuntimeError("max iterations"),
            RuntimeError("did not converge"),
            RuntimeError("non-finite objective"),
        ])
    assert len(caught.value.builder.calls) == 3
    assert caught.value.builder.calls[2][1]["_fallback_slsqp"] is True


@pytest.mark.parametrize("message", [
    "max iterations", "without convergence", "did not converge",
    "failed to converge", "non-finite log-likelihood", "non-finite objective",
])
def test_slsqp_07_recognized_failure_messages_are_retryable(message):
    fitted = object()
    builder, _, (result, attempt) = execute([RuntimeError(message), fitted])
    assert result is fitted
    assert attempt == 2
    assert len(builder.calls) == 2


def test_slsqp_08_no_initial_parameters_preserves_attempt_contract():
    fitted = object()
    builder, _, (result, attempt) = execute([fitted], init_params=None)
    assert result is fitted and attempt == 1
    assert builder.calls[0][1]["init_params"] is None
    assert builder.calls[0][1]["_fallback_slsqp"] is False
