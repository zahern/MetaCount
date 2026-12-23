"""Diagnostics tests for issue #49: grouping, console summary, DEBUG detail."""
import io
import logging

import pytest

from metacountregressor.search_errors import (
    FailureRecord,
    InvalidSpecificationError,
    NumericalEstimationError,
    SearchFailureTracker,
    attach_failure_diagnostics,
    evaluate_safely,
    failure_fingerprint,
    get_failure_tracker,
)


def test_repeated_identical_failures_are_grouped_with_counts_and_stderr(caplog):
    caplog.set_level(logging.DEBUG, logger="metacountregressor.search_errors")
    tracker = SearchFailureTracker()

    for _ in range(2):
        try:
            raise NumericalEstimationError("non-finite log-likelihood at start")
        except NumericalEstimationError as exc:
            tracker.record(exc, fingerprint="spec-fingerprint-123")
    try:
        raise InvalidSpecificationError("unknown model 'bad'")
    except InvalidSpecificationError as exc:
        tracker.record(exc, fingerprint="spec-fingerprint-456")

    assert tracker.total == 3
    assert tracker.counts() == {
        "numerical_estimation": 2,
        "invalid_specification": 1,
    }

    records = tracker.records()
    assert len(records) == 2
    num = next(r for r in records if r.category == "numerical_estimation")
    assert isinstance(num, FailureRecord)
    assert num.exception_type == "NumericalEstimationError"
    assert num.short_message == "non-finite log-likelihood at start"
    assert num.count == 2
    assert num.fingerprint == "spec-fingerprint-123"
    assert num.effective_spec_fingerprint == "spec-fingerprint-123"
    assert num.to_dict()["count"] == 2

    buf = io.StringIO()
    lines = tracker.summarize(stream=buf)
    printed = buf.getvalue()
    assert len(lines) == 2
    assert printed.count("[search failures]") == 2
    assert "(x2)" in printed
    assert "non-finite log-likelihood at start" in printed
    assert "invalid_specification" in printed

    # Full detail (including the original traceback) is emitted at DEBUG.
    debug_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Search failure" in debug_text
    assert "Traceback" in debug_text
    assert "non-finite log-likelihood at start" in debug_text
    assert "spec-fingerprint-123" in debug_text


def test_summarize_is_idempotent_until_counts_change():
    tracker = SearchFailureTracker()
    exc = NumericalEstimationError("singular Hessian")
    tracker.record(exc, fingerprint="fp")
    buf = io.StringIO()
    assert len(tracker.summarize(stream=buf)) == 1
    assert len(tracker.summarize(stream=buf)) == 0
    tracker.record(NumericalEstimationError("singular Hessian"), fingerprint="fp")
    assert len(tracker.summarize(stream=buf)) == 1
    assert "(x2)" in buf.getvalue()


def test_attach_failure_diagnostics_puts_category_counts_in_result():
    tracker = SearchFailureTracker()
    tracker.record(NumericalEstimationError("failed to converge"), fingerprint="a")
    tracker.record(NumericalEstimationError("failed to converge"), fingerprint="a")
    tracker.record(InvalidSpecificationError("unknown model 'z'"), fingerprint="b")

    class FakeEval:
        failure_tracker = tracker

    result = {"best_score": 123.0}
    attach_failure_diagnostics(result, FakeEval(), summarize=False)

    assert result["failure_counts"] == {
        "numerical_estimation": 2,
        "invalid_specification": 1,
    }
    assert result["failure_diagnostics"]["failure_counts"] == result["failure_counts"]
    assert result["failure_diagnostics"]["total_failures"] == 3
    assert len(result["failures"]) == 2
    assert {f["category"] for f in result["failures"]} == {
        "numerical_estimation",
        "invalid_specification",
    }


def test_failure_record_rejects_removed_aliases_and_mapping_access():
    record = FailureRecord(
        category="numerical_estimation",
        exception_type="NumericalEstimationError",
        short_message="bad fit",
        fingerprint=123,
        count="2",
    )
    assert record.fingerprint == "123"
    assert record.count == 2
    for removed in ("message", "exception", "get", "__getitem__"):
        assert not hasattr(record, removed)
    with pytest.raises(TypeError):
        FailureRecord(category="numerical_estimation", message="bad fit")


def test_summarize_propagates_stream_errors():
    class BrokenStream:
        def write(self, _text):
            raise OSError("stream closed")

    tracker = SearchFailureTracker()
    tracker.record(
        NumericalEstimationError("failed to converge"), fingerprint="fp"
    )
    with pytest.raises(OSError, match="stream closed"):
        tracker.summarize(stream=BrokenStream())
    buf = io.StringIO()
    assert len(tracker.summarize(stream=buf)) == 1
    assert "failed to converge" in buf.getvalue()


def test_get_failure_tracker_propagates_attachment_errors():
    class Slotted:
        __slots__ = ()

    with pytest.raises(AttributeError):
        get_failure_tracker(Slotted())

    class WrongTracker:
        failure_tracker = "not a tracker"

    with pytest.raises(TypeError, match="SearchFailureTracker"):
        get_failure_tracker(WrongTracker())


def test_failure_fingerprint_is_deterministic_for_equivalent_specs():
    a = {"fixed_terms": ["X"], "rdm_terms": [], "dispersion": 0}
    b = {"dispersion": 0, "rdm_terms": [], "fixed_terms": ["X"]}
    assert failure_fingerprint(a) == failure_fingerprint(b)
    assert failure_fingerprint(a) == failure_fingerprint(a)
    assert len(failure_fingerprint(a)) == 16
    assert failure_fingerprint(None) is None


def test_tracker_pickle_and_merge_records_preserve_existing_groups():
    import pickle

    parent = SearchFailureTracker()
    parent.record(
        NumericalEstimationError("failed to converge"), fingerprint="a"
    )
    parent.record(
        NumericalEstimationError("failed to converge"), fingerprint="a"
    )

    worker = SearchFailureTracker()
    worker.record(
        NumericalEstimationError("failed to converge"), fingerprint="a"
    )
    worker.record(
        InvalidSpecificationError("unknown model 'z'"), fingerprint="b"
    )
    worker.record(
        InvalidSpecificationError("unknown model 'z'"), fingerprint="b"
    )
    clone = pickle.loads(pickle.dumps(worker))

    parent.merge_records(clone.diagnostics()["failures"])
    parent.merge_records(
        [
            {
                "category": "numerical_estimation",
                "exception_type": "NumericalEstimationError",
                "short_message": "singular Hessian",
                "fingerprint": "c",
                "count": 1,
            }
        ]
    )

    assert parent.total == 6
    assert parent.counts() == {
        "numerical_estimation": 4,
        "invalid_specification": 2,
    }
    records = {
        (r.category, r.short_message): r for r in parent.records()
    }
    numeric = records[("numerical_estimation", "failed to converge")]
    assert numeric.count == 3
    assert numeric.fingerprint == "a"
    invalid = records[("invalid_specification", "unknown model 'z'")]
    assert invalid.count == 2
    assert invalid.fingerprint == "b"
    diagnostics = parent.diagnostics()
    assert diagnostics["failure_counts"] == parent.counts()
    assert diagnostics["total_failures"] == 6


def test_evaluate_safely_keeps_traceback_in_debug_log(caplog):
    caplog.set_level(logging.DEBUG, logger="metacountregressor.search_errors")

    class FakeEval:
        mode = "single"

        def __init__(self):
            self.failure_tracker = SearchFailureTracker()

        def fitness(self, decision):
            if decision == "typed":
                raise NumericalEstimationError("non-finite BIC from fit")
            raise RuntimeError("optimizer did not converge")

    ev = FakeEval()
    assert evaluate_safely(ev, "typed") == 1e12
    assert evaluate_safely(ev, "translated") == 1e12

    debug_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert debug_text.count("Traceback (most recent call last)") >= 2
    assert "non-finite BIC from fit" in debug_text
    assert "optimizer did not converge" in debug_text
    assert ev.failure_tracker.counts() == {"numerical_estimation": 2}
