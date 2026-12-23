"""Serialization of the fitted spatial-temporal compiler (issue #64).

ST-A05: a round trip of the configuration and fitted state keeps row
identity and every generated column; the state is plain JSON (no callables);
reloads are integrity-checked; and feature ordering/fingerprints are
identical across Python processes.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from metacountregressor.search_fingerprint import spec_fingerprint
from metacountregressor.spatial_temporal import (
    EventSpec,
    EventWindow,
    HarmonicTerm,
    InteractionTerm,
    SchemaMismatchError,
    SpatialSpec,
    SpatialTemporalCompiler,
    SpatialTemporalSpec,
    SpecificationError,
    TemporalSpec,
)

FIXTURES = ((pd.Timestamp("2024-01-06 19:00"), "F1", 41000.0),
            (pd.Timestamp("2024-01-13 15:00"), "F2", 23000.0))


def training_frame():
    rows = []
    for kick, eid, att in FIXTURES:
        for u, road in (("s1", 1), ("s2", 2), ("s3", 3), ("s4", 1)):
            for h in range(12, 24):
                ts = kick.normalize() + pd.Timedelta(hours=h)
                rows.append({"unit_id": u, "timestamp": ts, "road_code": road,
                             "lanes": 2.0 + (h % 3) + (u == "s2"),
                             "exposure": 1.0 + h / 24.0,
                             "event_id": eid, "event_start": kick,
                             "event_end": kick + pd.Timedelta(hours=2), "attendance": att})
    return pd.DataFrame(rows)


def full_spec():
    return SpatialTemporalSpec(
        spatial=SpatialSpec(fixed_effects=("lanes", "road_code"),
                            categorical_terms=("road_code",), reference_levels={"road_code": 1}),
        temporal=TemporalSpec(time_unit="hours", frequency="hourly",
                              reference_origin="2024-01-01", trend="linear",
                              harmonics=(HarmonicTerm(24.0, 1),)),
        event=EventSpec(windows=(EventWindow("pre", -2.0, 0.0), EventWindow("during", 0.0, 2.0)),
                        relative_time="linear", covariates=("attendance",)),
        interactions=(InteractionTerm("road_code", "during"),),
        exposure_col="exposure")


def fitted():
    return SpatialTemporalCompiler(full_spec(), impute="mean", scale_numeric=True).fit(training_frame())


# ---------------------------------------------------------------------------
# ST-A05
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("via", ["dict", "json"])
def test_st_a05_round_trip_keeps_identity_and_generated_columns(via):
    comp = fitted()
    df = training_frame()
    before = comp.transform(df)
    if via == "dict":
        reloaded = SpatialTemporalCompiler.from_dict(json.loads(json.dumps(comp.to_dict())))
    else:
        reloaded = SpatialTemporalCompiler.from_json(comp.to_json())
    after = reloaded.transform(df)
    assert after.columns == before.columns
    np.testing.assert_array_equal(after.X, before.X)
    pd.testing.assert_frame_equal(after.keys, before.keys)          # unit, time, event id
    assert list(after.keys.columns) == ["unit_id", "timestamp", "event_id"]
    assert after.row_index == before.row_index
    np.testing.assert_array_equal(after.exposure.values, before.exposure.values)
    assert after.exposure.kind == "log_exposure"
    assert after.schema_fingerprint == before.schema_fingerprint
    assert reloaded.effective_spec_fingerprint == comp.effective_spec_fingerprint
    assert reloaded._options() == comp._options()
    assert any(c.startswith("event:") for c in after.columns)
    assert any("__x__" in c for c in after.columns)


def test_typed_categorical_levels_survive_json():
    comp = fitted()
    reloaded = SpatialTemporalCompiler.from_json(comp.to_json())
    assert reloaded.vocabulary_["road_code"] == (1, 2, 3)
    assert all(type(v) is int for v in reloaded.vocabulary_["road_code"])
    # string codes are different levels and must not be silently matched
    df = training_frame()
    df["road_code"] = df["road_code"].astype(str)
    with pytest.raises(SpecificationError):
        reloaded.transform(df)


def test_state_is_plain_json_with_no_callables():
    state = fitted().to_dict()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                assert isinstance(k, str)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        else:
            assert x is None or isinstance(x, (str, int, float, bool)), type(x)
    walk(state)
    assert state["format"] == SpatialTemporalCompiler.STATE_FORMAT
    assert state["format_version"] == 1
    assert json.loads(json.dumps(state, allow_nan=False)) == state


def test_effective_fingerprint_reuses_search_cache_contract():
    comp = fitted()
    expected = spec_fingerprint({"spatial_temporal_spec": comp.spec.to_dict(),
                                 "compiler_options": comp._options(),
                                 "fitted": comp._fitted_payload()})
    assert comp.effective_spec_fingerprint == expected
    other = SpatialTemporalCompiler(full_spec(), impute="median", scale_numeric=True).fit(
        training_frame())
    assert other.effective_spec_fingerprint != expected


# ---------------------------------------------------------------------------
# integrity / mismatch failures
# ---------------------------------------------------------------------------
def test_reload_rejects_tampering_and_incompatible_states():
    state = fitted().to_dict()

    def tampered(mutate):
        s = json.loads(json.dumps(state))
        mutate(s)
        return s

    with pytest.raises(SchemaMismatchError, match="format"):
        SpatialTemporalCompiler.from_dict(tampered(lambda s: s.update(format="other")))
    with pytest.raises(SchemaMismatchError, match="format_version"):
        SpatialTemporalCompiler.from_dict(tampered(lambda s: s.update(format_version=99)))
    with pytest.raises(SchemaMismatchError, match="specification"):
        SpatialTemporalCompiler.from_dict(tampered(
            lambda s: s["spec"]["temporal"].update(trend="quadratic")))
    with pytest.raises(SchemaMismatchError, match="schema"):
        SpatialTemporalCompiler.from_dict(tampered(
            lambda s: s["schema"]["columns"].reverse()))
    with pytest.raises(SchemaMismatchError, match="fitted columns"):
        SpatialTemporalCompiler.from_dict(tampered(
            lambda s: s["fitted"]["columns"].pop()))
    with pytest.raises(SchemaMismatchError, match="effective-spec"):
        SpatialTemporalCompiler.from_dict(tampered(
            lambda s: s["fitted"]["impute_values"].update(lanes=123.0)))


def test_unfitted_compiler_cannot_be_serialised():
    with pytest.raises(SpecificationError, match="not fitted"):
        SpatialTemporalCompiler(full_spec()).to_dict()


# ---------------------------------------------------------------------------
# determinism across Python processes and after reload
# ---------------------------------------------------------------------------
def _signature(comp, df):
    d = comp.transform(df)
    return {"columns": list(d.columns), "schema": d.schema_fingerprint,
            "effective": comp.effective_spec_fingerprint,
            "X": hashlib.sha256(np.ascontiguousarray(d.X).tobytes()).hexdigest()}


def test_feature_ordering_is_identical_in_a_fresh_process(tmp_path):
    comp = fitted()
    df = training_frame()
    state_path = tmp_path / "state.json"
    data_path = tmp_path / "rows.pkl"
    state_path.write_text(comp.to_json())
    df.to_pickle(data_path)
    script = textwrap.dedent(f"""
        import hashlib, json, sys
        import numpy as np, pandas as pd
        from metacountregressor.spatial_temporal import SpatialTemporalCompiler
        comp = SpatialTemporalCompiler.from_json(open({str(state_path)!r}).read())
        d = comp.transform(pd.read_pickle({str(data_path)!r}))
        print(json.dumps({{"columns": list(d.columns), "schema": d.schema_fingerprint,
                          "effective": comp.effective_spec_fingerprint,
                          "X": hashlib.sha256(np.ascontiguousarray(d.X).tobytes()).hexdigest()}}))
    """)
    root = str(Path(__file__).resolve().parents[1])
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True, cwd=root,
                         env={**__import__("os").environ, "PYTHONHASHSEED": "12345",
                              "PYTHONPATH": root})
    other = json.loads(out.stdout.strip().splitlines()[-1])
    assert other == _signature(comp, df)
