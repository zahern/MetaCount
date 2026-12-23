# Spatial-temporal specification and feature compiler

`metacountregressor.spatial_temporal` is a family-independent layer that turns
a declarative specification into a deterministic design matrix. The same
compiled design is meant to feed Poisson, NB1/NB2 and Gaussian estimators.
Estimator adapters are the next stage (PR B) and are **not** part of this
layer yet, so nothing here claims estimator support.

The layer has no CMF dependency: it imports and runs with every CMF module
blocked (tested as ST-A07).

## API at a glance

| Object | Purpose |
|---|---|
| `SpatialSpec` | unit id, coordinates, adjacency reference, fixed effects, categorical terms and reference levels, intercept |
| `TemporalSpec` | time column, frequency, time unit, time zone, reference origin, trend (`none`/`linear`/`quadratic`), cyclic terms (`hour_of_day`, `weekday`, `weekend`, `month`, `quarter`), harmonics |
| `EventSpec` | event id / start / end columns, half-open relative-time windows, overlap policy, relative time, event covariates |
| `InteractionTerm` | one spatial term × one temporal or event term |
| `StochasticDependenceSpec` | AR1 / CAR declarations: carried as metadata only, never as dummy columns |
| `SpatialTemporalSpec` | composes the above plus `exposure_col` (log or identity) or `offset_col` |
| `SpatialTemporalCompiler` | `fit` / `transform` / `compile`, `to_json` / `from_json`, issue-time compilation |
| `CompiledDesign` | `X`, `columns`, `groups`, `column_info` (with provenance), `keys`, `row_index`, typed `exposure` / `offset`, `diagnostics`, `schema_fingerprint` |

### Determinism and the fitted mapping

- Rows are aligned and sorted on `(unit, time)`, so the design does not depend
  on input row order. Duplicate keys are an error.
- `fit` learns everything data-dependent: categorical vocabularies, optional
  imputation (`impute="mean"|"median"`) and scaling (`scale_numeric=True`). It
  applies the rank policy (`rank_policy="error"|"warn"|"drop"`) once and
  freezes the column list.
- `transform` applies that frozen mapping to training, held-out or deployment
  rows without re-learning anything. A single deployment row works.
- `to_json` / `from_json` round-trip a versioned, pure-JSON state. Reload is
  integrity-checked.
- `effective_spec_fingerprint` uses the package's search-cache contract.

### Column names and provenance

| Provenance | Example column |
|---|---|
| `intercept` | `intercept` |
| `spatial` | `spatial:lanes`, `spatial:road[loc]` |
| `general_temporal` | `temporal:trend`, `temporal:hour_of_day[17]`, `temporal:harmonic[P=24,k=1]:sin` |
| `event` | `event:window[during]`, `event:relative_time[pre]`, `event:attendance` |
| `interaction` | `spatial:unit_id[B]__x__event:window[during]` |

### Issue-time (forecast) compilation

`transform(frame, forecast_issue_time=T, provenance=...)` only allows
information that was available at `T`.

- Every data-derived input needs declared provenance with a `source_type`:
  - `static`: checked to be constant within each unit;
  - `scheduled`: e.g. a fixture schedule; `available_at` is its publication time;
  - `forecast`: a pre-issued forecast; `available_at` is its issue time;
  - `observed`: `available_at` is when the value was recorded.

  The inputs that need it are fixed effects, the event schedule (`start_col`),
  event covariates, `priority_col`, and exposure or offset. Calendar terms need
  none.
- Validation uses `metacountregressor.temporal_validation`. Any value with
  `available_at > T` raises `TemporalLeakageError`, and so does a mapping that
  was fitted on rows after `T`.
- Events announced after `T` raise, or are left out of the schedule with
  `unavailable_events="exclude"`.
- `diagnostics["issue_time"]["snapshot_fingerprint"]` keys caches by issue time
  and provenance.

## Example 1: game-day traffic (Suncorp-style events)

General hour-of-day effects, a fixture uplift, a segment-specific uplift, and
a forecast issued the evening before the match.

```python
import pandas as pd
from metacountregressor.spatial_temporal import (
    EventSpec, EventWindow, InteractionTerm, SpatialSpec,
    SpatialTemporalCompiler, SpatialTemporalSpec, TemporalSpec)

matches = [("2024-03-02 19:30", "R1"), ("2024-03-09 16:00", "R2"), ("2024-03-16 19:30", "R3")]
rows = []
for seg, near in (("caxton_st", 1), ("milton_rd", 1), ("coronation_dr", 0)):
    for ts in pd.date_range("2024-03-01", "2024-03-16 23:45", freq="15min"):
        day_match = [(pd.Timestamp(k), mid) for k, mid in matches
                     if pd.Timestamp(k).normalize() == ts.normalize()]
        kick, mid = day_match[0] if day_match else (None, None)
        rows.append({"segment_id": seg, "interval_start": ts, "near_stadium": near,
                     "fixture_id": mid, "kickoff": kick,
                     "full_time": None if kick is None else kick + pd.Timedelta(hours=2),
                     "published_at": pd.Timestamp("2024-02-01")})
df = pd.DataFrame(rows)

spec = SpatialTemporalSpec(
    spatial=SpatialSpec(unit_col="segment_id", fixed_effects=("segment_id",),
                        categorical_terms=("segment_id",),
                        reference_levels={"segment_id": "coronation_dr"}),
    temporal=TemporalSpec(time_col="interval_start", frequency="15min", time_unit="hours",
                          time_zone="Australia/Brisbane", reference_origin="2024-03-01",
                          cyclic=("hour_of_day", "weekend"),
                          reference_levels={"hour_of_day": 0, "weekend": 0}),
    event=EventSpec(event_id_col="fixture_id", start_col="kickoff", end_col="full_time",
                    windows=(EventWindow("pre", -2.0, 0.0), EventWindow("during", 0.0, 2.0),
                             EventWindow("post", 2.0, 3.0))),
    interactions=(InteractionTerm("segment_id", "event"),))

issue = pd.Timestamp("2024-03-15 18:00")                  # evening before R3
history, target = df[df.interval_start <= issue], df[df.interval_start > issue]
compiler = SpatialTemporalCompiler(spec).fit(history)
design = compiler.transform(
    target, forecast_issue_time=issue,
    provenance={"segment_id": {"source_type": "static"},
                "kickoff": {"source_type": "scheduled", "available_at": "published_at"}})

assert design.columns == compiler.columns_
assert "spatial:segment_id[caxton_st]__x__event:window[during]" in design.columns
state = compiler.to_json()                                # deploy the frozen mapping
restored = SpatialTemporalCompiler.from_json(state)
```

## Example 2: segment crash counts with exposure (no events)

```python
import numpy as np
import pandas as pd
from metacountregressor.spatial_temporal import (
    HarmonicTerm, SpatialSpec, SpatialTemporalCompiler, SpatialTemporalSpec, TemporalSpec,
    compile_design)

rng = np.random.default_rng(0)
months = pd.date_range("2019-01-01", periods=48, freq="MS")
frame = pd.DataFrame([
    {"segment": f"S{i}", "month": m, "lanes": 2 + i % 3,
     "terrain": ("flat", "rolling", "mountainous")[i % 3],
     "vmt": float(rng.uniform(1e5, 5e5))}
    for i in range(6) for m in months])

spec = SpatialTemporalSpec(
    spatial=SpatialSpec(unit_col="segment", fixed_effects=("lanes", "terrain"),
                        categorical_terms=("terrain",), reference_levels={"terrain": "flat"}),
    temporal=TemporalSpec(time_col="month", frequency="monthly", time_unit="days",
                          reference_origin="2019-01-01", trend="linear", cyclic=("month",),
                          reference_levels={"month": 1}),
    exposure_col="vmt")                                    # log exposure for count models

design = compile_design(spec, frame, rank_policy="drop")
log_offset = design.linear_offset("log")                   # log(vmt), never a design column
assert design.exposure.kind == "log_exposure" and "vmt" not in design.columns
```
