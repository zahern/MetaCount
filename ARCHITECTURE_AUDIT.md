# Architecture Audit — Segment-Varying Temporal Discovery

Audit date: 2026-12-23  
Branch: `feat/issue62-segment-temporal-search`  
Audit base: `main` at `3f51b005b5eb9507608d59dfc4811596cd431305` (after PR #74)

## 1. Audit snapshot and environment

| Item | Finding |
| --- | --- |
| Main commit | `3f51b005b5eb9507608d59dfc4811596cd431305` (`Merge pull request #74 from zahern/test/nb2-slsqp-remaining-acceptance`) |
| Worktree before work | Clean on `main` (`git status --short --branch` showed only `## main...origin/main`) |
| Package version | `1.0.228` (`version.txt` and `metacountregressor/_version.py`) |
| Python / dependencies | Python 3.12.13, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, jax/jaxlib 0.11.1, scikit-learn 1.9.0, statsmodels 0.15.0 |
| Issue #61 / PR #66 | Issue #61 is **OPEN**; draft PR #66 (`feat/issue61-spatial-temporal-spec`, head `efb4169`, base `c5c6bf0`) only adds `spatial_temporal/{__init__.py,specification.py}` and `tests/test_spatiotemporal_specification.py`. It is **not merged** on `main`. |
| `spatial_temporal/` on main | **Absent** on `main`; the canonical package did not exist there. |
| Prerequisite resolution | Merged draft PR #66's three files into `feat/issue62-segment-temporal-search` as merge commit `04d166946c971536c7b7cfb8cfffe2cacac53d35` so the canonical specification classes exist without rewriting legacy temporal files. Issue #61 remains open upstream until its own PR is merged. |

Relevant merged spatial-temporal changes on `main` before this branch:
`a1910c3` (#20 temporal forms), `91c62a8` (#24 lag issue-time), `a0c64cb` (#54 temporal model families), `d232611` (#56 issue-time leakage), `bfbe2be` (#58 significance ranking), `f749629` (#46 effective-spec fingerprint), `c4bf3df` (#69 Poisson temporal SLSQP acceptance), `698680d` (#70 NB2 temporal SLSQP), and `3f51b00` (#74 remaining NB2 SLSQP acceptance). None of those merges added `metacountregressor/spatial_temporal/`.

No legacy temporal implementation file was modified by this branch:
`temporal_design.py`, `temporal_fitting.py`, `temporal_forms.py`, `temporal_families.py`, and `temporal_models.py` are unchanged relative to `main`.

## 2. Existing production temporal architecture on `main`

### 2.1 Entry points and modules

- `metacountregressor/__init__.py` publicly re-exports the legacy temporal API (`TemporalSpec`, `fit_temporal_model`, `fit_temporal_search`, `TemporalFittedModel`, `TemporalSearchResult`, `TemporalDesign`, etc.).
- `metacountregressor/temporal_design.py` owns legacy `TemporalSpec` (fields `general`, `order`, `calendar`, `event`, `interaction`, `heterogeneity`), `build_temporal_design`, `candidates`, `extended_candidates`, `default_temporal_specs`, and `temporal_neighbours`.
  - General forms: `none`, `hour_dummies`, `fourier` (order 1–3).
  - Calendar: `none`, `weekday`.
  - Event: `none`, `phases`, `relative_linear`, `piecewise`.
  - Interactions: `none`, `distance_phase`, `lanes_clock`, `road_class_phase`, `speed_limit_postgame`.
  - Heterogeneity: `none`, `grouped`, `segment_effects`, `random_coefficients`.
  - No spline basis. Deterministic feature names, reference coding, parent metadata, strong heredity helper and deterministic rank drop (`_rank_drop`) are implemented.
- `metacountregressor/temporal_forms.py` is a separate, older feature builder (`TemporalFormsConfig`, `build_temporal_forms`, `TemporalDesign`, `interaction_features`, `check_identifiability`, `enforce_strong_heredity`).
  - It can create bounded categorical `segment_interactions` / `road_class_interactions` (`ST5_interactions`, `max_interaction_levels=12`) with parent metadata, lags/spatial lags and issue-time-safe features.
  - It is **not** the feature generator used by `fit_temporal_search`; `temporal_families.py` exports it separately and callers must pass selected columns to `ExperimentBuilder`. It does not create splines.
- `metacountregressor/temporal_fitting.py` owns `fit_temporal_model`, `fit_temporal_search`, `TemporalFittedModel`, `TemporalSearchResult`, cache/warm-start handling, fold evaluation and prediction.
  - `_COUNT_FAMILIES = ("poisson", "nb", "nb1")`, `_NB_FAMILIES = ("nb", "nb1")`. There is **no Gaussian branch** in this path.
  - Fits via `ExperimentBuilder.fit_manual_model` / JAX count likelihood with L-BFGS and SLSQP fallback retries.
  - `segment_effects` maps selected temporal columns to `grouped_terms` (`"col:normal"`) with `group_id_col=segment_col`; these are grouped random coefficients integrated over Halton draws, **not** a deterministic reference-coded set of segment fixed effects and segment×basis fixed interactions.
  - Search deduplicates canonical specs and aliased design signatures, ranks by fixture-disjoint held-out deviance with complexity tie-break (`min_improvement`), refits the selected model and can predict/interval/export segment-bin surfaces.
  - It does not apply `significance.py` ranking policies to non-CMF temporal searches; `experiment_package.py` rejects significance modes for non-CMF families.
- `metacountregressor/temporal_models.py` has `TemporalRandomParameterRegressor` (Gaussian and NB2 Gaussian-copula paths) with random coefficients and AR/RW covariance for analysable panels. This is a separate random-parameter estimator, not the temporal discovery search.
- `metacountregressor/temporal_predictions.py` exports `export_segment_bin_predictions` and forecast-surface comparison; it consumes `TemporalFittedModel` / `TemporalSearchResult`.
- `metacountregressor/significance.py` defines `RankingPolicy` modes `bic`, `significance_constrained`, `significance_penalized`, `Term`, `Candidate`, `evaluate`, `rank`, `winner`. It is used by CMF significance ranking paths and general search infrastructure, not wired into `fit_temporal_search` non-CMF ranking.
- `metacountregressor/experiment_package.py` and `metacountregressor/main_hpc.py` provide JAX count likelihoods (`poisson`, `nb`, `nb1`), grouped/random structures, Halton draws, inference/reporting and model search. `main_hpc.gaussian_loglik` exists, but the `temporal_fitting` adapter restricts its search to count families.
- `metacountregressor/GA_CMF_AADT_JAX.py` provides identification/inference and significance reporting for the CMF path, not segment-temporal discovery.

### 2.2 Canonical specification package after merging #61's draft files

The merged specification layer contains only configuration + validation; it contained no compiler, candidate generator, estimator, search or prediction wiring before this branch's work.

Verified properties of the canonical classes (60 existing tests in `tests/test_spatiotemporal_specification.py` pass):

- `SpatialSpec`, `TemporalSpec`, `EventSpec`, `SpatialTemporalSpec` are frozen dataclasses with immutable tuple/mapping proxies; nested `from_dict`/`to_dict`/`canonical_json`/`fingerprint` round-trip deterministically.
- `SpatialSpec` defines unit/coordinates/adjacency/fixed effects/categorical terms/reference levels/intercept.
- `TemporalSpec` defines time column/frequency/time unit/time zone/reference origin/trend (`none`/`linear`/`quadratic`)/cyclic terms (`hour_of_day`, `weekday`, `weekend`, `month`, `quarter`)/harmonics/reference levels. It intentionally has **no legacy fields** `general`, `order`, `calendar`, `event`, `interaction`, `heterogeneity`.
- `EventSpec` defines event id/start/end, non-overlapping half-open relative-time windows, overlap policy, priority, relative time (`none`/`linear`/`quadratic`), and event covariates.
- Interactions validate one spatial/unit term against one enabled temporal/event term; duplicate interactions and undefined terms are rejected.
- `SpatialTemporalSpec` carries exposure/offset semantics separately from features and capability negotiation via `EstimatorCapabilities` / `PR_A_CAPABILITIES`; AR1/CAR declarations are metadata only and are not claimed as implemented likelihoods.
- The package imports no legacy temporal or CMF module (verified by blocking imports in subprocess tests).

Gaps found in the merged specification/legacy system that this task needed to close:

1. No compiler from canonical `SpatialTemporalSpec` to a deterministic design matrix/offset/baseline/schema fingerprint.
2. No canonical candidate generation comparing shared vs genuinely segment-varying temporal profiles.
3. No polynomial/piecewise/spline fields on canonical `TemporalSpec` (only linear/quadratic trend, cyclic and harmonics).
4. No canonical Poisson/NB/Gaussian estimator consuming the specification, with segment fixed effects and deterministic segment×basis interactions.
5. No sparse-segment regularisation or explicit group significance penalties in the canonical path.
6. No frozen-baseline prediction transform with explicit unseen-category/unseen-segment policy or segment-time component decomposition in the canonical package.
7. No canonical route to report unsupported terms/capabilities before fitting.

### 2.1 Existing canonical package entry points (after merging #61's draft files)

Before this branch's implementation the only canonical entry points were the
immutable specification objects exported from
`metacountregressor/spatial_temporal/__init__.py`:

- `SpatialSpec`, `TemporalSpec`, `EventSpec`, `SpatialTemporalSpec`,
  `HarmonicTerm`, `EventWindow`, `InteractionTerm`,
  `StochasticDependenceSpec`, `EstimatorCapabilities`, `SpecificationError`,
  `UnsupportedCapabilityError`, `default_event_windows`;
- capability/contract constants `PR_A_CAPABILITIES`, `CAPABILITY_CONTRACT`,
  `CAPABILITY_DESCRIPTIONS`, and the base capability token strings.

There was no `spatial_temporal/compiler.py`, candidate generator, estimator,
search adapter or prediction wrapper in that package.  The new modules added by
this branch are listed in Section 4.

### 2.2 Existing legacy search/estimator interfaces on `main`

- `metacountregressor.fit_temporal_model` / `temporal_families.fit_temporal_model(frame, outcome_col, spec, *, exposure_col=None, base_terms=(), fixture_col="fixture_id", segment_col="segment_id", group_col=None, family="poisson", R=20, design_config=None, history=None, use_cache=True, warm_start=True, forecast_issue_time=None, feature_provenance=None, forecast_horizon=None)`.
- `metacountregressor.fit_temporal_search(frame, outcome_col, *, specs=None, exposure_col=None, base_terms=(), fixture_col="fixture_id", segment_col="segment_id", group_col=None, family="poisson", R=20, n_splits=2, random_state=0, folds=None, design_config=None, history=None, use_cache=True, warm_start=True, refit=True, min_improvement=1e-9, expand_neighbours=False, forecast_issue_time=None, feature_provenance=None, forecast_horizon=None)`.
- `ExperimentBuilder.fit_manual_model(manual_spec, model, ...)` via `experiment_package.py` / JAX `main_hpc.py`/`GA_CMF_AADT_JAX.py` likelihoods; count families `poisson`, `nb`, `nb1`.
- `TemporalFittedModel.predict` / `predict_interval`; `TemporalSearchResult.predict` / `predict_interval`; `export_segment_bin_predictions` and forecast-surface comparison in `temporal_predictions.py`.
- Standalone feature builder `temporal_forms.build_temporal_forms(frame, TemporalFormsConfig(...))` and `TemporalDesign.matrix(selected)` / `with_heredity(selected)`; callers can pass selected columns to `ExperimentBuilder` search variables, but it is not called by `fit_temporal_search`.
- `significance.evaluate/rank/winner(Candidate, RankingPolicy)` for CMF/general ranking; not part of legacy temporal search.

The canonical package did not have search/estimator interfaces on `main` before this branch; the legacy top-level interfaces remain untouched and their regression tests pass.

## 3. Capability audit (actual `main` HEAD before this branch)

Support is judged from executable code paths and tests, not from class/field names.

| Capability | `main` HEAD finding | Evidence / tests | Material gap |
| --- | --- | --- | --- |
| Poisson | **Supported** in legacy temporal path | `fit_temporal_model` / `fit_temporal_search`, `_COUNT_FAMILIES`, JAX count likelihood; `tests/test_temporal_families.py`, SLSQP acceptance/integration suites | Not available from canonical `SpatialTemporalSpec`; no segment-varying fixed profiles integrated with canonical spec |
| NB / NB1 | **Supported** in legacy temporal path. `family="nb"` is NB2 (dispersion via `nb2_dispersion`, Var = mu + alpha·mu²); `family="nb1"` uses linear variance | `temporal_fitting.py`, `nb_parameterization.py`; tests in `test_temporal_families.py`, `test_temporal_slsqp_fallback_nb2.py`, `test_nb2_slsqp_*` | No canonical spec integration; no segment×basis deterministic profile search |
| Gaussian | **Not supported** by temporal discovery path (`temporal_fitting` rejects non-count families). A separate `TemporalRandomParameterRegressor` has a Gaussian path with AR/random effects for panel time-series models, and `main_hpc.gaussian_loglik` exists, but neither is the temporal discovery/search path | `temporal_fitting.py` `_COUNT_FAMILIES` and family validation; `temporal_models.py`; `main_hpc.py` | No Gaussian temporal discovery from canonical spec; no segment-varying temporal slopes in Gaussian discovery |
| Segment fixed effects | **Partial / not through deterministic temporal search design.** `temporal_design.py` does not emit reference-coded segment dummies. `temporal_forms.py` can emit `segment_main` + `ST5_interactions` but is a standalone feature builder. `heterogeneity="segment_effects"` maps temporal columns to grouped random terms with group IDs, not fixed segment dummies | `temporal_fitting.py::_build_manual_spec` (`grouped_terms`), `temporal_forms.py::interaction_features`; `test_temporal_families.py::test_grouped_and_random...`, `test_temporal_forms.py` segment interaction tests | No canonical deterministic segment fixed-effect compiler/search |
| Segment-varying temporal slopes | **Partial.** `temporal_forms.py` can create bounded segment×time products with heredity metadata for reusable features; `temporal_fitting.py` `segment_effects` uses grouped random coefficients over selected temporal columns. There is no integrated candidate search comparing shared vs deterministic segment-specific profiles across temporal basis families | `temporal_forms.py` `segment_interactions`, `ST5_interactions`; `temporal_fitting.py` heterogeneity mapping; tests above | No canonical spec-driven search; bounded/feature-only path not wired into `fit_temporal_search`; no BIC/held-out shared-vs-varying comparison |
| Random temporal coefficients | **Partial, legacy only.** `TemporalRandomParameterRegressor` supports Gaussian and NB2 copula random coefficients; `temporal_fitting` `heterogeneity="random_coefficients"` creates random terms; grouped terms use grouped random effects | `temporal_models.py`, `tests/test_temporal_families.py`, `test_random_parameter_cmf.py` (CMF random parameters), `test_group_draws_iid.py` | Not implemented in the canonical spatial-temporal path; P0 adapters must reject rather than claim it |
| Partial pooling | **Not explicitly implemented for segment temporal profiles.** Grouped random effects estimate group mean/SD and integrate draws; no empirical-Bayes/hierarchical partial-pooling likelihood or shrinkage for per-segment temporal deviations in the temporal discovery path | `experiment_package.py` grouped mean/SD handling; no partial-pooling API in `temporal_fitting.py`/`temporal_forms.py` | New P0 path provides explicit ridge penalty on segment deviations and must not label it partial pooling |
| Temporal / event interactions | **Supported in legacy paths, with separate mechanisms.** `temporal_design.py` supports phase/clock/road/space/speed conditional interactions and parent heredity; `temporal_forms.py` supports event phase/harmonic interactions with road/segment groups; canonical spec can declare spatial/unit × temporal/event interactions but had no compiler | `tests/test_temporal_families.py` interaction cases, `tests/test_temporal_forms.py` reference/heredity/leakage tests, `tests/test_spatiotemporal_specification.py` | No canonical compiler/fit for interaction terms or segment×event window expansion |
| Inference | **Partial / infrastructure-level.** `significance.py` provides BIC/significance-constrained/significance-penalised ranking and Wald helpers for CMF/general search; `GA_CMF_AADT_JAX.py` reports CMF inference/identification; `temporal_fitting` reports estimates/loglik/AIC/BIC but not coefficient standard errors/p-values; significance ranking modes are rejected for non-CMF searches | `significance.py`, `experiment_package.py` (`run` rejects non-CMF significance modes), `tests/test_significance_ranking.py`, `test_pr57_production_verification.py`, `test_identifiability_diagnostics.py` | No grouped significance penalties or coefficient inference in temporal discovery |
| Out-of-sample prediction | **Supported** in legacy count temporal path | `TemporalFittedModel.predict/predict_interval`, fixture-disjoint held-out predictions in `fit_temporal_search`, `export_segment_bin_predictions`, forecast tests `test_temporal_forecast_snapshots.py`, `test_temporal_event_validation.py`, etc. | Only count families and legacy `TemporalSpec`; no canonical spec -> frozen-baseline transform -> segment-time components; no explicit unseen-segment policy in canonical package |

Additional audit notes:

- `PR_A_CAPABILITIES` on the merged canonical spec accurately excluded AR1/CAR likelihood claims; the canonical spec package made no estimator support claim.
- `temporal_forms.py` distinguishes categorical TOD, harmonics, event phases, lags, spatial lags and bounded interactions, but has no spline construction; it is not a family-specific estimator.
- Legacy `fit_temporal_search` ranks held-out deviance; `significance.py` is not applied there.
- No new likelihood implementation existed in `spatial_temporal/` before this work.

## 4. Implemented branch architecture and trace

New modules (all self-contained; no legacy temporal or CMF imports):

- `metacountregressor/spatial_temporal/specification.py` (merged #61 + backward-compatible extensions):
  - Added optional `hour_bins` (1–24), `polynomial_degree` (0–6), `piecewise_knots`, `spline_knots`, `spline_degree` (1–3) to canonical `TemporalSpec`, with deterministic validation and explicit rejection of conflicting combinations (`trend` + `polynomial_degree`, polynomial + piecewise/spline, spline degree without knots, invalid knot ordering/duplicates).
  - Extended interaction validation for `piecewise`, `polynomial`, `spline`; retained all legacy canonical fields forbidden by existing tests.
  - Added capability tokens `TEMPORAL_POLYNOMIAL`, `TEMPORAL_PIECEWISE`, `TEMPORAL_SPLINES` without changing the existing `CAPABILITY_DESCRIPTIONS` contract set.
- `metacountregressor/spatial_temporal/capabilities.py`:
  - Truthful adapter capability declarations for `poisson`, `nb`/`nb2`, `nb1`, `gaussian`; extended tokens for segment fixed effects, segment-varying temporal effects, sparse-segment regularisation, inference, grouped significance penalties, out-of-sample and segment-time prediction.
  - `RANDOM_TEMPORAL_COEFFICIENTS`, `PARTIAL_POOLING`, `DEPENDENCE_AR1` and `DEPENDENCE_CAR` are **false** for every shipped adapter; `validate_capabilities_for_family` raises `UnsupportedCapabilityError` naming all missing tokens before fitting.
  - `capability_matrix()` exposes the auditable table.
- `metacountregressor/spatial_temporal/compiler.py`:
  - `compile_design` / `compile_spatial_temporal_design` / `SpatialTemporalCompiler` compile `SpatialTemporalSpec` deterministically into `CompiledDesign`:
    - fixed order: intercept → spatial fixed effects → segment indicators → shared temporal (trend/polynomial, cyclic TOD/DOW/weekend/month/quarter, specified harmonics, piecewise hinges, optional truncated-power splines) → event windows/relative time/covariates → interactions;
    - reference coding with frozen baseline levels/references/feature list;
    - interaction expansion with strong parent metadata (categorical/numeric spatial × temporal/event basis, including segment×hour/weekday/Fourier/trend/piecewise/polynomial/spline/event windows/relative time);
    - deterministic rank/collinearity drops with `constant`, `dependent`, `parent_dropped` reasons and optional `strict_rank=True` rejection;
    - typed offset vector separate from features: `log_exposure`, `identity_exposure`, `identity`, or `none`; adjacency/AR1/CAR remain metadata only;
    - deterministic feature names, parameter groups, term provenance, schema/matrix/design fingerprints (row-order invariant content fingerprint);
    - explicit unseen-category/unseen-segment policies (`error`, `zero`/`reference`, `shared` alias for segments).
- `metacountregressor/spatial_temporal/candidates.py`:
  - `generate_candidates` / `generate_candidates_with_report` emits static, shared-family and segment-varying-family candidates from enabled canonical terms, plus full shared/segment-varying candidates, deduplicated by canonical fingerprint. Each `SpatialTemporalCandidate` preserves spec fingerprint, selected form, temporal family and metadata. Unsupported requested families/terms are reported explicitly.
- `metacountregressor/spatial_temporal/estimator.py`:
  - `fit_spatial_temporal_model` / `fit_segment_temporal_model` for Poisson (log), NB2/NB (`"nb"`/`"nb2"`), NB1 and Gaussian (identity) with species-appropriate offsets and capability validation.
  - Maximum likelihood via scaled-coordinate L-BFGS-B with analytic score gradients; NB dispersion optimized on bounded log-alpha; Gaussian sigma²; optional ridge penalty on configurable groups (default `segment_temporal`/`segment_event`, also `segment_varying`/`all`) with recorded penalty and effective degrees of freedom.
  - Coefficient covariance, standard errors, exploratory Wald p-values (dispersion p-value `nan`), grouped Wald inference, AIC/BIC (effective-df BIC plus full-parameter BIC), loglik, model hash, fit metadata and selected-form metadata.
  - Prediction recompiles against frozen baseline, validates columns/categories/segments/offsets/feature provenance, returns means, intervals, and `predict_segment_time` with link-scale component columns (`general_temporal_component`, `event_component`, `segment_fixed_component`, `segment_temporal_component`, etc.) summing to `linear_predictor_total`, with `mu`/`predicted_mean` on response scale.
- `metacountregressor/spatial_temporal/search.py`:
  - `fit_spatial_temporal_search` / `fit_segment_temporal_search` / `search_spatial_temporal_models` implement:
    canonical spec → candidate generation → capability validation **(before compile/fit)** → design compile and canonical/matrix duplicate elimination → fit → metrics (loglik/AIC/BIC/effective_df/penalty/inference) → optional held-out fold predictive deviance → configurable grouped or per-term significance penalties → deterministic ranking (BIC, predictive, or combined) → selected model + selected form metadata.
  - Rejected capabilities, design errors, fit failures and duplicates are recorded; unsupported terms/capabilities are reported; result exposes records, rejected, unsupported, candidate fits, held-out predictions and JSON-safe export.

### 4.1 Production path trace (new canonical route)

1. **Specification**: `SpatialTemporalSpec` (immutable; deterministic fingerprint/serialization) plus `SpatialSpec`, `TemporalSpec`, `EventSpec`, interactions and offset/exposure semantics.
2. **Candidate generation**: `generate_candidates_with_report` yields `static`, shared and segment-varying candidates for enabled temporal families (`categorical_tod`, `day_of_week`, `weekend`, `fourier`, `trend`, `piecewise`, `polynomial`, `spline`, `event`) and full variants; segment-varying candidates add `unit:temporal_term` interactions.
3. **Capability validation**: `validate_capabilities_for_family` checks base + extended required tokens against the family adapter before compile/fit; AR1/CAR, Gaussian log exposure, Poisson identity offset, random coefficients and partial pooling are rejected.
4. **Compilation**: `compile_design` validates columns/offset, creates deterministic reference-coded features, rank/collinearity check and baseline; emits schema/matrix/design fingerprints and typed offset.
5. **Fit**: `fit_spatial_temporal_model` fits penalized/unpenalized Poisson/NB/Gaussian likelihood, records loglik/AIC/BIC/effective_df/dispersion/penalty/convergence and coefficient inference; only converged finite fits enter selection.
6. **Scoring/ranking**: `fit_spatial_temporal_search` computes BIC score plus configurable grouped significance penalty and/or held-out predictive deviance over explicit/time-block folds; deterministic tie-breaks select the winner.
7. **Selected model/prediction**: `SpatialTemporalSearchResult.selected_model` retains spec/baseline/metadata; `predict`, `predict_interval`, `predict_segment_time` validate new frames against frozen levels and unseen policies and return reproducible segment-time predictions and components.

## 5. Capability table after implementation

| Capability | Poisson | NB2 / NB1 | Gaussian | Notes |
| --- | --- | --- | --- | --- |
| Shared temporal basis (TOD/DOW/weekend/Fourier/trend/poly/piecewise/spline/event) | Supported | Supported | Supported | Canonical compiler + fitter/search |
| Segment fixed effects (reference-coded) | Supported | Supported | Supported | Included explicitly in fitting/search; compiler controls via `include_unit_effects` |
| Segment-varying temporal slopes (deterministic fixed/profile deviations) | Supported | Supported | Supported | Full segment×basis interactions with strong parent hierarchy; shared vs varying candidates |
| Sparse-segment regularisation | Supported (ridge) | Supported (ridge) | Supported (ridge) | Explicitly ridge-penalised segment deviations, not random coefficients |
| Random temporal coefficients | Not implemented / rejected | Not implemented / rejected | Not implemented / rejected | Capability table false; no false claim from class/config names |
| Partial pooling | Not implemented | Not implemented | Not implemented | Ridge shrinkage is recorded and named as such; not claimed as empirical-Bayes partial pooling |
| Temporal/event interactions | Supported | Supported | Supported | Spatial/unit × basis/event windows/relative time/covariates; event terms zero on non-event/outside-window rows |
| Inference | Supported (Wald SE/p, group Wald) | Supported (Wald SE/p, group Wald) | Supported (Wald SE/p, group Wald) | p-values exploratory during search; dispersion p-value `nan` |
| Out-of-sample prediction | Supported | Supported | Supported | Frozen training baseline, unseen policies, predictive fold scoring |
| Segment-time prediction/export | Supported | Supported | Supported | `predict_segment_time` with link components and offset semantics |
| Exposure/offset semantics | log exposure | log exposure | identity exposure / identity additive offset | Cross-family unsupported combinations rejected before fit |

## 6. Tests and results (synthetic-labelled acceptance)

Added tests:

- `tests/test_spatiotemporal_compiler.py` (issue #62 ST-A01/A02 compiler coverage; all fixtures synthetic):
  hand-calculated harmonic/weekday/segment/offset columns, repeated compile, row-order invariance, spatial-only/temporal-only concatenation ordering, rank drop/strict rejection, unseen level/segment policies, compiler wrapper equivalence.
- `tests/test_spatiotemporal_segment_temporal.py` — **SVT01–SVT15** acceptance coverage (all synthetic, fixed seeds, labelled in module docstring):
  - SVT01 truthful capability registry/canonical serialization;
  - SVT02 compiler determinism/row order/rank/unseen policy;
  - SVT03 all temporal basis families operational compile/fit;
  - SVT04 Poisson synthetic segment-varying TOD selection;
  - SVT05 shared-truth rejection of segment-varying;
  - SVT06 Gaussian varying Fourier + identity offset prediction;
  - SVT07 NB2 varying Fourier + dispersion + NB1 smoke;
  - SVT08 sparse-segment ridge shrinkage/effective-df/penalty;
  - SVT09 event windows hand calculations, non-event/outside zero, segment-varying event selection;
  - SVT10 hierarchy/parent-drop/unsupported combinations/AR1 capability rejection;
  - SVT11 full spec-to-prediction workflow, metadata preservation, duplicate canonical/matrix elimination, JSON export;
  - SVT12 held-out predictive ranking/folds/metrics;
  - SVT13 grouped and per-term significance penalties + unsupported-term reporting;
  - SVT14 exposure/offset semantics, prediction-time validation, unseen segment/category and provenance checks;
  - SVT15 independent prediction cross-checks and component sum checks for Poisson/NB/Gaussian.

Executed in this environment:

- `pytest tests/test_spatiotemporal_specification.py tests/test_spatiotemporal_compiler.py tests/test_spatiotemporal_segment_temporal.py -q` → **80 passed**.
- `pytest tests/test_temporal_families.py tests/test_temporal_forms.py -q` → **76 passed** (existing legacy regression tests unchanged).

## 7. Deliberate non-claims / follow-up boundaries

- No empirical Suncorp or real-data performance claim: all new tests/fixtures are explicitly synthetic.
- No stochastic AR1/CAR likelihood implementation: declarations are metadata only and rejected by all current adapters unless a future adapter advertises those tokens.
- No random-temporal-coefficient or empirical-Bayes partial-pooling likelihood: capability matrix reports both unsupported; sparse-segment regularisation is deterministic ridge shrinkage toward the shared temporal profile.
- Optional spline basis is a deterministic truncated-power basis with explicit knots/degree, not the legacy scope's excluded spline search; it is opt-in and absent by default.
- Full issue-time forecasting/rolling snapshot integration (#65) is not re-implemented here; the new prediction path validates optional feature provenance availability and freezes training transformations, while the legacy issue-time suite remains unchanged and green.
- No CMF coupling or legacy temporal file edits were introduced; the canonical `spatial_temporal` package remains independently importable.
