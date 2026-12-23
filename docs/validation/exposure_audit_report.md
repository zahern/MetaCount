# Exposure Handling Audit Report (EXP-M01–EXP-M15)

All data in this audit and its tests are **synthetic**. No empirical claim is
made. This report covers MetaCount's production exposure path and the fixes
made for the exposure-handling audit issue.

## 1. Exposure inventory across production paths

| Path | Exposure support | Offset / parameter treatment |
| --- | --- | --- |
| Poisson `ExperimentBuilder` / `CountModel` / `build_model_from_manual_spec` | Supported | `offset_col` is added to the log linear predictor in `build_eta` with coefficient exactly 1; it is not in `params`, `fixed_names`, `param_index`, or the coefficient table and therefore has no SE/p-value/significance penalty. An exposure covariate passed in `fixed_terms` (normally `log(exposure)`) is an ordinary estimated coefficient. |
| NB2 / NB1 `ExperimentBuilder` / `CountModel` | Supported | Same offset/parameter split as Poisson; NB2 dispersion remains a separate estimated log-alpha parameter. |
| Gaussian / Tobit / lognormal linear paths | Supported with identity-scale offset semantics | `offset_col` enters `eta` additively on the model's linear-predictor scale; raw exposure must not be passed as a log offset. |
| Latent-class Poisson/NB2 | Supported | `build_eta` adds the same offset array to every class; class mixture predictions and class probabilities integrate the offset per class. |
| Random-parameter NB2 | Supported | Fixed log offset is outside the parameter vector; random coefficients and random means/SDs remain estimated parameters and are not interchangeable with an offset. |
| `nested_validation.py` count workflow | Supported | `offset` must already be on the log scale; candidates cannot list it as a feature. |
| Estimated/constrained exposure elasticity | Added/verified | Estimated elasticity uses an ordinary `log(exposure)` fixed covariate. Constrained elasticity uses new `coefficient_bounds` in `ExperimentBuilder.fit_manual_model`, mapped by fixed coefficient name, and verified after bounded refit. |
| Regularised/nonlinear exposure | Supported through existing fixed/bounded coefficients, L2/PARTE/RP mechanisms, and ordinary interaction columns | No silent transform; explicit derived columns are required. |

## 2. Defects identified and corrected

1. **Silent missing-offset conversion (EXP-M13)** — `main_hpc.extract_offset`
   previously converted missing/non-numeric values to zero offset. Missing
   exposure is unobserved exposure, not unit exposure. It now rejects missing,
   non-numeric and non-finite offsets with explicit `ValueError` diagnostics.
2. **Constrained coefficient refit could reject a binding constraint** —
   `ExperimentBuilder._bounded_refit` only accepted a bounded candidate when its
   objective was no worse than the unconstrained start. When constraints bind,
   the constrained optimum legitimately has a higher objective. The refit now
   accepts feasible candidates away from an infeasible start, clips to bounds,
   and the new `coefficient_bounds` path fails closed if a constrained
   coefficient violates its declared interval.
3. **Count searches rejected significance-aware ranking (EXP-M10)** —
   `ExperimentBuilder.run` previously rejected non-CMF significance policies.
   Count `StructureEvaluatorLC` searches now refit finalists and rank through
   `family_search.rerank_count_result` + `significance.rank`. Fixed offset
   columns are excluded from `Candidate.terms`; estimated terms retain their
   standard errors/p-values and configured penalties. Linear/duration wrappers
   still reject unsupported ranking modes explicitly.
4. **Latent-class EM convergence diagnostics (EXP-M14)** — `fit_manual_model`
   now requests EM traces when available, records `em_iterations`,
   `em_final_delta_ll`, `em_converged`, `em_cap_hit`, class shares/collapse and
   attempt errors in `em_diagnostics`, while failed polish/convergence checks
   still exclude a candidate rather than letting it win ranking.

## 3. Explicit exposure policy

Implemented in `metacountregressor/exposure_audit.py` and documented in
`DEFAULT_EXPOSURE_POLICY`:

- raw exposure for log transform: strictly positive, finite, numeric; never
  silently logged or clipped;
- log-offset: numeric, finite, non-missing on every row; negative finite
  offsets are valid (exposure < 1); coefficient is fixed at 1 and not an
  estimated parameter;
- estimated elasticity: ordinary `log(exposure)` fixed effect with uncertainty
  and significance ranking;
- constrained elasticity: explicit lower/upper bounds checked after bounded
  refit;
- prediction: no clipping; extreme predictions, out-of-range exposures, and
  largest per-row SSE contribution/concentration are detected and reported;
  overflow/non-finite predictions fail closed with a clear error.

## 4. Tests

`tests/test_exposure_audit.py` contains **EXP-M01–EXP-M15**:

- EXP-M01 Poisson offset oracle (likelihood, predictions, offset exclusion);
- EXP-M02 NB2 offset oracle, dispersion parameterisation and predictions;
- EXP-M03 estimated exposure elasticity synthetic recovery;
- EXP-M04 constrained exposure bounds;
- EXP-M05 latent-class offset applied to every class + independent mixture
  log-likelihood/mean reconstruction;
- EXP-M06 JAX analytical gradients vs finite differences (Poisson/NB2);
- EXP-M07 training-only frozen preprocessing scaler/leakage checks;
- EXP-M08 fit/predict exposure semantics on out-of-sample exposures;
- EXP-M09 production search selects fixed offset vs estimated elasticity on
  distinct synthetic fixtures;
- EXP-M10 significance-aware production ranking excludes fixed offset and
  penalizes estimated terms;
- EXP-M11 extreme-prediction, extrapolation and SSE-concentration diagnostics;
- EXP-M12 production model replacement reproduces predictions and exposure
  metadata;
- EXP-M13 zero/negative/missing/nonfinite/extreme exposure validation and
  fail-closed overflow handling;
- EXP-M14 EM convergence/cap-hit/attempt diagnostics and failed candidate
  exclusion from significance selection;
- EXP-M15 end-to-end production search, ranking, fitting, replacement and
  held-out prediction.

## 5. E04-A reproduction status

No frozen E04-A held-out artifact/data file is present in this repository. The
E04-A numbers in the audit issue are therefore treated as reported external
results and are **not** claimed as reproduced here. The production failure
modes they describe (extreme predictions driven by large exposure
extrapolation and observation-level SSE concentration) are now detected by
`diagnose_predictions` without altering historical artifacts or clipping
predictions.

## 6. Environment and reproducibility

Audit run date: 2026-12-23. Local test environment: Python 3.12.13, numpy 2.5.5,
pandas 3.1.2, scipy 1.18.1, JAX/JAXLIB 0.11.1, statsmodels 0.15.0. Package
version remains `1.0.228` in this branch until a release is cut; no legacy
temporal implementation file was changed.
