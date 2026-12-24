# Hierarchical CMF modelling: capability audit

What the production code can do, and the evidence for it.

- **Audited code:** metacountregressor 1.0.229, commit
  `7e697c180bd671e6a065fa5fc13f8ea7536ecb51`, plus the fixes listed under
  [Defects](#defects-found).
- **Equations:** `paper_preprint/main.tex` of the manuscript repository, commit
  `cbd9da20b94e22f143fbb81465ddb256971eac7d`.

| Status | Meaning |
|---|---|
| TESTED | A test in this repository checks the production code against an independent calculation, a known truth, or the behaviour the item asks for. |
| IMPLEMENTED | The code exists and runs. No test here establishes the property, so do not cite it as validated. |
| MISSING | No production code does this. |
| BLOCKED | Cannot be done until another item is finished. |

`tests/test_cmf_capability_audit.py` reads this file. It fails if a cited
function or test does not exist, or if an item claims TESTED without a test.

## Two production engines

The package has two estimators for the same mean equation. A result from one is
not evidence about the other.

| | Two-tier engine | Mixed engine |
|---|---|---|
| Module | `GA_CMF_AADT_JAX.py` | `main_hpc.py` |
| Used by | `run_agds_search`, `refit_and_report`, the manuscript archives | `ExperimentBuilder`, `CMFExperimentBuilder` |
| Correlated random terms | one correlation shared by all pairs, chosen from a grid (0, 0.3, 0.6) | full covariance, estimated through a Cholesky factor |
| Sample size in BIC | rows | panels |
| "GSE" | none | gradient-score loadings (see WP6) |

For fixed effects they return the same log-likelihood, BIC, coefficients and
predictions (`test_cmf_capability_audit.py::test_both_engines_fit_the_same_two_tier_model`).

## Equation to function

| Manuscript equation | Production function |
|---|---|
| `eq:hierarchical`, `eq:mp_eta` (mean, elasticity) | `GA_CMF_AADT_JAX.py::_fixed_ll`, `cmf_agds_search.py::aadt_elasticity`, `cmf_counterfactual.py::predict_cmf_mean` |
| `eq:rp_draw` (mixing distributions) | `GA_CMF_AADT_JAX.py::shape_draws` |
| simulated likelihood | `GA_CMF_AADT_JAX.py::_mixed_ll`, `main_hpc.py::mixed_model_loglik` |
| `eq:mp_density` (Poisson, NB2) | `GA_CMF_AADT_JAX.py::_fixed_ll`, `main_hpc.py::nb2_loglik` |
| parameter count and BIC | `GA_CMF_AADT_JAX.py::count_params`, `cmf_agds_search.py::refit_and_report` |
| `eq:mp_insig` (insignificance count) | `GA_CMF_AADT_JAX.py::evaluate_model` (also counts `alpha0` and `beta0`; the equation counts tier terms only) |
| `eq:cmf-characteristic`, `eq:cmf-general` | `cmf_catalogue.py::derive_cmf`, `cmf_counterfactual.py::counterfactual_cmf` |
| `eq:cmf-quadratic` | `functional_forms.py::fit_forms` with `cmf_counterfactual.py::counterfactual_cmf` |
| `eq:cmfvar` (population-average CMF) | `cmf_catalogue.py::mixing_mgf`, `cmf_counterfactual.py::counterfactual_cmf` |
| `eq:rand_elasticity` (random base elasticity) | none in the two-tier engine: `beta0` is always fixed there |

## Capability matrix

### WP2: functional forms and exposure

| ID | Capability | Status | Evidence |
|---|---|---|---|
| FF01 | Linear direct effect | TESTED | `test_cmf_forms_and_exposure.py::test_ff01_linear_direct_effect` |
| FF02 | Quadratic direct effect | TESTED | `test_cmf_forms_and_exposure.py::test_ff02_quadratic_direct_effect_depends_on_the_starting_value` |
| FF03 | Logarithmic transform | TESTED | `test_cmf_forms_and_exposure.py::test_ff03_logarithmic_effect_is_a_power_of_the_ratio` |
| FF04 | Nonlinear elasticity modifier | TESTED | `test_cmf_forms_and_exposure.py::test_ff04_nonlinear_elasticity_modifier` |
| FF05 | Direct and interaction effect together | TESTED | `test_cmf_forms_and_exposure.py::test_ff05_direct_and_interaction_effect_of_one_covariate`, `test_cmf_forms_and_exposure.py::test_ff05_derive_cmf_uses_both_tiers` |
| FF06 | Predictions unchanged by standardisation | TESTED | `test_cmf_forms_and_exposure.py::test_ff06_predictions_do_not_depend_on_standardisation`, `test_cmf_forms_and_exposure.py::test_ff06_frozen_forms_keep_the_training_constants` |
| EXP01 | Length offset applied once | TESTED | `test_cmf_forms_and_exposure.py::test_exp01_length_offset_is_applied_exactly_once` |
| EXP02 | AADT elasticity estimated, not imposed | TESTED | `test_cmf_forms_and_exposure.py::test_exp02_aadt_elasticity_is_estimated_not_imposed` |
| EXP03 | Segment-length scaling | TESTED | `test_cmf_forms_and_exposure.py::test_exp03_segment_length_scaling` |
| EXP04 | Analytic and numerical elasticity agree | TESTED | `test_cmf_forms_and_exposure.py::test_exp04_analytic_and_numerical_elasticity_agree` |
| EXP05 | CMFs in physical units | TESTED | `test_cmf_forms_and_exposure.py::test_exp05_cmf_is_in_physical_units` |
| EXP06 | Marginal CMFs with random coefficients | TESTED | `test_cmf_forms_and_exposure.py::test_exp06_marginal_cmf_matches_quadrature` |

### WP3: random parameters

| ID | Capability | Status | Evidence |
|---|---|---|---|
| RP01 | Zero variance reduces to the fixed model | TESTED | `test_cmf_numerical_verification.py::test_random_parameter_quadrature_zero_limit_and_gradient` |
| RP02 | Recovery of known means and spreads | TESTED | `test_cmf_random_and_correlated.py::test_independent_random_parameters_are_recovered`. Needs enough draws, see below |
| RP03 | Boundary variance test | TESTED | `test_random_parameter_cmf.py::test_boundary_lrt_pvalue_is_the_mixture`, `test_cmf_selection_audit.py::test_sig06_boundary_test_detects_real_heterogeneity_only` |
| RP04 | Simulated likelihood against quadrature | TESTED | `test_cmf_numerical_verification.py::test_random_parameter_quadrature_zero_limit_and_gradient`, `test_cmf_random_and_correlated.py::test_two_term_likelihood_matches_quadrature`, `test_cmf_random_and_correlated.py::test_simulated_likelihood_converges_with_the_number_of_draws` |
| RP05 | Conditional and marginal CMFs | TESTED | `test_cmf_forms_and_exposure.py::test_exp06_marginal_cmf_matches_quadrature` |
| RP06 | Weak-identification diagnostics | TESTED | `test_structure_diagnostics.py::test_identification_report_flags_flat_sigma` |

### WP4: correlated random parameters

| ID | Capability | Status | Evidence |
|---|---|---|---|
| CR01 | Independent random parameters | TESTED | `test_cmf_random_and_correlated.py::test_two_term_likelihood_matches_quadrature`, `test_cmf_random_and_correlated.py::test_independent_random_parameters_are_recovered` |
| CR02 | Positive correlation recovered | TESTED | Mixed engine: `test_cmf_random_and_correlated.py::test_mixed_engine_recovers_the_correlation` |
| CR03 | Negative correlation recovered | TESTED | Mixed engine: `test_cmf_random_and_correlated.py::test_mixed_engine_recovers_the_correlation`. Two-tier engine, sign only: `test_cmf_random_and_correlated.py::test_correlation_grid_finds_the_sign_and_charges_one_parameter` |
| CR04 | Covariance is positive semi-definite | TESTED | `test_cmf_random_and_correlated.py::test_impossible_common_correlation_is_rejected`, `test_cmf_random_and_correlated.py::test_mixed_engine_recovers_the_correlation` |
| CR05 | Correlated likelihood | TESTED | `test_cmf_random_and_correlated.py::test_two_term_likelihood_matches_quadrature`, `test_cmf_random_and_correlated.py::test_mixed_engine_correlated_likelihood_matches_quadrature` |
| CR06 | Non-normal marginals | TESTED | `test_cmf_random_and_correlated.py::test_correlated_marginals_do_not_depend_on_variable_order`, `test_prediction_levels.py::test_correlated_transform_matches_independent_marginal` |
| CR07 | Covariance parameters counted | TESTED | `test_cmf_random_and_correlated.py::test_correlation_grid_finds_the_sign_and_charges_one_parameter`, `test_cmf_random_and_correlated.py::test_mixed_engine_correlated_likelihood_matches_quadrature` |
| CR08 | CMFs under correlated heterogeneity | TESTED | `test_cmf_forms_and_exposure.py::test_exp06_correlated_normal_coefficients_and_unsupported_cases`, `test_cmf_random_and_correlated.py::test_expected_crashes_with_correlated_non_normal_terms`, `test_cmf_random_and_correlated.py::test_reported_spread_under_a_variance_helper_is_the_engines` |

Choosing a correlation from a grid is model selection. It gives no standard
error for the correlation, and should not be described as estimating it. The
mixed engine does estimate it.

The default grid has no negative value, but a fitted sigma may be negative, and
two sigmas of opposite sign turn `rho` into `-rho`. The CMF catalogue shows only
the size of each sigma, so read the sign from `refit_and_report(...).correlation`.
With three or more random terms the engine still allows only one common size of
correlation.

**Number of draws.** The simulated likelihood is right, but converges slowly
when some counts are large. In the recovery data (2,500 rows, a maximum count
of 65) the first sigma is 0.70 with 200 draws, 0.62 with 1,000 and 0.61 by exact
integration; the truth is 0.60. Too few draws overstate heterogeneity and move
the log-likelihood by more than the usual BIC differences. Refit any random
parameter result with more draws until it stops moving. The archived Washington
model is a useful guide: at its reported coefficients the log-likelihood is
-897.08 with the 500 draws used and -897.57 with 10,000, about one BIC point. At
the 60 draws used while searching, three seeds give -898.3, -904.5 and -913.4,
so differences of a few BIC points between candidates there are noise. For independent normal
terms without a pooling group, `integration="aghq"` avoids simulation.

### WP5: significance-aware selection

| ID | Capability | Status | Evidence |
|---|---|---|---|
| SIG01 | Zero penalty reproduces the BIC ranking | TESTED | `test_cmf_selection_audit.py::test_sig01_zero_penalty_reproduces_bic_ranking` |
| SIG02 | Insignificant terms penalised | TESTED | `test_cmf_selection_audit.py::test_sig02_and_sig07_each_penalty_is_charged_once` |
| SIG03 | Ranking responds to the penalty consistently | TESTED | `test_cmf_selection_audit.py::test_sig03_raising_the_penalty_changes_the_ranking_once` |
| SIG04 | Missing p-values handled explicitly | TESTED | `test_cmf_selection_audit.py::test_sig04_unavailable_inference_is_not_called_insignificant` |
| SIG05 | Mean and variance evidence kept apart | TESTED | `test_cmf_selection_audit.py::test_sig05_variance_evidence_is_separate_from_the_mean` |
| SIG06 | Boundary-aware variance test | TESTED | `test_cmf_selection_audit.py::test_sig06_boundary_test_detects_real_heterogeneity_only` |
| SIG07 | No double counting | TESTED | `test_cmf_selection_audit.py::test_sig02_and_sig07_each_penalty_is_charged_once`, `test_cmf_selection_audit.py::test_sig07_pareto_front_can_use_bic_without_the_penalty` |
| SIG08 | Deterministic ranking | TESTED | `test_cmf_selection_audit.py::test_sig08_ranking_is_deterministic` |
| SIG09 | Limits of post-selection inference reported | TESTED | `test_cmf_selection_audit.py::test_sig09_search_output_reports_its_parts_and_its_limits` |
| SIG10 | Hard constraints and soft penalties separate | TESTED | `test_cmf_selection_audit.py::test_sig10_hard_and_soft_rules_are_separate` |

The default mode is called `bic` but ranks by **BIC + 5 per insignificant
term**, the rule the archived searches used. It is unchanged. The output now
states the BIC, the penalty and the sum separately. To rank by BIC alone, pass
`insignificance_penalty=0.0` to `run_agds_search`. The default Pareto mode has
the penalty in its BIC objective and the insignificance count as its second
objective; the same argument separates them.

The screen also covers the two intercepts, whose p-values depend on the units
of the covariates. `RankingPolicy(exempt_terms=("alpha0", "beta0"))` removes
them, which matches `eq:mp_insig`.

### WP6: structural equations (GSE)

Here GSE means a system in which an endogenous variable, such as a treatment or
a speed, has its own equation. **No production code does this.** Two existing
features have similar names and do something else:

- `gse` in the mixed engine and in `random_parameter_structure.py` shifts the
  mean of a random coefficient by a *gradient score* of the fixed model.
- `RPStructuralSpec` lets observed covariates shift the mean and spread of a
  random coefficient. Its outcome equation is the only equation.

Neither corrects for endogeneity, and neither is evidence for this section.

| ID | Capability | Status | Evidence |
|---|---|---|---|
| GSE01 | Recursive system recovered | MISSING | |
| GSE02 | Simultaneous system identified | MISSING | |
| GSE03 | Correlated disturbances | MISSING | |
| GSE04 | Joint GSE and Poisson likelihood | MISSING | |
| GSE05 | Joint GSE and NB2 likelihood | MISSING | |
| GSE06 | Joint estimation with independent random parameters | MISSING | |
| GSE07 | Joint estimation with correlated random parameters | MISSING | |
| GSE08 | Unidentified systems rejected | MISSING | |
| GSE09 | Structural counterfactual CMFs | MISSING | |
| GSE10 | Reduction to the model without GSE | MISSING | |

### WP7: manuscript experiments

These follow PRs 1 to 3 and have not been run as part of this audit.

| ID | Experiment | Status | Waiting for |
|---|---|---|---|
| E1 | Washington, fixed against random parameters | BLOCKED | PR 2 |
| E2 | Queensland, forms and elasticity stability | BLOCKED | PR 2 |
| E3 | Maine, climate variables and NB2 | BLOCKED | PR 2, and the data question below |
| E4 | Synthetic recovery | BLOCKED | PR 2 |
| E5 | Independent against correlated random parameters | BLOCKED | PR 2 |
| E6 | BIC only against significance-aware selection | BLOCKED | PR 2 |
| E7 | Hierarchical against GSE-hierarchical | BLOCKED | PR 3 |

Data question: in the manuscript repository `data/maine_rural_int.csv` and
`data/rural_int_qld.csv` are the same file (SHA-256 `af883aca4c19ff48...`), one
named for Maine and one for Queensland. Its origin needs confirming before E3.

## Defects found

Each was reproduced on the audited commit. The tests named fail there and pass
with the fixes.

| Defect | Effect | Test |
|---|---|---|
| `derive_cmf` ignored the elasticity effect of a variable that is in both tiers | A CMF of 1.22 where the model implies 1.72 | `test_cmf_forms_and_exposure.py::test_ff05_derive_cmf_uses_both_tiers` |
| `expand_forms`, applied to a scenario, re-centres it | A uniform change can disappear and give a CMF of 1. Use the new `fit_forms` | `test_cmf_forms_and_exposure.py::test_ff06_frozen_forms_keep_the_training_constants` |
| The search cache ignored the grouping factor | A pooled model could receive the score of the unpooled one (1511.6 for 1408.3) | `test_cmf_selection_audit.py::test_pooled_and_unpooled_models_do_not_share_a_cached_score` |
| `run_agds_search` reported the penalised score as `bic_raw`, and `CMFMetaheuristicObjective` reported it as `bic` in its ranking summary | A "BIC" 5 points too high per insignificant term | `test_cmf_selection_audit.py::test_sig09_search_output_reports_its_parts_and_its_limits`, `test_cmf_selection_audit.py::test_the_other_cmf_search_reports_the_same_parts` |
| No function predicted expected crashes or a marginal CMF for the two-tier engine | Added as `predict_cmf_mean` and `counterfactual_cmf` | `test_cmf_forms_and_exposure.py::test_exp06_marginal_cmf_matches_quadrature` |

Random parameters and correlation:

| Defect | Effect | Test |
|---|---|---|
| Correlated uniform and triangular coefficients in the mixed engine were scaled by the Cholesky diagonal, not the marginal SD | The fitted distribution depended on the order of the variables: SD 0.35 and range 0.6 where 0.41 and 1.0 were meant | `test_cmf_random_and_correlated.py::test_correlated_marginals_do_not_depend_on_variable_order` |
| `conditional_cmf_from_fit` let a variance helper move only the diagonal, while the engine scales the whole row | A reported spread of 0.30 where the fitted model has 0.07, and a "floor" that does not exist | `test_cmf_random_and_correlated.py::test_reported_spread_under_a_variance_helper_is_the_engines` |
| `refit_and_report` with `integration="ghq"` dropped the quadrature weights | A log-likelihood of -227.6 where simulation gives -210.2 | `test_cmf_random_and_correlated.py::test_quadrature_report_uses_its_weights` |
| Quadrature ignored mixing distributions, correlation and pooling groups | Independent normals were fitted without a warning. These requests now raise | `test_cmf_random_and_correlated.py::test_quadrature_refuses_what_it_would_ignore` |
| The final report left the correlation out of the parameter count | BIC lower than the search's by log(n) when the correlation is not zero | `test_cmf_random_and_correlated.py::test_correlation_grid_finds_the_sign_and_charges_one_parameter` |

In the functional-form and selection part, rankings and selected models are
unchanged, except in a search with
`group_choices`, where the cache defect could have altered them. The archived
manuscript runs in `results/mario_*_best_fixed` use simulation and a zero
correlation, so the defects in the second table do not reach them. No manuscript
number was changed. The archived pooling comparison was produced by separate
refits, not by a grouped search.

Known and left as they are:

- `boundary_lrt` returns 1.0 and `boundary_lrt_pvalue` returns 0.5 when the
  likelihood ratio is zero. Neither can lead to a rejection.
- The two engines define the sample size in BIC differently (rows, panels), so
  their BIC values are comparable only with one row per panel.

## Reproducing the evidence

```
pip install -e ".[dev]"
python -m pytest tests/test_cmf_forms_and_exposure.py tests/test_cmf_selection_audit.py tests/test_cmf_random_and_correlated.py tests/test_cmf_capability_audit.py
```
