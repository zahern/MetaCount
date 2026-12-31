# metacountregressor

**Describe the outcome. Set the rules. Let the search find the model.**

`metacountregressor` is a JAX-first Python package for hierarchical model fitting
and metaheuristic-driven structure search. It searches over variables, fixed and
random effects, zero inflation, latent classes, and heterogeneity, then fits the
winning specification with simulation-based maximum likelihood.

One API covers count, CMF, duration, linear, Tobit, survival, multivariate, and
latent-class models. The same search can also produce a Bayesian specification,
run on HPC, or be driven interactively by the built-in copilot.

**Install:** `pip install metacountregressor`

**Jump to a search:**
[Count](https://github.com/zahern/MetaCount#count-search) |
[CMF](https://github.com/zahern/MetaCount#cmf-search) |
[Duration](https://github.com/zahern/MetaCount#duration-search) |
[Linear](https://github.com/zahern/MetaCount#linear-search) |
[Tobit](https://github.com/zahern/MetaCount#tobit-search) |
[Survival](https://github.com/zahern/MetaCount#survival-search) |
[Multivariate](https://github.com/zahern/MetaCount#multivariate-search) |
[Latent class](https://github.com/zahern/MetaCount#latent-class-search) |
[Bayesian](https://github.com/zahern/MetaCount#bayesian-compilation) |
[HPC](https://github.com/zahern/MetaCount#hpc-search)

---

## Choose your search

Pick the row that matches your outcome. Each row links to the detailed section
and, where available, to a runnable notebook.

| Your outcome or requirement | Search family | What the search chooses | Start here |
| --- | --- | --- | --- |
| Crash, injury, or other counts | `count` | Variables, fixed/random effects, ZI, latent classes, heterogeneity | [Count search](https://github.com/zahern/MetaCount#count-search) / [01 notebook](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/01_crash_frequency_search.ipynb) |
| Crash modification factors | `cmf` | Baseline effects plus AADT interactions | [CMF search](https://github.com/zahern/MetaCount#cmf-search) / [03 notebook](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/03_cmf_aadt_search.ipynb) |
| Hierarchical safety performance function | `hierarchical_spf` | Component A terms, AADT exponent terms, random levels, exponent form | [Hierarchical SPF / CMF search](https://github.com/zahern/MetaCount#hierarchical-spf--cmf-search) |
| Positive duration or time-to-event | `duration` | Variables, random parameters, latent classes | [Duration search](https://github.com/zahern/MetaCount#duration-search) / [Tutorial.ipynb](https://github.com/zahern/MetaCount/blob/main/Tutorial.ipynb) |
| Continuous outcome such as speed or cost | `linear` | Variables, random parameters, latent classes | [Linear search](https://github.com/zahern/MetaCount#linear-search) / [04 notebook](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/04_linear_speed_prediction.ipynb) |
| Continuous outcome censored at a lower bound | `tobit` | Variables, random parameters, latent classes | [Tobit search](https://github.com/zahern/MetaCount#tobit-search) |
| Survival time with right-censoring | `survival` | Variables, random parameters, heterogeneity | [Survival search](https://github.com/zahern/MetaCount#survival-search) |
| Several correlated counts per person | `multivariate` | Variables for each activity plus copula dependence | [Multivariate search](https://github.com/zahern/MetaCount#multivariate-search) |
| Unobserved segments or classes | `count` + LC | Membership variables and class-specific effects | [Latent-class search](https://github.com/zahern/MetaCount#latent-class-search) / [02 notebook](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/02_latent_class_fc_validation.ipynb) |
| Bayesian uncertainty for a chosen structure | `bayesian` | Posterior of the selected specification | [Bayesian compilation](https://github.com/zahern/MetaCount#bayesian-compilation) |
| Many candidates or a long HPC run | any | Parallel seeds, checkpoints, warm starts | [HPC search](https://github.com/zahern/MetaCount#hpc-search) / [05 notebook](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/05_batch_script_tutorial.ipynb) |

Not sure which family fits? Run `builder.suggest_config()` or open the copilot
and let it propose a starting specification.

---

## Install

```bash
pip install metacountregressor
```

Optional extras:

```bash
pip install "metacountregressor[bayesian]"   # PyMC compiler
pip install "metacountregressor[gis]"        # GIS / spatial helpers
pip install "metacountregressor[full]"       # all optional dependencies
pip install -U "jax[cuda]"                   # GPU-enabled JAX
```

Check the installation, including a small NB2 fit:

```bash
python -m metacountregressor.doctor --smoke
```

[Installation guide](https://github.com/zahern/MetaCount/blob/main/docs/installation.md):
setup scripts for Windows, Linux and HPC, and troubleshooting.

To work on the package itself:

```bash
git clone https://github.com/zahern/MetaCount.git
cd MetaCount
python -m pip install -e .
```

### Optional: let the copilot write the specification

From version **1.0.216**, the installed package includes an interactive
experiment-setup wizard:

```bash
metacount-copilot
```

or:

```python
from metacountregressor import run_cli
run_cli()
```

The wizard reads your data file, asks for the response and model family,
proposes a pruned variable catalogue and a tiered constraint hierarchy, then
supports `/run`, `/diagnose`, `/apply`, and `/rerun` from the same prompt. It
can also drive the Delphos reinforcement-learning search:

```bash
python -m metacountregressor.copilot
```

---

## The four-step workflow

Every search follows the same path:

```text
1. Load data  ->  2. Set constraints  ->  3. Search  ->  4. Fit and interpret
```

| Step | What you write | What happens |
| --- | --- | --- |
| **1. Load** | `ExperimentBuilder(df, id_col, y_col, offset_col)` | Validates columns and builds the model data |
| **2. Constrain** | `ModelConstraints()` | Restricts which roles and distributions the search may use |
| **3. Search** | `builder.run(evaluator, algo='sa')` | Metaheuristic search minimises BIC over candidate structures |
| **4. Fit** | `builder.fit_manual_model(result['model_spec'])` | Final JAX maximum likelihood fit with standard errors |

The search decides **which variables enter**, whether each coefficient is
**fixed or random**, and whether the model needs **zero inflation**, **latent
classes**, or **heterogeneity in means**. You decide which of those choices are
allowed.

---

## Quick start: one count search

```python
import numpy as np
from metacountregressor import (
    ExperimentBuilder,
    ModelConstraints,
    load_example16_3_model_data,
)

# 1. Load the bundled crash-frequency data
df = load_example16_3_model_data()
exposure = df['LENGTH'] * df['AADT'] * 365 / 1e8
df['OFFSET'] = np.log(exposure.clip(lower=1e-9))

# 2. Set the rules
c = (
    ModelConstraints()
    .force_include('OFFSET')                              # exposure always in
    .no_zi('LENGTH', 'CURVES', 'WIDTH', 'SLOPE')          # no zero inflation
    .no_random('URB')                                     # dummy: fixed only
    .allow_random('CURVES', distributions=['lognormal'])  # positive effect
)

# 3. Build the evaluator and search
builder = ExperimentBuilder(df, id_col='ID', y_col='FREQ', offset_col='OFFSET')
evaluator = builder.build_evaluator(
    variables=['AADT', 'LENGTH', 'SPEED', 'CURVES', 'URB', 'AVEPRE'],
    constraints=c,
    default_roles=[0, 1, 2, 3, 5],
    max_latent_classes=1,
    R=200,
)
result = builder.run(evaluator, algo='sa', max_iter=1000, seed=42)

# 4. Fit and interpret the winning specification
fit = builder.fit_manual_model(
    manual_spec=result['model_spec'], model='nb', R=500)
print('Best BIC:', result['best_score'])
print(fit)
```

`R=200` is enough to rank structures. Refit the winner with `R=500` or more
when you need final standard errors.

---

## Three ways to work

You do not have to use the search every time. Pick the level of control you
need:

| You want to... | Use this | What it gives you |
| --- | --- | --- |
| **Explore** | `default_roles=[0, 1, 2, 3, 5]` | The search chooses variables and roles with little steering |
| **Constrain** | `ModelConstraints()` | You allow or forbid roles, distributions, and combinations |
| **Pin** | `builder.make_manual_spec(...)` | You specify the exact model and skip the search |

The rest of this page shows the middle option, because constraints are how you
turn a general search into a model that respects your problem.

---

## Constraint cookbook

`ModelConstraints` is a fluent builder. Every method returns the same object, so
rules read from top to bottom:

```python
from metacountregressor import ModelConstraints

c = (
    ModelConstraints()
    .force_include('OFFSET')                              # never drop exposure
    .exclude('ID', 'YEAR')                                # never enter
    .force_fixed('AADT')                                  # fixed only, no random
    .no_random('URB', 'GRADEBR')                          # dummies stay fixed
    .allow_random('CURVES', distributions=['lognormal'])  # random but positive
    .no_zi('LENGTH', 'CURVES', 'WIDTH', 'SLOPE')          # no zero inflation
    .membership_only('FC_ENCODED')                        # latent-class membership only
    .outcome_only('AADT')                                 # never a membership term
    .mutual_exclusion(['SPEED', 'SPEED_50'])              # at most one speed variable
)
print(c)          # show every rule
c.summary()       # same as print(c)
```

### Common recipes

| If you want to... | Write this |
| --- | --- |
| Keep a variable in every model | `.force_include('OFFSET')` |
| Remove a variable completely | `.exclude('ID', 'YEAR')` |
| Allow fixed effects only | `.force_fixed('AADT')` |
| Prevent random parameters | `.no_random('URB', 'GRADEBR')` |
| Allow random parameters only where they make sense | `.allow_random('CURVES', distributions=['lognormal'])` |
| Stop zero inflation on a variable | `.no_zi('LENGTH', 'CURVES', 'WIDTH')` |
| Make a variable drive latent-class membership only | `.membership_only('FC_ENCODED')` |
| Let a variable enter both the outcome and membership | `.allow_membership('SPEED')` |
| Keep a variable out of the membership equation | `.outcome_only('AADT')` |
| Never allow two variables together | `.mutual_exclusion(['SPEED', 'SPEED_50'])` |
| Set exact role codes | `.set_roles('WIDTH', [0, 1, 2])` |
| Set exact random-parameter distributions | `.set_distributions('CURVES', ['normal', 'lognormal'])` |

### Three constraint patterns

**Only fixed effects** - useful for a baseline or a small sample:

```python
c = ModelConstraints().force_include('OFFSET')
evaluator = builder.build_evaluator(
    variables=['AADT', 'LENGTH', 'SPEED', 'CURVES'],
    constraints=c,
    default_roles=[0, 1],
)
```

**Random parameters, but not for every variable** - the usual production setup:

```python
c = (
    ModelConstraints()
    .force_include('OFFSET')
    .no_random('URB', 'ACCESS', 'GRADEBR')          # dummies: fixed only
    .allow_random('CURVES', 'LENGTH')               # allow taste variation
    .no_zi('LENGTH', 'CURVES', 'WIDTH', 'SLOPE')    # protect geometry
)
```

**Latent classes with a known membership driver** - `FC_ENCODED` explains class
membership, while other variables can still enter the outcome:

```python
c = (
    ModelConstraints()
    .force_include('OFFSET')
    .membership_only('FC_ENCODED')                  # role 7 only
    .no_zi('LENGTH', 'CURVES', 'WIDTH', 'SLOPE')
    .no_random('URB')
)
evaluator = builder.build_evaluator(
    variables=['AADT', 'LENGTH', 'SPEED', 'CURVES', 'URB', 'FC_ENCODED'],
    constraints=c,
    default_roles=[0, 1, 2, 3, 5, 7, 8],
    max_latent_classes=2,
)
```

For the full constraint API, run `get_help('constraints')`.

---

## Search recipes by aspect

Use this table when you know which structural feature you need, rather than
which model family you need.

| Capability | How to turn it on | Learn more |
| --- | --- | --- |
| Independent random parameters | Role `2` in `default_roles`, or `.allow_random(...)` | [Count search](https://github.com/zahern/MetaCount#count-search) |
| Correlated random parameters | Role `3` in `default_roles` | [Count search](https://github.com/zahern/MetaCount#count-search) |
| Grouped random effects | `group_id_col` plus role `4` | [Count search](https://github.com/zahern/MetaCount#count-search) |
| Heterogeneity in means | Role `5` in `default_roles` | [Count search](https://github.com/zahern/MetaCount#count-search) |
| Zero inflation | Role `6`; protect variables with `.no_zi(...)` | [Count search](https://github.com/zahern/MetaCount#count-search) |
| Latent classes | `max_latent_classes=2`, roles `7` and `8` | [Latent-class search](https://github.com/zahern/MetaCount#latent-class-search) |
| Class-specific outcome effects | Role `8` | [Latent-class search](https://github.com/zahern/MetaCount#latent-class-search) |
| Mutual exclusion | `.mutual_exclusion([...])` | [Constraint cookbook](https://github.com/zahern/MetaCount#constraint-cookbook) |
| Distribution restrictions | `.allow_random(..., distributions=[...])` | [Constraint cookbook](https://github.com/zahern/MetaCount#constraint-cookbook) |
| Multi-objective search (BIC plus test error) | `mode='multi'` with `algo='de'` or `algo='hs'` | [Search algorithms](https://github.com/zahern/MetaCount#search-algorithms) |
| Sparse variable selection | `algo='agds'` | [Search algorithms](https://github.com/zahern/MetaCount#search-algorithms) |
| Significance-aware CMF ranking | `ranking_policy='significance_constrained'` or `'significance_penalized'` | [Significance-aware ranking](https://github.com/zahern/MetaCount#significance-aware-ranking) |
| Checkpoint and resume | `SearchOutputConfig(checkpoint_every=...)` | [Output and results](https://github.com/zahern/MetaCount#output-and-results) |
| HPC batch or parallel seeds | `max_time`, PBS/SLURM templates | [HPC search](https://github.com/zahern/MetaCount#hpc-search) |
| Bayesian uncertainty | `builder.build_bayesian_model(result)` | [Bayesian compilation](https://github.com/zahern/MetaCount#bayesian-compilation) |
| Let a wizard write the spec | `metacount-copilot` | [Copilot](https://github.com/zahern/MetaCount#optional-let-the-copilot-write-the-specification) |

---

## Significance-aware ranking

CMF searches can rank candidates on more than BIC. The default mode remains
`bic`, so existing searches are unchanged unless you opt in:

```python
from metacountregressor import RankingPolicy

policy = RankingPolicy(
    mode="significance_constrained",   # or "significance_penalized"
    alpha=0.05,
    penalty_per_term=5.0,              # penalized mode only
)

result = builder.run(
    evaluator,
    algo="sa",
    max_iter=1000,
    ranking_policy=policy,
)
```

| Mode | What it does |
| --- | --- |
| `bic` | Default. Eligible by finite BIC only; no significance gate. |
| `significance_constrained` | Rejects any candidate with a required term whose p-value is missing, unavailable, or above `alpha`; eligible candidates are ranked by BIC. |
| `significance_penalized` | Adds `penalty_per_term` per insignificant required term, plus explicit penalties for unavailable inference and missing lower-order terms. |

The same policy is accepted by the legacy, hierarchical, and AGDS CMF search
paths (`run_agds_search(..., ranking_policy=...)` also performs the final
refit verification):

```python
result = cmf_problem.run(
    ...,
    ranking_policy="significance_constrained",
    ranking_max_candidates=20,
)
```

How inference is handled:

- Coefficient p-values are two-sided normal Wald values
  `2 * norm.sf(abs(beta / se))`, computed from the exact observed-information
  Hessian and the correctly aligned parameter vector.
- A singular, indefinite, asymmetric, or ill-conditioned Hessian, a
  non-converged optimizer, a zero variance, or a non-positive SE reports
  inference unavailable instead of a fabricated p-value.
- Random-effect SDs at the boundary are not tested with ordinary Wald
  inference. They are marked unavailable or use the boundary likelihood-ratio
  mixture `0.5 * chi2_0 + 0.5 * chi2_1`.
- Joint tests use `b * Cov^-1 * b ~ chi2(df)` with a positive-definite
  covariance sub-block. Terms can declare `lower_order_terms` for hierarchy
  checks.
- In significance modes the final winner is refitted; a failed refit is
  ineligible. `result["significance_ranking"]` records the winner, score,
  insignificant/unavailable terms, and hierarchy violations, and
  `result["fit_result"]` holds the final fit.
- P-values computed during the search are exploratory. Refit the selected
  specification before reporting post-selection inference; decisions carry
  `inference_scope="exploratory"` or `"post_selection_refit"` accordingly.

Runnable regression tests:

```bash
pytest tests/test_significance_ranking.py -q
```

---

## Effective-specification perturbation guard

Metaheuristic genotypes can contain inactive genes (for example, the mixing
distribution of a fixed-effect variable) or encode the same likelihood in more
than one way. Every supported search path now passes each candidate through
**constraint repair -> decode -> canonical effective-spec fingerprint** before
evaluation:

- Active terms, transforms, distributions, fixed/random/correlated/grouped
  parameters, heterogeneity, zero inflation, latent-class/membership masks,
  interactions, hierarchy, exposure/offset roles, and model family are covered.
  Inactive genes and equivalent encodings map to the same 128-bit
  deterministic fingerprint; non-likelihood metadata is ignored.
- Proposals that decode to the current specification or an already evaluated
  fingerprint are resampled up to a bounded budget. Configure it per run with
  `max_spec_retries=` (or `spec_max_retries=` alias) or globally with
  `METACOUNT_SPEC_RETRIES` (default `4`). After the budget, the search
  deterministically enumerates legal single-gene neighbours; if none exists it
  stops with `no_distinct_neighbor=True` and diagnostics status
  `no_distinct_neighbor` instead of looping, refitting, or returning a
  duplicate candidate.
- Successful objective values are reused by fingerprint within a run and
  across restarts that share an evaluator cache. Failed fits remain failures
  (`failed_fits`), are recorded by the failure tracker, and are never reused as
  valid objective values.
- Proposal-distribution change: SA, parallel/multi-start SA, GA, NSGA-II
  DE/HS, AGDS/SparseEA, CMF AGDS/legacy CMF search, `BanditGuidedSA`, legacy
  SA/DE/HS (including their `MP` multiprocessing wrappers), and DELPHOS/RL
  repeat draws only inside the retry budget, then fall
  back to deterministic legal-neighbour enumeration. SA's Metropolis
  acceptance rule, likelihoods, BIC/AIC definitions, and default
  hyperparameters are unchanged. DELPHOS/RL additionally rejects action
  transitions to an already evaluated/current effective spec and terminates an
  episode with explicit `no_distinct_neighbor` status when no unseen distinct
  action remains.

Diagnostics are attached to result dictionaries (`result["search_diagnostics"]`,
`result["no_distinct_neighbor"]`, and `result["unique_evaluations"]` for
DELPHOS) and to engine instances:

| Field | Meaning |
| --- | --- |
| `raw_proposals` | All proposal draws attempted |
| `effective_proposals` | Draws that produced a distinct effective spec |
| `no_op_proposals` / `no_op_rate` | Draws collapsing to the current/saturated spec |
| `retries` | Bounded resampling attempts |
| `unique_evaluations` | Actual unique objective evaluations |
| `cache_hits` | Objective values reused by fingerprint |
| `failed_fits` | Evaluations that returned a failure penalty |
| `fallback_enumerations` | Saturated draws followed by legal-neighbour fallback |
| `no_distinct_neighbor` / `status` | Explicit saturation signal |

Run the regression and efficiency suites:

```bash
pytest tests/test_effective_spec_fingerprint.py tests/test_metaheuristic_perturbations.py        tests/test_metaheuristic_constraints.py tests/test_metaheuristic_search_efficiency.py -q
```

---

## Advanced estimators

The search API is the main entry point, but the package also ships standalone
estimators for specialised data structures:

| Estimator | What it models | Import |
| --- | --- | --- |
| `BivariateCopulaNB` | Two correlated counts, such as crashes and near-misses, with Frank, Gaussian, Kimeldorf-Sampson, Joe, or Gumbel dependence; supports two-stage, IFM, and joint MLE fits | `from metacountregressor import BivariateCopulaNB` |
| `MultivariateCountRegressor` | Several correlated activity counts per person with NB or Poisson marginals and a Gaussian or vine copula | `from metacountregressor import MultivariateCountRegressor` |
| `PavementCLROptimizer` | Clusterwise log-log pavement deterioration with OLS, AR(1), AR(2), random-walk, or near-unit-root errors | `from metacountregressor import PavementCLROptimizer` |
| `PavementJointSearch` | Joint search over cluster membership, variables, functional form (`PavementPanel(..., forms=FORMS)`, with `FORMS` from `metacountregressor.pavement_joint`) and error structure, one model per cluster, with standard errors, p-values and an optional rule that every kept term is significant | `from metacountregressor import PavementJointSearch, PavementPanel` |
| `compare_clusters`, `forecast_future` | Forecasts of a `PavementJointSearch` several inspections ahead, with ranges, and the number of clusters chosen by them against a "no change" benchmark | `from metacountregressor import compare_clusters, forecast_future` |
| `TemporalRandomParameterRegressor` | Random-parameter models with AR(1), AR(2), random-walk, or random-walk-with-drift dependence | `from metacountregressor import TemporalRandomParameterRegressor` |
| `RPStructuralSpec` | Random-parameter structural equations for means and variances | `from metacountregressor import RPStructuralSpec` |
| `BayesianModel` | Rebuild a selected count, CMF, linear, Tobit, or duration structure in PyMC | `from metacountregressor import BayesianModel` |
| `DeviceProfileSearch` | How a roadside device changes speed along the road around it: segment, device, time and individual variables, reach upstream and downstream, and variation between segments, vehicles and trips | `from metacountregressor import DeviceProfileSearch, ProfileRoles` |

These estimators are documented in their module docstrings and in the worked
examples. The core search remains the recommended path when you want the
package to discover the specification.

### Pavement forecasts and the number of clusters

`PavementJointSearch` gives every cluster its own variables, error structure
(`ols`, `ar1`, `ar2`, `random_walk`, `nur`) and functional form, and compares
them by BIC. A better BIC does not mean better forecasts, so choose the number
of clusters on inspections that the search has not seen:

```python
from metacountregressor import compare_clusters, forecast_future

choice = compare_clusters(
    df,
    dict(psi_col="psi", segment_col="sample_id", time_col="age",
         continuous=["age", "aadt"], categorical=["f_class"]),
    clusters=(1, 2, 3, 4), hold_back=2, seeds=(0, 1, 2))
choice.table            # BIC, held-out errors and skill, next to "no change"
choice.by_step          # the same by inspections ahead
choice.by_cluster       # ... and by cluster with its error structure
choice.beats_no_change  # False: do not use the model to forecast

ahead = forecast_future(choice.result, steps=5, gap=1, growth={"aadt": 0.02})
```

Each cluster feeds its forecast back through its own error structure, with the
same rule as its one-step prediction. The ranges cover the noise of the fitted
model, not the uncertainty of its coefficients, of the clusters or of future
traffic; `inside_range` in the table shows how often they held.

### Bivariate copula numerical checks

Use `compare_ifm_vs_joint_mle(y1, y2, x1, x2, offset1, offset2, copula=...)`
to fit IFM and full joint MLE on identical samples and marginal models. IFM
fixes both univariate NB margins and estimates only the dependence parameter.
Joint MLE re-estimates both linear predictors, both alphas, and dependence.
The helper returns a comparison table and a dictionary with `"ifm"` and
`"joint"` fits. Each fit exposes `numerical_health` with cell-mass floors,
non-positive masses, CDF underflows/overflows, and a `valid` flag.

Numerical tolerances checked by the stress tests (`tests/test_copula_stress.py`):

* Copula log-CDF against mpmath (60 decimal digits): absolute error <= `1e-8`
  for all five families, including rare negative Gaussian lower tails.
* Joint cell log-probabilities against mpmath: absolute error <= `1e-8`.
* Normalization over the truncated NB support: `|sum p - 1| <= 1e-8` when the
  omitted marginal tail is below `1e-12`.
* NB tail log-CDF against mpmath: absolute error <= `1e-10`.
* IFM vs joint MLE: joint maximized log-likelihood is at least the IFM value
  minus `1e-6` on identical samples and margins.
* Valid fits have zero floored cell masses, zero non-positive cell masses, and
  zero interior CDF underflows/overflows. Unrepresentable extreme tails are
  flagged invalid and obey `on_failure="warn"|"raise"|"ignore"`.

A fully synthetic, reproducible example (known-parameter scenarios, zero
inflation, large-count tails, normalization, IFM vs joint MLE, and fail-loud
extreme-tail auditing) is in
`metacountregressor/examples/joint_hb_crash_example.py`.

---

### Speed profiles around roadside devices

`DeviceProfileSearch` models a continuous response, such as speed, at signed
distances from a device (a raised platform, a sign, a camera). Every variable has
a role, so the parts of the prediction stay apart:

```python
from metacountregressor import DeviceProfileSearch, ProfileRoles, validate_profiles

roles = ProfileRoles(
    response="speed", distance="distance_m", treated="has_device", segment_id="site",
    segment=["lane_width"], device=["height_mm", "ramp"], time=["wet"],
    cycles={"hour": 24}, individual=["heavy"], individual_id="vehicle", trip_id="trip")
result = DeviceProfileSearch(points, roles, group="corridor").run()

result.coefficients()     # by role, with standard errors clustered on the corridor
result.variances()        # between segments, vehicles, trips and points
result.decompose(points)  # what each role adds to every prediction
result.device_effect(at={"height_mm": 100})   # effect along the road, with a band
result.best_by_kernel     # includes "none": no device effect

validate_profiles(points, roles, groups=["corridor", "pair"], folds=5)
```

- The search chooses the variables, their interactions with the device, the shape
  along the road without a device, and how the effect fades: exponential,
  triangular, plateau, constant, or no effect. An interaction needs its main effects.
- `validate_profiles` repeats the whole search without each fold. No corridor, pair
  or vehicle is in both training and test data.
- The variation between vehicles needs vehicles that made several trips.
- The device effect compares segments with and without a device. It is causal only
  if these are comparable. Judge it by the held-out errors: BIC counts every point,
  and the points of a trip are alike.

## Worked examples and tutorials

Six notebooks ship inside the wheel and use the bundled Example 16-3 dataset,
so every cell runs without extra data:

```python
from metacountregressor import get_templates
get_templates()          # copies all six notebooks to the current folder
```

| Notebook | What it shows | Time |
| --- | --- | --- |
| [00_quickstart.ipynb](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/00_quickstart.ipynb) | Install, load data, first search end-to-end | ~10 min |
| [01_crash_frequency_search.ipynb](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/01_crash_frequency_search.ipynb) | Count search with constraints, roles, and refit | ~20 min |
| [02_latent_class_fc_validation.ipynb](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/02_latent_class_fc_validation.ipynb) | Latent classes, class probabilities, and validation | ~20 min |
| [03_cmf_aadt_search.ipynb](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/03_cmf_aadt_search.ipynb) | CMF search with baseline and AADT-interaction terms | ~20 min |
| [04_linear_speed_prediction.ipynb](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/04_linear_speed_prediction.ipynb) | Gaussian linear model search | ~20 min |
| [05_batch_script_tutorial.ipynb](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/05_batch_script_tutorial.ipynb) | Batch scripts, parallel seeds, PBS/SLURM, result collection | ~30 min |

Extended walkthroughs:

| Resource | Format | Link |
| --- | --- | --- |
| General tutorial (search -> fit -> interpret) | Jupyter notebook | [Tutorial.ipynb](https://github.com/zahern/MetaCount/blob/main/Tutorial.ipynb) |
| Batch and HPC deep dive | Jupyter notebook | [Tutorial_Batch.ipynb](https://github.com/zahern/MetaCount/blob/main/Tutorial_Batch.ipynb) |
| Batch and HPC deep dive | Markdown | [Tutorial_Batch.md](https://github.com/zahern/MetaCount/blob/main/Tutorial_Batch.md) |
| Hierarchical CMF tutorial | Python script | [manual_hierarchical_cmf_tutorial.py](https://github.com/zahern/MetaCount/blob/main/metacountregressor/examples/manual_hierarchical_cmf_tutorial.py) |
| Hierarchical CMF narrative guide | Markdown | [TUTORIAL_HIERARCHICAL_CMF.md](https://github.com/zahern/MetaCount/blob/main/metacountregressor/examples/TUTORIAL_HIERARCHICAL_CMF.md) |
| Grouped-fold nested model search | Python script | [grouped_fold_model_search.py](https://github.com/zahern/MetaCount/blob/main/metacountregressor/examples/grouped_fold_model_search.py) |
| CMF versus count for a non-technical audience | Notebook | [cmf_vs_count_general_audience.ipynb](https://github.com/zahern/MetaCount/blob/main/metacountregressor/cmf_vs_count_general_audience.ipynb) |
| CMF versus count slide deck | Markdown | [cmf_vs_count_comparison_slides.md](https://github.com/zahern/MetaCount/blob/main/metacountregressor/cmf_vs_count_comparison_slides.md) |

---

## Built-in help

The package includes printable guides for every core workflow:

```python
from metacountregressor import get_help

get_help()                    # list all topics
get_help('data')              # loading data and offsets
get_help('variables')         # role codes and distributions
get_help('constraints')       # ModelConstraints API
get_help('metaheuristics')    # algorithm comparison and tuning
get_help('crash_frequency')   # count model workflow
get_help('latent_class')      # latent-class workflow
get_help('cmf')               # CMF workflow
get_help('linear')            # linear model workflow
```

`get_help('roles')` is an alias for `get_help('variables')`.

---

## Reference

### Data loaders

All loaders return a `pandas.DataFrame`:

```python
from metacountregressor import (
    load_example16_3_raw_data,      # original 31 columns
    load_example16_3_model_data,    # adds OFFSET, FC_ENCODED, FC_LABEL
    load_example_crash_data,        # alias for the model data
    load_example_duration_data,     # synthetic duration target
    load_example_linear_data,       # synthetic linear target
    load_example_platform_speed_data,           # speed relative to a platform
    load_example_platform_gap_duration_data,    # time until the next speeding event
    load_example_panel_data,        # panel-structure example
)
```

`load_example16_3_raw_data()` returns:

| Group | Columns |
| --- | --- |
| Identifiers | `ID` |
| Outcome | `FREQ` |
| Geometry | `LENGTH`, `WIDTH`, `INCLANES`, `DECLANES`, `MEDWIDTH`, `MIMEDSH`, `MXMEDSH` |
| Speed and grade | `SPEED`, `MIGRADE`, `MXGRADE`, `MXGRDIFF`, `SLOPE` |
| Traffic | `AADT`, `SINGLE`, `DOUBLE`, `TRAIN`, `PEAKHR`, `ADTLANE` |
| Road class | `URB`, `FC`, `ACCESS`, `TANGENT`, `CURVES`, `MINRAD`, `GRADEBR` |
| Friction and weather | `FRICTION`, `INTECHAG`, `AVEPRE`, `AVESNOW` |

`load_example16_3_model_data()` adds `OFFSET`, `FC_ENCODED`, and `FC_LABEL`.

### Use your own data

```python
import pandas as pd
from metacountregressor import ExperimentBuilder

df = pd.read_csv('my_segments.csv')
builder = ExperimentBuilder(
    df=df,
    id_col='site_id',
    y_col='crashes',
    offset_col='log_exposure',   # or None
    group_id_col='road_class',   # or None
)
builder.describe()
```

For a first run, keep the search small: `default_roles=[0, 1, 2]`, `R=50`,
`max_iter=20`. Refit the winner with a larger `R` for final standard errors.

### Validation and nested selection

```python
from metacountregressor import (
    CountModelCandidate,
    make_folds,
    nested_select_fit_predict,
)

folds = make_folds(
    df, groups=df['spatial_block'], n_splits=10, random_state=42,
)
candidates = (
    CountModelCandidate('main', ('speed_kmh', 'curves_per_km')),
    CountModelCandidate(
        'main_nb', ('speed_kmh', 'curves_per_km'), family='nb',
    ),
)
result = nested_select_fit_predict(
    df, 'crashes',
    candidates=candidates,
    folds=folds,
    groups=df['spatial_block'],
    inner_splits=5,
    offset='log_exposure',
    random_state=42,
)
result.selection_counts      # winning candidates across outer folds
result.predictions           # held-out mean per row, row labels kept
result.logpmf                # held-out log PMF per row
result.diagnostics           # per-row PMF, zero and residual diagnostics
fit = result.fits[0]
fit.metadata                 # full fit metadata set
fit.model_mask               # selected terms across the candidate pool
fit.likelihood_constants     # data-only constants in the log likelihood
fit.inner_logpmf             # per-row inner-test log PMF per candidate
```

`make_folds` accepts explicit fold IDs, train/test row IDs, groups, or
seeded random folds. The nested workflow fits transforms on outer-train
rows only, cross-fits generated features on inner folds, and reads the
test response only after the test predictions are made. It supports
Poisson and NB2 here. `result.diagnostics` holds per-observation held-out
`observed`, `predicted_mean`, `predicted_variance`, `log_pmf`,
`zero_probability`, `deviance_residual` and `pearson_residual` columns.
`fit.metadata` returns the full fit metadata set: family, dispersion
parameterisation, offset, likelihood constants, convergence, model mask,
seed and package version. `fit.inner_logpmf` has one row per outer-train
row and one column per candidate.
`fit.likelihood_constants.without_constants(loglik)` removes the
data-only log-factorial constant. `fit.model_mask` covers `const` plus
the candidate feature pool in first-seen order. On a single-fold run,
`result.diagnostics` covers only the held-out test rows.

The grouped-fold example runs a full search with no test outcome access:
[grouped_fold_model_search.py](https://github.com/zahern/MetaCount/blob/main/metacountregressor/examples/grouped_fold_model_search.py).

### ExperimentBuilder API

```python
builder = ExperimentBuilder(
    df=df,
    id_col='ID',           # required
    y_col='FREQ',          # required
    offset_col='OFFSET',   # optional log exposure
    group_id_col='FC',     # optional group or panel id
)
```

Key methods:

| Method | Purpose |
| --- | --- |
| `builder.describe()` | Print data summary |
| `builder.suggest_config(max_latent_classes=2)` | Print recommended settings |
| `builder.build_evaluator(...)` | Build a structure evaluator |
| `builder.build_search(...)` | Build a search problem for any family |
| `builder.build_count_evaluator(...)` | Shortcut for count models |
| `builder.run(evaluator, algo, max_iter, seed, ...)` | Run the search |
| `builder.make_manual_spec(...)` | Build a specification by hand |
| `builder.fit_manual_model(manual_spec, model, R)` | Fit a manual specification |
| `builder.build_bayesian_model(result, ...)` | Compile the selected structure into PyMC |
| `builder.compute_latent_class_probabilities(fit, true_class_col)` | Class membership probabilities |
| `ExperimentBuilder.get_family_capabilities()` | List supported families and features |
| `ExperimentBuilder.get_search_argument_guide()` | Full argument reference |

`build_evaluator` arguments:

```python
evaluator = builder.build_evaluator(
    variables=['AADT', 'LENGTH', 'SPEED', 'CURVES'],
    constraints=c,
    model_family='count',           # count, cmf, duration, linear, tobit, survival, multivariate
    default_roles=[0, 1, 2, 3, 5],  # roles the search may assign
    max_latent_classes=2,           # 1 disables latent classes
    mode='single',                  # single = BIC; multi = BIC plus test error
    R=200,                          # Halton draws
    aadt_col='AADT',                # CMF only
    baseline_vars=['URB'],          # CMF only
    local_vars=['CURVES'],          # CMF only
    budget_col='AADT',              # duration only
    family='weibull_ph',            # survival only
)
```

Per-variable role restrictions without a `ModelConstraints` object:

```python
evaluator = builder.build_evaluator(
    variables=['AADT', 'SPEED', 'URB'],
    fixed_override={'AADT': [1]},
    membership_override={'URB': [7, 8]},
)
```

`R` trades time for accuracy: a small `R` ranks structures, a large `R` gives
final standard errors.

### Role codes

| Code | Name | Meaning |
| --- | --- | --- |
| `0` | Excluded | Not in the model |
| `1` | Fixed | Same coefficient for every observation |
| `2` | Random (independent) | Individual random effect |
| `3` | Random (correlated) | Random effect correlated with others |
| `4` | Grouped | Group-level random effect |
| `5` | Heterogeneity | Explains variation in random-parameter means |
| `6` | Zero inflation | Enters the zero-inflation equation |
| `7` | Membership only | Drives latent-class probability only |
| `8` | Membership plus fixed | Drives membership and has a class-specific outcome effect |

Random-parameter distributions: `normal`, `lognormal` (always positive),
`negative_lognormal` (always negative, also spelled `neglognormal`),
`triangular`, `uniform`, and `truncated_normal` (a normal restricted to positive
values; searched only when you name it in `allow_random(..., distributions=[...])`).

The fitted `mean(x)` and `sd(x)` are the location and scale of the distribution.
Unless it is normal they are not the mean and SD of the coefficient, which the
report lists separately as `E(x)` and `SD(x)`. Every reported value is in the
units of your data: log SDs, dispersion, Cholesky terms and standardised
predictors are converted back, together with their standard errors.

Variables in `hetro_in_means` shift the mean of every random coefficient. For a
site-level coefficient the shift, `hetro(x|z)`, uses the site's average of `z`;
for one in `grouped_terms` it is `hetro_group(x|z)` and uses the group's average.
Variables in `hetro_in_variances` act on site-level coefficients only, except in
the Bayesian compiler, where they also act on grouped ones.

```python
get_help('variables')   # full role and distribution reference
```

### Search algorithms

| Alias | Algorithm | Best for |
| --- | --- | --- |
| `sa` | Simulated Annealing | Robust default; escapes local minima |
| `de` | Differential Evolution | Thorough population search; multi-objective |
| `hs` | Harmony Search | Fast initial convergence |
| `hc` | Hill Climbing | Greedy local search |
| `agds` | SparseEA-AGDS | Many candidate variables; most should be excluded |
| `delphos_rl` | Delphos reinforcement learning | RL-driven search through the copilot driver |

```python
result_sa = builder.run(evaluator, algo='sa', max_iter=2000, seed=42)
result_de = builder.run(evaluator, algo='de', max_iter=2000, seed=42)
result_hs = builder.run(evaluator, algo='hs', max_iter=2000, seed=42)
```

For a Pareto search over BIC and test error:

```python
evaluator = builder.build_evaluator(
    variables=['AADT', 'LENGTH', 'SPEED', 'CURVES'],
    constraints=c,
    mode='multi',
    R=200,
)
result = builder.run(evaluator, algo='de', max_iter=2000, seed=42)
```

### Count search

```python
evaluator = builder.build_count_evaluator(
    variables=['AADT', 'LENGTH', 'SPEED', 'CURVES', 'URB', 'AVEPRE'],
    constraints=c,
    default_roles=[0, 1, 2, 3, 5],
    max_latent_classes=1,
    R=200,
)
result = builder.run(evaluator, algo='sa', max_iter=2000, seed=42)
fit = builder.fit_manual_model(
    manual_spec=result['model_spec'], model='nb', R=500)
```

Manual specification:

```python
spec = builder.make_manual_spec(
    fixed_terms=['AADT', 'LENGTH', 'SPEED'],
    rdm_terms=['CURVES:normal'],
    rdm_cor_terms=['TANGENT:normal', 'SLOPE:lognormal'],
    hetro_in_means=['AVEPRE'],
    zi_terms=['ACCESS'],
    membership_terms=['URB'],
    dispersion=1,
    latent_classes=2,
)
fit = builder.fit_manual_model(manual_spec=spec, model='nb', R=200)
```

### CMF search

```python
from metacountregressor import CMFExperimentBuilder

cmf = CMFExperimentBuilder(
    df=df,
    y_col='FREQ',
    aadt_col='AADT',
    baseline_vars=['URB', 'ACCESS', 'GRADEBR', 'CURVES'],
    local_vars=['CURVES', 'WIDTH'],
)

# Full JAX route: random parameters, latent classes, zero inflation
builder_jax, evaluator_jax, meta = cmf.build_jax_count_evaluator(
    id_col='ID',
    offset_col='OFFSET',
    constraints=c,
    max_latent_classes=1,
    R=200,
)
result = builder_jax.run(evaluator_jax, algo='sa', max_iter=500, seed=42)

# Classic GA route: fast two-component structure
search = cmf.run_search(R=200)
fit = cmf.fit_best_model(search, final_R=500)
cmf.print_report(search, fit)
```

Manual CMF specification:

```python
manual_cmf_spec = cmf.make_manual_cmf_spec(
    baseline_fixed=['URB'],
    baseline_correlated=['ACCESS'],
    local_random=['CURVES'],
    local_correlated=['SLOPE'],
    hetro_in_means=['AVEPRE'],
    zi_terms=['INTECHAG'],
    membership_terms=['FC_ENCODED'],
    dispersion=1,
    latent_classes=2,
)
cmf_fit = cmf.fit_manual_cmf_model(
    id_col='ID',
    offset_col='OFFSET',
    group_id_col='FC',
    manual_spec=manual_cmf_spec,
    model='nb',
    R=200,
)
```

For the legacy GA driver:

```python
legacy_cmf = builder.build_evaluator(
    model_family='cmf',
    cmf_driver='ga',
    aadt_col='AADT',
    baseline_vars=['URB', 'ACCESS'],
    local_vars=['CURVES', 'SLOPE'],
)
```

#### Numerical verification of the legacy CMF ladder

These are synthetic implementation checks, **not a reproduction of the
paper**. Chen and Persaud, “Methodology to develop crash modification
functions for road safety treatments with fully specified and hierarchical
models,” *Accident Analysis & Prevention* 70 (2014), 131–139,
[doi:10.1016/j.aap.2014.03.012](https://doi.org/10.1016/j.aap.2014.03.012),
was identified from bibliographic metadata, but its full text and equations
were not accessible in this environment. Thus every equation-level mapping
to that paper remains **unverified**; no paper numerical results were
reproduced. [PR #8](https://github.com/zahern/MetaCount/pull/8) added the
experimental `HierarchicalCMFSpec` schema; no fitter accepts it, so it is not
an implemented estimator.

The following describes the current code, not verified paper equations:

| Ladder | Implementation | Status relative to paper |
| --- | --- | --- |
| H0 | Fixed NB2: baseline log(AADT/reference), treatment level and optional log offset | Unverified |
| H1 | H0 plus treatment × log(AADT/reference); CMF is exp(level + gradient × log(AADT/reference)) | Unverified |
| H2 | Manual MSL with a site random treatment coefficient | Extension; paper equivalence unverified |
| H3 | Manual MSL with a group random treatment coefficient; joint group likelihood and post-hoc shrinkage table | Extension; joint pooling fixed in #10, group column pending in #12, paper equivalence unverified |
| H4 | Fixed treatment, group context and cross-level product, with a site random intercept; not H3 plus a group random treatment | Extension; paper equivalence unverified |

`tests/test_cmf_numerical_verification.py` checks fixed NB2 recovery and
likelihood against SciPy, the distinct AADT interaction, explicit basis
guard and length double-counting guard, zero random-SD limit, and the
legacy GA random-coefficient likelihood and autodiff gradient against
adaptive integration and central differences. It also checks manual
group draws, a two-draw group likelihood reference and the shrinkage
formula. The conditional/marginal example is an analytical correlated
normal-effect reference using the catalogue's normal MGF, not an
end-to-end marginal estimator test. In general a ratio of integrated
means can differ from both the conditional CMF at zero effects and the
unweighted mean of conditional CMFs. The AADT-basis guard is explicit,
not automatically enforced by `fit_fixed_cmf`; its offset is already
log-scaled and must not also contain the fitted AADT term.

Issues found by this verification, now fixed:

* **H3 joint pooling:** with four distinct sites in two groups and the
  supplied two-point draws, `test_group_draws_shared_and_site_likelihoods_integrated_jointly`
  shows equal group draws within each group. The manual engine now sums the
  conditional log-likelihoods of the sites in each group before it integrates,
  so each group has one joint likelihood. `partial_pooling_table` remains a
  post-hoc approximation, not the joint likelihood or a verified group
  posterior. The fix landed in #10; `test_group_likelihood_integrates_jointly`
  compares the result with the direct joint reference.
* **Fixed NB2 dispersion reporting:** `test_fixed_fit_reports_nb2_dispersion`
  checks that `fit_fixed_cmf` reports the fitted dispersion. It used to return
  `NaN`; the fix landed in #10.
Related fix outside this verification: PR #12 makes the H3 ladder pass its
group column into the manual fit, so the fit data holds more than one group.
Before the fix every row became group 0.

Verification run, Windows 11 (10.0.26100), Python 3.12.10, NumPy 2.5.5,
SciPy 1.18.1, pandas 3.1.2, statsmodels 0.15.0, JAX/jaxlib 0.12.1,
pytest 8.4.2 (temporary environment installed with `pip install -e '.[dev]'`):

```bash
JAX_PLATFORMS=cpu python -m pytest -q tests/test_cmf_numerical_verification.py tests/test_cmf_hierarchy.py tests/test_cmf_exposure.py tests/test_aghq_nb.py tests/test_random_parameter_cmf.py tests/test_conditional_cmf.py
```

Result: **74 passed, 0 failed, 0 expected failures** (one deprecation
warning and one legacy-interface warning). Synthetic seed: `20261208` for the
new recovery tests; the integration and group examples are deterministic.
Recovery tolerances are 0.07–0.09 absolute; likelihood tolerances are
1e-5 for the fitted fixed likelihood and 1e-8 for quadrature; finite-difference
step is 1e-5 with 2e-6 absolute/relative gradient tolerance. See the tests
for all assertions. These checks do not establish end-to-end H2–H4
parameter recovery, arbitrary distribution integration, or paper
equivalence.

### Hierarchical CMF configuration (schema only, experimental)

This is the planned estimator's configuration. The current H0–H4 ladder uses
`HierarchySpec`; there is no adapter between the two. The API is experimental:
no fitter accepts it, and it does not change the ladder or numerical
estimation.

```python
from dataclasses import asdict
from metacountregressor import HierarchicalCMFSpec

spec = HierarchicalCMFSpec(
    treatment_col="treatment", aadt_col="aadt",
    exposure_basis="segment_two_way", reference_aadt=10000,
    group_col="county", site_col="site", offset_col="log_years",
    baseline_covariates=("lanes",), treatment_covariates=("urban",),
    aadt_interaction=True, group_random_intercept=True,
    group_random_treatment=True, correlated_group_effects=True,
    group_random_aadt_slope=True,
)
config = asdict(spec)
```

The exposure basis must be one of `AADT_BASES`; the reference AADT must be
finite and positive. `baseline_aadt` is `"estimated"` (a baseline coefficient
on `log(AADT/reference_aadt)`), `"offset"` (the same term with coefficient
fixed at one), or `"none"`. This is independent of `aadt_interaction`, which
adds treatment times `log(AADT/reference_aadt)`. `offset_col`, if supplied,
is a **separate, already log-scaled** offset, such as log observation years;
do not include AADT in that offset. AADT and the other reserved columns cannot
also be ordinary covariates. Covariates may occur in both lists: baseline terms
affect the untreated mean, treatment terms modify the treatment contrast.
Input column names must be distinct across reserved roles, and each covariate
list must contain distinct nonempty names without surrounding spaces.

Group effects require `group_col`, site treatment effects require `site_col`,
correlated group effects require both group intercept and treatment effects,
and a random group AADT treatment slope requires an AADT interaction.
The immutable spec can be serialized with `dataclasses.asdict`.
`LEGACY_CMF_CAPABILITIES` describes structural overlap with H0–H4, not
automatic translation or fit equivalence. In particular H4 has a site random
intercept and general cross-level products absent from this schema; it is not
a group-random treatment model. H0/H1 use fixed NB2 fits and a data-derived
reference by default, while H2–H4 use the legacy MSL engine and its
standardisation.

The planned **conditional CMF** is the treated-to-untreated mean ratio at the
same AADT and covariates, conditional on specified group/site effects. A
**marginal CMF** is the ratio of means after integrating over the relevant
random-effect distribution (and, if desired, standardizing over a specified
covariate population); it is not generally the mean of conditional CMFs or
the CMF with random effects set to zero. Neither estimand is computed by this
schema.

### Hierarchical SPF / CMF search

Hierarchical safety performance functions with crash-modification-function
sub-models (Chen & Persaud, 2014, *Accident Analysis and Prevention* 70,
131–139, Eq. 13). The first-level SPF keeps its AADT form, and local
factors either scale it (Component A, a CMF `exp(alpha x)`) or reshape a
traffic elasticity (a CM-Function in the AADT exponent):

```
mu = A * AADT_1^B_1 * ... * AADT_M^B_M * exp(offset)
ln A = ln(alpha0) + sum_k alpha_k x_k
B_m  = b0_m * exp(sum_j beta_mj z_j)          # exponent_form="exp" (paper)
B_m  = b0_m + sum_j beta_mj z_j                # exponent_form="linear"
```

One or several AADT terms are supported (e.g. a single segment AADT, or
major + minor approach AADT). NB2 uses the SAS NLMIXED convention
`Var = mu + alpha mu^2`. The tests use synthetic data and do not reproduce
the paper's estimates.

Any coefficient can be random: site level (panel: constant across a
site's years; optionally correlated), group level (e.g. corridor or
district), or **both** levels (`beta_ij = beta + s_g u_j + s_s v_ij`).
The integrals are nested correctly (site draws inside each site, group
draws across the group's sites).

**Fit a given structure**

```python
from metacountregressor import HierarchicalSPFSpec, fit_hierarchical_spf

spec = HierarchicalSPFSpec(
    aadt_cols=["AADT_MAJ", "AADT_MIN"],          # or just ["AADT"]
    a_terms=["LT", "RT"],                        # Component A (CMFs)
    b_terms={"AADT_MAJ": ["CLASS"],              # CM-Functions in the exponents
             "AADT_MIN": ["CLASS"]},
    exponent_form="exp",
    site_col="SITE",                             # panel id (e.g. 6 years per site)
    random={"b0[AADT_MAJ]": "site"},             # optional random parameters
)
fit = fit_hierarchical_spf(df, "CRASHES", spec, R=300)
print(fit.summary())             # estimates in the paper's units, AIC/BIC in .attrs
print(fit.cm_function("LT", [1, 2, 3, 4]))      # CMFs for 1-4 left-turn approaches
```

**Search for the components**

`HierarchicalSPFSearch` chooses which candidate variables enter Component A
or which AADT exponent, which coefficients are random and at which level,
and (optionally) the exponent form, minimising BIC (or AIC). With
`significance=0.10` it also applies the paper's rule that every retained
coefficient must be significant at the 10% level.

```python
from metacountregressor import HierarchicalSPFSearch

search = HierarchicalSPFSearch(
    df, "CRASHES",
    aadt_cols=["AADT"],                          # single-AADT segment SPF
    candidates=["LANES", "URBAN", "WIDTH", "CURVES"],
    site_col="SITE", group_col="CORRIDOR", offset_col="LN_LENGTH",
    random_levels=("site", "group", "both"),     # random-parameter flavours to try
    max_random=2,
    exponent_forms=("exp", "linear"),
    criterion="bic",
    significance=0.10,                           # optional: paper's admissibility rule
    R=100, final_R=500,                          # cheap draws while searching, more for the final fit
)
result = search.run(max_iter=60, seed=0)

print(result.describe())          # the selected equation
print(result.summary())           # final refit with standard errors
print(result.leaderboard.head())  # every structure evaluated, best first
```

The search uses simulated annealing over single changes (add, drop, move a
variable between Component A and an exponent, change a coefficient's random
level, switch exponent form), then a greedy pass from the best structure,
then a final refit with `final_R` draws. On simulated data with a known
structure (A = LANES, exponent = URBAN, site-random elasticity, two
irrelevant candidates) it ranks the true structure first.

Integration is chosen for speed and accuracy: site-level random parameters
(up to two, or three) are integrated with Gauss–Hermite product quadrature
by default (`site_integration="auto"`), which is more accurate than 64
simulation draws at a fraction of the cost; group-level parameters use
Halton simulation with `R` draws (the group integrand is sharply peaked, so
use roughly 1000 draws for unbiased group variances in final fits). Draws
are evaluated in vectorised chunks with gradient checkpointing, so memory
stays bounded.

### Spatial-temporal features (deterministic, family-neutral)

`metacountregressor.spatial_temporal` compiles a declarative
`SpatialTemporalSpec` into a deterministic design matrix that is independent of
the model family. It covers:

- spatial fixed effects and segment indicators;
- trends, hour/weekday/month terms and harmonics in a stated time zone;
- event windows such as pre/during/post kickoff, with explicit overlap policies;
- spatial × temporal or event interactions.

Exposure and offsets are kept as typed vectors rather than design columns. The
fitted mapping is frozen and JSON-serialisable for deployment. Forecasts can be
compiled at an issue time with declared provenance, and any input that was not
available then raises `TemporalLeakageError`. The layer runs without CMF
modules. Estimator adapters come later, so this is a feature layer only.

```python
from metacountregressor.spatial_temporal import (
    SpatialSpec, SpatialTemporalCompiler, SpatialTemporalSpec, TemporalSpec)

spec = SpatialTemporalSpec(
    spatial=SpatialSpec(unit_col="segment", fixed_effects=("lanes",)),
    temporal=TemporalSpec(time_col="timestamp", frequency="hourly", time_unit="hours",
                          time_zone="Australia/Brisbane", reference_origin="2024-01-01",
                          cyclic=("hour_of_day",), reference_levels={"hour_of_day": 0}))
compiler = SpatialTemporalCompiler(spec).fit(history)      # learn once
design = compiler.transform(new_rows)                      # reuse, never refit
```

Full API and worked examples (game-day events with an issue-time forecast, and
segment crash counts with exposure):
[docs/spatial_temporal.md](https://github.com/zahern/MetaCount/blob/main/docs/spatial_temporal.md).

### Ordinary days and events (game-day telematics)

`fit_temporal_search` separates two time components of a count or a share: the
ordinary day (clock and weekday) and what an event adds around its start.

```python
from metacountregressor import TemporalDesignConfig, fit_temporal_search

# One row per segment and time bin. relative_hour is the time since kick-off;
# leave it empty on days without a game.
config = TemporalDesignConfig(day_col="date")
search = fit_temporal_search(
    df, "speeding", exposure_col="vehicles", base_terms=["lanes"], family="nb",
    strategy="stepwise", design_config=config, n_splits=3)

search.selected_spec                                 # clock, weekday, game pattern, ...
model = search.fitted_model
model.predict(df)                                    # without a game: the ordinary day only
model.predict_components(df)                         # ordinary_day, game_extra, game_multiplier
model.average_ordinary_day(df, day_col="date")       # average daily events without a game
```

- The data must include days without a game, or hours outside
  `event_window=(-3, 5)`, to separate the two components. A model fitted on game
  days only refuses to predict a day without a game.
- `strategy="stepwise"` changes one decision at a time and scores it on whole
  held-out fixtures and whole held-out days without a game.
- `TemporalSpec(heterogeneity="segment_event")` lets the game effect differ
  between segments while the ordinary day stays common.
- `family="binomial"` or `"beta_binomial"` models the share, with the number of
  observed vehicles in `exposure_col`. These have fixed coefficients only.

### Duration search

```python
from metacountregressor import load_example_duration_data

duration_df = load_example_duration_data()
duration_builder = ExperimentBuilder(
    df=duration_df, id_col='ID', y_col='DURATION', group_id_col='FC')

evaluator = duration_builder.build_evaluator(
    variables=['WIDTH', 'CURVES', 'SLOPE', 'URB', 'FC_ENCODED'],
    model_family='duration',
    default_roles=[0, 1, 2, 3],
    max_latent_classes=1,
    R=200,
)
result = duration_builder.run(evaluator, algo='sa', max_iter=500, seed=42)
fit = duration_builder.fit_manual_model(
    manual_spec=result['model_spec'], model='lognormal', R=500)
```

Time until the next speeding vehicle:

```python
from metacountregressor import load_example_platform_gap_duration_data

gap_df = load_example_platform_gap_duration_data()
gap_builder = ExperimentBuilder(
    df=gap_df,
    id_col='PLATFORM_ID',
    y_col='DURATION_UNTIL_NEXT_SPEEDING',
)
evaluator = gap_builder.build_evaluator(
    variables=['PRECEDING_VEHICLE_SPEED', 'FOLLOWING_VEHICLE_SPEED',
               'POSTED_SPEED', 'PLATFORM_HEIGHT', 'PLATFORM_WIDTH',
               'APPROACH_VOLUME'],
    model_family='duration',
    budget_col='POSTED_SPEED',
    default_roles=[0, 1, 2, 3, 4, 5, 7, 8],
    max_latent_classes=2,
    R=200,
)
result = gap_builder.run(evaluator, algo='sa', max_iter=1500, seed=22)
```

### Linear search

```python
from metacountregressor import load_example_platform_speed_data

speed_df = load_example_platform_speed_data()
speed_builder = ExperimentBuilder(
    df=speed_df, id_col='PLATFORM_ID', y_col='SPEED', offset_col=None)

evaluator = speed_builder.build_evaluator(
    variables=['DIST_TO_PLATFORM', 'POSTED_SPEED', 'APPROACH_ACCEL',
               'PLATFORM_HEIGHT', 'PLATFORM_WIDTH'],
    model_family='linear',
    default_roles=[0, 1, 2, 3],
    max_latent_classes=1,
    R=200,
)
result = speed_builder.run(evaluator, algo='sa', max_iter=500, seed=42)
fit = speed_builder.fit_manual_model(
    manual_spec=result['model_spec'], model='gaussian', R=500)
```

### Tobit search

Use `model_family='tobit'` when a continuous outcome piles up at a lower bound,
such as zero:

```python
tobit_builder = ExperimentBuilder(df, id_col='ID', y_col='OUTCOME')
evaluator = tobit_builder.build_evaluator(
    variables=['X1', 'X2', 'X3', 'GROUP'],
    model_family='tobit',
    default_roles=[0, 1, 2, 3, 5],
    max_latent_classes=2,
    R=200,
)
result = tobit_builder.run(evaluator, algo='sa', max_iter=500, seed=42)
```

### Survival search

Survival search needs an `event_col` with a 0/1 right-censoring flag:

```python
surv_builder = ExperimentBuilder(
    df=surv_df,
    id_col='ID',
    y_col='DURATION',
    event_col='EVENT',
    group_id_col='GROUP',
)
evaluator = surv_builder.build_evaluator(
    variables=['X1', 'X2', 'X3'],
    model_family='survival',
    family='weibull_ph',          # weibull, lognormal, loglogistic also available
    default_roles=[0, 1, 2, 3, 5],
    R=200,
)
result = surv_builder.run(evaluator, algo='sa', max_iter=500, seed=42)
```

`family='weibull_ph'` reports hazard ratios. The AFT families report time
ratios.

### Multivariate search

Use `activity_cols` for several correlated count outcomes per person:

```python
mv_builder = ExperimentBuilder(df, id_col='PERSON_ID', y_col='N_WORK')
mv_problem = mv_builder.build_search(
    model_family='multivariate',
    activity_cols=['N_WORK', 'N_SHOP', 'N_REC', 'N_EAT'],
    variables=['AGE', 'INCOME', 'CARS', 'HHSIZE'],
    offset_col=None,
)
mv_result = mv_problem.run(algo='sa', max_iter=500, seed=42)
```

The search selects variables for each activity while the copula captures
dependence between activities.

### Latent-class search

```python
c = (
    ModelConstraints()
    .membership_only('FC_ENCODED')
    .force_include('OFFSET')
    .no_zi('LENGTH', 'CURVES', 'WIDTH', 'SLOPE')
    .no_random('URB', 'GRADEBR')
)

evaluator = builder.build_evaluator(
    variables=['URB', 'ACCESS', 'GRADEBR', 'CURVES', 'LENGTH',
               'SPEED', 'WIDTH', 'SLOPE', 'AVEPRE', 'FC_ENCODED'],
    constraints=c,
    default_roles=[0, 1, 2, 3, 5, 7, 8],
    max_latent_classes=2,
    R=150,
)
result = builder.run(evaluator, algo='sa', max_iter=500, seed=1)

spec = builder.make_manual_spec(
    fixed_terms=['AADT', 'SPEED', 'LENGTH'],
    rdm_cor_terms=['CURVES:normal', 'SLOPE:normal'],
    hetro_in_means=['AVEPRE'],
    membership_terms=['URB', 'ACCESS', 'GRADEBR'],
    dispersion=1,
    latent_classes=2,
)
fit = builder.fit_manual_model(manual_spec=spec, model='nb', R=200)

class_probs = builder.compute_latent_class_probabilities(
    fit, true_class_col='FC_ENCODED')
print(class_probs.head())
```

Pre-specified reference model:

```python
from metacountregressor import (
    load_book_latent_class_spec,
    describe_book_latent_class_spec,
)

describe_book_latent_class_spec()
spec = load_book_latent_class_spec()
fit = builder.fit_manual_model(manual_spec=spec, model='nb', R=200)
```

### Sparse risk surfaces

`metacountregressor.sparse` fits one sparse ARD regressor per (post, bucket)
panel from attendance, kickoff-time, calendar and fixture-type covariates, and
keeps the exact `(fixtures, posts, buckets)` shape through fitting, prediction,
leave-one-out validation and posterior sampling.

```python
from metacountregressor import RiskPredictor

predictor = RiskPredictor(posts_df=posts, n_buckets=28)
predictor.fit(fixtures_df, risk_panel)
risk, std = predictor.predict_panel(fixture_specs, return_std=True)
```

`example_sparse_risk_prediction.py` runs a complete synthetic example end to
end.

### Bayesian compilation

The Bayesian compiler preserves the selected structure and rebuilds its
likelihood in PyMC:

```bash
python -m pip install "metacountregressor[bayesian]"
```

```python
result = builder.run_search(evaluator, algo='sa', max_iter=3000, seed=7)
bayesian = builder.build_bayesian_model(result)
idata = bayesian.sample(draws=1000, tune=1000, chains=4, target_accept=0.9)
```

The compiler covers count and CMF, Gaussian linear, Tobit, and duration models,
including independent, grouped, and correlated random parameters,
heterogeneity, zero inflation, and latent classes. Count searches
marked as negative binomial compile to the mean-linked negative-binomial
Lindley likelihood; use `model='nbl'` for an explicit specification.

Pavement's combined regression/Markov/hazard search and multivariate copula
results are rejected explicitly until their full joint likelihoods have
dedicated compilers.

For NBL, the conditional model is negative binomial with success probability
`exp(-U)` and `U ~ Lindley(theta)`. The compiler uses the closed-form marginal
likelihood and sets `r = mu / h(theta)`, so `mu = exp(X beta + offset)` remains
the marginal mean. Adjust the prior with `priors={'nbl_theta_scale': 2.0}`.

### Output and results

Pass a `SearchOutputConfig` to write one JSON file per run:

```python
from metacountregressor import SearchOutputConfig

output_config = SearchOutputConfig(
    output_dir='results',
    experiment_name='example16_3_count',
    search_description='NB count search on Example 16-3',
    save_json=True,
    checkpoint_every=200,   # optional: write a resumable checkpoint
)
result = builder.run(
    evaluator, algo='sa', max_iter=2000, output_config=output_config)
print(result['saved_to'])
```

The file is named
`<experiment_name>_<family>_<algorithm>_<timestamp>.json` and contains the
configuration, family, algorithm, metadata, best score, and best
specification.

Rank several runs:

```python
import json
import pathlib

runs = [json.loads(p.read_text()) for p in pathlib.Path('results').glob('*.json')]
best = min(runs, key=lambda run: run['result']['best_score'])
print(best['result']['best_score'], best['algorithm'])
```

A checkpoint is written to `<experiment_name>_checkpoint.json`. Pass
`checkpoint["best_decision"]` as `init_solutions` to warm-start a rerun.

`print_coefficients(fit)` returns a `DataFrame`, so fitted tables can be
exported directly:

```python
from pathlib import Path

coef_df = builder.print_coefficients(fit)
slide_dir = Path('results/slide_assets')
slide_dir.mkdir(parents=True, exist_ok=True)
(slide_dir / 'fit_coefficients.md').write_text(
    coef_df.to_markdown(index=False), encoding='utf-8')
```

### HPC search

On PBS/Torque or SLURM, the package reads the scheduler walltime and uses it as
a `max_time` limit:

| Scheduler | Environment variable | Format |
| --- | --- | --- |
| PBS/Torque | `PBS_WALLTIME` | `HH:MM:SS` |
| SLURM | `SLURM_TIME_LIMIT` | seconds or `HH:MM:SS` |

Set it manually for local testing:

```python
result = builder.run(
    evaluator, algo='sa', max_iter=99999, max_time=3600)
```

PBS example:

```bash
#!/bin/bash
#PBS -N metacount_sa
#PBS -l nodes=1:ppn=4
#PBS -l walltime=04:00:00
#PBS -l mem=16gb
#PBS -j oe
#PBS -o logs/sa_seed42.log

module load python/3.11
cd $PBS_O_WORKDIR
source venv/bin/activate

python run_experiment.py sa 42 200 99999
```

SLURM array example:

```bash
#!/bin/bash
#SBATCH --job-name=metacount
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --output=logs/%j.log
#SBATCH --array=1-10

module load python/3.11
source venv/bin/activate

python run_experiment.py sa $SLURM_ARRAY_TASK_ID 200 99999
```

See the
[05_batch_script_tutorial.ipynb](https://github.com/zahern/MetaCount/blob/main/metacountregressor/metacountregressor/templates/05_batch_script_tutorial.ipynb)
for a reusable `run_experiment.py` template and result-collection scripts.

### GPU acceleration

The package runs on CPU out of the box and uses a GPU automatically when JAX
can see one:

```bash
pip install -U "jax[cuda]"
```

```python
from metacountregressor import device_summary
print(device_summary())
```

| Concern | Default | Override |
| --- | --- | --- |
| Platform | Auto-detect GPU, else CPU | `METACOUNT_JAX_PLATFORM=cpu`, `gpu`, or `tpu` |
| Float precision | float64 enabled | - |
| GPU memory | Grows on demand | `METACOUNT_GPU_PREALLOCATE=1` for exclusive nodes |
| Out-of-memory | Retry after clearing caches, then fall back to CPU | - |

### Common validation errors

The package raises clear errors rather than fitting something wrong:

- a column named in `id_col`, `y_col`, `offset_col`, `group_id_col`,
  `variables`, or a constraint that does not exist in the data
- family-specific arguments passed to the wrong family
- a CMF specification without `aadt_col`, `baseline_vars`, or `local_vars`
- CMF data with non-positive `AADT`
- survival search without `event_col`
- latent-class probabilities requested from a single-class fit

### Citation

```bibtex
@software{metacountregressor,
  author  = {Ahern, Zeke and Corry, Paul and Paz, Alexander},
  title   = {metacountregressor: JAX-first hierarchical search and fitting
             for count, CMF, duration, linear, survival, and multivariate models},
  url     = {https://github.com/zahern/MetaCount},
}
```

---

## Getting help

- Start with the [worked examples](https://github.com/zahern/MetaCount#worked-examples-and-tutorials).
- Ask the package itself: `get_help()` lists every built-in guide.
- Report a bug or request a feature at
  [github.com/zahern/MetaCount/issues](https://github.com/zahern/MetaCount/issues).
