# MetaCount Issue #75 Diagnostic Report (Phases 1–3)

All generator datasets in this workflow are **synthetic**. Zero-inflated
specifications are explicitly excluded by policy; diagnostic specifications
require `zi_terms=[]` and `zero_inflated=False`.

## Phase 1 — Installed-wheel capability verification

Clean environment used: `mc-release-1228` Python 3.12.16, with
`metacountregressor 1.0.228` installed from site-packages (not the source
tree). The probe was run from a temporary directory outside the checkout
using `scripts/mcr75_wheel_capability_probe.py`.

Recorded results (`mcr75_capability_report.json`):

- installed distribution version: `1.0.228`;
- PyPI resolved version: `1.0.228` — exact version match;
- installed import path:
  `...\envs\mc-release-1228\Lib\site-packages\metacountregressor\__init__.py`;
- `imported_from_source_tree`: `false`;
- PyPI wheel SHA-256:
  `3426fb44a4562af13fc5ded9c3dcc840468794ee748b148b6e3019a651182870`;
- local repo `dist` wheel SHA-256:
  `4ffa49b07c3ac5dea672bff7192396d9c90f4b6c1f41f077f757a34fd53d6d4d`
  — hash does **not** match the PyPI wheel, recorded explicitly rather than
  obscured;
- capability checks: NB2 imports, `build_model_from_manual_spec`, search
  algorithm instantiation, random-parameter specification APIs, fitted NB2
  prediction, and zero-inflation exclusion all **pass**.

## Phase 2 — Synthetic RP-NB2 recovery

`metacountregressor/mcr75_diagnostics.py::run_rp_recovery` evaluates
`RP-01_fixed_nb2`, `RP-02_independent_rp`, and `RP-03_correlated_rp` on the
same deterministic synthetic NB2 datasets, checking convergence/status, finite
likelihood, parameter count, positive dispersion, finite standard errors,
positive-eigenspace covariance validity, random-parameter identification, and
explicit distributions. The run also supports draw-sensitivity settings at
200/500/1000 and multiple seeds. A lightweight parametric-bootstrap
boundary-LR helper is provided (`boundary_lrt_bootstrap`) alongside the
existing boundary-mixture utility.

The committed local artifact `mcr75_rp_recovery.csv` is a compact local smoke
not a full HPC/acceptance result:

- seed `75`, `R=10`, `n=60`, quick mode;
- all three cases returned `status=ok` with finite likelihood, finite SEs,
  valid covariance and positive dispersion;
- random-parameter identification flags are recorded; with this compact
  sample/R the RP identification screen is conservative (`False` for the RP
  cases), so the full multi-seed `R=200/500/1000` run remains required before
  claiming RP recovery acceptance.

Full local/HPC command:

```bash
python scripts/run_mcr75_diagnostics.py --output-dir results/mcr75 \
  --full --seeds 0 1 2 3 4 --R-values 200 500 1000
```

## Phase 3 — Observed hard-braking proxy integration

Synthetic dataset (`make_hb_proxy_dataset`):

- separate `crash_exposure` (used as `log_crash_exposure` offset) and
  `hb_exposure` (denominator of `hb_proxy = log1p(hard_braking / hb_exposure)`);
- observed zero hard braking with positive HB coverage is retained as a real
  zero proxy;
- missing telematics coverage rows have missing `hard_braking`, `hb_exposure`
  and `hb_proxy` and are flagged (`hb_coverage=False`), never converted to
  zero HB;
- M1 geometry/traffic/crash-exposure baseline and M2 with observed HB proxy are
  evaluated on identical held-out complete-coverage rows;
- M2 tested with HB fixed, HB independent random, and HB correlated with
  geometry random effects through the production `ExperimentBuilder` API;
- held-out NB2 log-likelihood, MAE, calibration, top-decile capture and
  maximum prediction are recorded; predictions are never clipped.

Committed local artifact `mcr75_proxy_integration.csv` is a compact smoke
(`n=150`, `R=10`, `gamma=0.9`, seed 75): all four model cases fit and predict
successfully; the synthetic gamma estimate/held-out comparison are recorded
on the compact sample. The full `--full` run is reserved for the
informative-sample/HPC acceptance phase.

## Phase 6 — HPC receipt status

No QUT Aqua PBS job has been run in this local environment. `mcr75_hpc_receipt.json`
explicitly records local provenance and `status="pending_hpc_execution"`; it is
not a claim of completed HPC verification. The same diagnostic commands and
outputs are scripted in `scripts/run_mcr75_diagnostics.py` so the verified
release can be rerun unchanged on Aqua.
