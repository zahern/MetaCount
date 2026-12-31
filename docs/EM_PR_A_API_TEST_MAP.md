# EMA01-EMA10: source API and fixture map

The source of truth is `metacountregressor/main_hpc_lc_patch.py`. It exports `fit_em`, `fit_em_squarem`, `build_model_from_manual_spec`, `build_param_index`, `mixed_model_loglik`, `_seed_classes_from_clusters`, and `compute_lc_posteriors`. `compute_lc_posteriors(params, data, spec)` returns `(posterior, log_pi, logL)`; posterior is N x C. Existing `fit_em(..., return_trace=True)` returns `(best_params, trace)` with tuple rows `(iteration, T, m_iters, LL, delta_LL, class_shares)`, not a typed convergence status. The package also monkey-patches `main_hpc.fit_em` to SQUAREM, so direct `lc.fit_em` and `main_hpc.fit_em` are not interchangeable baseline paths.

| Test | Existing source entry point | New or required interface | Fixture and assertion |
|---|---|---|---|
| EMA01 | `lc.fit_em`, `lc.fit_em_squarem` | Disabled multi-start compatibility | Deterministic NB2 LC2 builder, fixed initial vector, compare params/objective with corresponding baseline, not across standard vs SQUAREM |
| EMA02 | `lc._seed_classes_from_clusters` | `fit_em_multistart` | Three seeded explicit starts, distinct init hashes, identical rerun |
| EMA03 | `lc.fit_em` | `fit_em_multistart` instrumentation | Monkeypatch per-start runner; assert same data/spec/max_iter/tol and objective |
| EMA04 | `lc.compute_lc_posteriors` | `em_class_diagnostics.class_responsibility_diagnostics` | Exact 4x2 responsibility matrix, counts 2/2, invalid rows rejected |
| EMA05 | Existing in-loop `mean_w` and `min_class_proportion` | Read-only class diagnostics | 200x2 matrix with 0.5% effective second class; thresholds 5% vs 0.1%; no mutation |
| EMA06 | `lc.fit_em(..., return_trace=True)` | `classify_em_termination` / `fit_em_multistart` receipt | Distinguish max_iter, convergence, numerical failure, missing gradient (`NOT_MEASURED`) |
| EMA07 | `lc.fit_em` | Multi-start failure receipt and typed all-failed exception | Inject valid/NaN/exception/capped start; retain every result |
| EMA08 | `lc.mixed_model_loglik` (returns **negative** LL objective) | Multi-start training selection | Compare actual log likelihood `-float(mixed_model_loglik(...))`, not minimise raw LL |
| EMA09 | `lc.compute_lc_posteriors` | Read-only class diagnostics | Permute 5x3 posterior columns and align counts/shares/hard labels |
| EMA10 | `lc.build_param_index`, `lc.ModelSpec` | Versioned serialisable multi-start receipts | Hash init vectors; record spec, seed, objective, class diagnostics and selected ID |

## Test maturity

EMA01-EMA12 are now implemented against the production latent-class builder,
EM runner, posterior API and diagnostics helpers.  EMA04, EMA05 and EMA09 use
deterministic responsibility fixtures; EMA06 uses both exact classification
fixtures and a live max-iteration EM run; EMA11 exercises real LC2 and LC3 NB2
models through `build_model_from_manual_spec`, `fit_em`, `compute_lc_posteriors`
and `fit_em_multistart`.  The local acceptance run completed with **13 passed**
for the five PR A test modules.

Follow-up LC3 validation adds `metacountregressor/lc3_recovery.py` and four test
modules (`test_em_lc3_synthetic_recovery.py`, `test_em_lc3_membership_recovery.py`,
`test_em_lc3_collapse.py`, `test_em_lc3_multistart_comparison.py`).  Receipts now
also include final parameter hashes, effective class counts/shares, explicit
`best_valid` versus `best_converged` winners and `selection_policy`; repeated
starts on the same training data reuse compiled M-step runners without changing
any likelihood calculation.

## Implementation cautions

- The current `fit_em` uses temperature-annealed E-step weights and an in-loop class-balance prior. The final untempered posterior returned by `compute_lc_posteriors` is not necessarily identical to the last tempered E-step weights. Label diagnostics accordingly.
- The existing EM trace does not identify termination cause. A short trace is not proof of convergence, and reaching the cap must be `MAX_ITER`.
- Diagnostics are observational; do not modify `tau`, apply floors or silently alter the optimisation objective.
- Do not confuse a model's posterior occupancy with statistically distinguishable class-specific distributions.
