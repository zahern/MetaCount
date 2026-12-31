from importlib import import_module
import sys
import warnings
try:
    from ._version import __version__
except ImportError:
    from _version import __version__


def _relax_stream_encoding() -> None:
    """Stop decorative output from crashing on narrow-encoding consoles.

    The library prints box-drawing rules, arrows and check marks in its
    progress/summary output.  On a Windows console (and in many CI log
    readers) stdout is cp1252, which cannot encode those code points, so a
    perfectly good run dies with ``UnicodeEncodeError`` from deep inside a
    ``print`` call.

    Only the *error handler* is relaxed - the encoding itself is untouched,
    so a UTF-8 terminal still renders every glyph exactly as intended and a
    cp1252 terminal falls back to escaped forms instead of raising.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError):  # pragma: no cover
            pass


_relax_stream_encoding()

__all__ = [
    "__version__",
    # Builders
    "CMFExperimentBuilder",
    # CMF exposure bases and the two-level CMF hypothesis ladder
    "AADT_BASES",
    "ROUNDABOUT_BASES",
    "AADTDefinition",
    "describe_basis",
    "guard_aadt_basis",
    "two_way_roads_to_entering",
    "total_entering_from_roads",
    "cmf_at",
    "cmf_grid",
    "HierarchicalCMFSpec",
    "predict_cmf_mean",
    "counterfactual_cmf",
    "FrozenForms",
    "fit_forms",
    "LegacyCMFCapability",
    "LEGACY_CMF_CAPABILITIES",
    "HierarchySpec",
    "CMFHypothesis",
    "hypothesis_ladder",
    "fit_fixed_cmf",
    "fit_hypotheses",
    "comparison_table",
    "partial_pooling_table",
    "fit_group_levels",
    "boundary_lrt",
    "ExperimentBuilder",
    "StructureEvaluatorLC",
    # Search failure classification and diagnostics
    "InvalidSpecificationError",
    "NumericalEstimationError",
    "EnvironmentDependencyError",
    "FailureRecord",
    "SearchFailureTracker",
    # Experiment copilot / CLI
    "ExperimentCopilot",
    "OpenAICompatibleAdvisor",
    "RuleBasedAdvisor",
    "run_cli",
    # Constraints & config
    "ModelConstraints",
    "SearchOutputConfig",
    "save_fit",
    "load_fit",
    # Significance-aware ranking and Wald inference
    "Candidate",
    "Term",
    "RankingPolicy",
    "RankingDecision",
    "InferenceResult",
    "JointWaldResult",
    "evaluate",
    "rank",
    "winner",
    "evaluate_candidate",
    "rank_candidates",
    "select_winner",
    "coerce_ranking_policy",
    "normal_wald_pvalue",
    "boundary_lrt_pvalue",
    "covariance_from_hessian",
    "inference_from_covariance",
    "inference_from_hessian",
    "joint_wald_test",
    "terms_from_mapping",
    # Random-parameter structural equation (means/vars helping hands + GSE)
    "RPStructuralSpec",
    "rp_local_mean",
    "rp_local_logsd",
    "rp_draws_independent",
    "rp_draws_correlated",
    "standardise_scores",
    "structural_equation_latex",
    # Family search problems
    "CMFFamilySearchProblem",
    "DurationSearchProblem",
    "LinearSearchProblem",
    "MultivariateSearchProblem",
    "BayesianModel",
    "DeviceProfileResult",
    "DeviceProfileSearch",
    "ProfileRoles",
    "device_kernel",
    "grouped_folds",
    "validate_profiles",
    "BayesianModelError",
    "build_bayesian_model",
    "resolve_search_spec",
    # Data loaders
    "load_example16_3_model_data",
    "load_example16_3_raw_data",
    "load_example_crash_data",
    "load_example_duration_data",
    "load_example_linear_data",
    "load_example_panel_data",
    "load_example_platform_gap_duration_data",
    "load_example_platform_speed_data",
    # Help system
    "get_help",
    "load_book_latent_class_spec",
    "describe_book_latent_class_spec",
    "load_book_cmf_spec",
    "describe_book_cmf_spec",
    "load_book_nb_baseline_spec",
    "describe_book_nb_baseline_spec",
    # Helper utilities
    "extract_summary",
    "extract_search_best",
    "compare_models",
    # Synthetic data generation
    "make_synthetic_count_data",
    # Fit inspection
    "FitResult",
    "print_fit",
    # Bivariate copula NB (Ahmad, Gayah & Donnell 2023) – joint
    # negative-binomial models with Frank / Normal / Kimeldorf-Sampson
    # copulas for modelling crash counts and near-miss counts jointly.
    "BivariateCopulaNB",
    "BivariateCopulaFit",
    "bivariate_copula_loglik",
    "famoye_bivariate_nb_loglik",
    "marshall_olkin_nb_loglik",
    "frank_logpdf",
    "normal_logpdf",
    "kimeldorf_sampson_logpdf",
    "fit_copula_bivariate_nb",
    "fit_famoye_nb",
    "fit_marshall_olkin_nb",
    "compare_bivariate_copulas",
    "compare_ifm_vs_joint_mle",
    # Multivariate count regression – jointly predict M activity counts
    # per person using NB (or Poisson) marginals + Gaussian / vine-Frank copula.
    "MultivariateCountRegressor",
    "MultivariateCountFit",
    "gaussian_copula_loglik",
    "vine_frank_copula_loglik",
    "fit_multivariate_activity_model",
    # Plotting & figures
    "generate_all_lc_figures",
    "plot_search_convergence",
    "plot_objective_trace",
    "plot_class_profiles",
    # CMF plotting & figures
    "generate_all_cmf_figures",
    "plot_cmf_search_convergence",
    "plot_cmf_obs_vs_pred",
    "plot_cmf_model_comparison",
    # Pavement deterioration (clusterwise log-log regression search)
    "PavementCLROptimizer",
    "PavementTemporalComparison",
    # Joint search over membership, variables and error structure
    "PavementPanel",
    "PavementJointSearch",
    "PavementJointResult",
    "compare_clusters",
    "forecast_future",
    "forecast_known",
    "future_rows",
    "fit_cluster_structure",
    "log_transform_pavement",
    "fit_cluster_ols",
    "fit_cluster_ar1",
    "fit_cluster_ar2",
    "fit_cluster_random_walk",
    "fit_cluster_nur",
    "TemporalRandomParameterFit",
    "TemporalRandomParameterRegressor",
    "fit_temporal_random_parameter_model",
    "temporal_covariance",
    "forecast_deterioration",
    "forecast_to_threshold",
    # JAX device / backend configuration (GPU support)
    "configure_jax",
    "device_summary",
    "get_device_info",
    # Pavement deterioration: continuous-outcome engine (functional forms,
    # Markov transitions, hazard/survival, GP forms, pipeline evaluator)
    "PavementConstraints",
    "PavementDeteriorationEvaluator",
    "PavementEvalResult",
    "MetacountRegressorBridge",
    "run_pavement_pipeline",
    "run_pavement_multiobjective_search",
    "run_pavement_sparse_agds",
    "PavementMultiObjectiveEvaluator",
    # pavement building blocks
    "fit_form",
    "HierarchicalSPFSpec",
    "HierarchicalSPF",
    "fit_hierarchical_spf",
    "HierarchicalSPFSearch",
    "build_design",
    "transform_col",
    "discretize",
    "fit_transitions",
    "forward_propagate",
    "markov_bic",
    "composite_bic",
    "fit_hazard",
    "GPSymbolicRegressor",
    "tree_to_lambda",
    # System dynamics (stock-flow twin + GP form discovery)
    "SystemDynamicsModel",
    "fit_system_dynamics",
    "fit_speed_density",
    "fit_propensity_lookup",
    "fit_sd_forms",
    "sd_regime",
    "sd_predict",
    "gp_discover_form",
    "SD_EDGES",
    # Continuous functional-form discovery for count models
    "TRANSFORMS",
    "apply_transform",
    "expand_forms",
    "expand_interactions",
    "poisson_bic_screen",
    "discover_best_form",
    "DEFAULT_FORMS",
    # Searchable temporal functional forms (non-spline)
    "TemporalFormsConfig",
    "TemporalDesign",
    "build_temporal_forms",
    "event_time_features",
    "time_of_day_features",
    "harmonic_features",
    "lagged_features",
    "spatial_lag_features",
    "validate_exposure_counts",
    "ExposureReport",
    "check_identifiability",
    "IdentifiabilityReport",
    "enforce_strong_heredity",
    "phase_contrasts",
    "predicted_profile",
    "TEMPORAL_STAGES",
    "PHASE_LEVELS",
    "DEFAULT_HARMONIC_PERIOD_MINUTES",
    # Separable temporal families and production temporal search
    "TemporalSpec",
    "TemporalBaseline",
    "TemporalDesignConfig",
    "TemporalFamilyDesign",
    "TemporalFeatureProvenance",
    "TemporalLeakageError",
    "build_temporal_design",
    "default_temporal_specs",
    "temporal_candidates",
    "extended_temporal_candidates",
    "temporal_neighbours",
    "TemporalModelHistory",
    "TemporalFittedModel",
    "TemporalSearchResult",
    "fit_temporal_model",
    "fit_temporal_search",
    "export_segment_bin_predictions",
    "compare_temporal_forecast_surfaces",
    "compare_temporal_model_surfaces",
    "validate_temporal_features",
    # Pavement structure -> Approximate Bayesian Computation (ABC)
    "export_pavement_bayes",
    "export_pavement_structure",
    "run_pavement_abc",
    "compare_pavement_coefficients",
    "compare_pavement_outcomes",
    "make_pavement_bayes_report",
    # Survival / hazard.  AFT_FAMILIES report time ratios (exp(beta));
    # PH_FAMILIES report hazard ratios (exp(beta)).  Not interchangeable.
    "AFTFitter",
    "SurvivalModel",
    "SurvivalSearchProblem",
    "aft_loglik",
    "ph_loglik",
    "AFT_FAMILIES",
    "PH_FAMILIES",
    "ALL_SURVIVAL_FAMILIES",
    # Deterministic validation folds
    "Fold",
    "ValidationFolds",
    "make_folds",
    # Nested selection, fit and predict
    "CountModelCandidate",
    "FitConvergence",
    "LikelihoodConstants",
    "NestedFoldFit",
    "NestedValidationResult",
    "nested_select_fit_predict",
    # Sparse risk surfaces (metacountregressor.sparse)
    "RiskPredictor",
    "RiskPanel",
    "PanelGeometry",
    "FeatureContract",
    "SparseBayesianRegressor",
    "SparseSolver",
    "quick_sparsity_path",
    "VariantRunner",
    "Variant",
    "VariantOutput",
    "BootstrapEnsemble",
    "SparseVariantFactory",
    "PanelVariantFactory",
    "run_variants",
    "build_fixture_dataframe",
]

_EXPORTS = {
    # Experiment copilot / CLI (shipped inside metacountregressor)
    "ExperimentCopilot": ("copilot", "ExperimentCopilot"),
    "OpenAICompatibleAdvisor": ("copilot", "OpenAICompatibleAdvisor"),
    "RuleBasedAdvisor": ("copilot", "RuleBasedAdvisor"),
    "run_cli": ("copilot.cli", "run_cli"),
    "CMFExperimentBuilder": ("cmf_package", "CMFExperimentBuilder"),
    # CMF exposure bases and the two-level CMF hypothesis ladder
    "AADT_BASES": ("cmf_exposure", "AADT_BASES"),
    "ROUNDABOUT_BASES": ("cmf_exposure", "ROUNDABOUT_BASES"),
    "AADTDefinition": ("cmf_exposure", "AADTDefinition"),
    "describe_basis": ("cmf_exposure", "describe_basis"),
    "guard_aadt_basis": ("cmf_exposure", "guard_aadt_basis"),
    "two_way_roads_to_entering": (
        "cmf_exposure", "two_way_roads_to_entering"),
    "total_entering_from_roads": (
        "cmf_exposure", "total_entering_from_roads"),
    "cmf_at": ("cmf_exposure", "cmf_at"),
    "cmf_grid": ("cmf_exposure", "cmf_grid"),
    "HierarchicalCMFSpec": ("cmf_spec", "HierarchicalCMFSpec"),
    "LegacyCMFCapability": ("cmf_spec", "LegacyCMFCapability"),
    "LEGACY_CMF_CAPABILITIES": ("cmf_spec", "LEGACY_CMF_CAPABILITIES"),
    "HierarchySpec": ("cmf_hierarchy", "HierarchySpec"),
    "CMFHypothesis": ("cmf_hierarchy", "CMFHypothesis"),
    "hypothesis_ladder": ("cmf_hierarchy", "hypothesis_ladder"),
    "fit_fixed_cmf": ("cmf_hierarchy", "fit_fixed_cmf"),
    "fit_hypotheses": ("cmf_hierarchy", "fit_hypotheses"),
    "comparison_table": ("cmf_hierarchy", "comparison_table"),
    "partial_pooling_table": ("cmf_hierarchy", "partial_pooling_table"),
    "fit_group_levels": ("cmf_hierarchy", "fit_group_levels"),
    "boundary_lrt": ("cmf_hierarchy", "boundary_lrt"),
    "CMFFamilySearchProblem": ("family_search", "CMFFamilySearchProblem"),
    "DurationSearchProblem": ("family_search", "DurationSearchProblem"),
    "ExperimentBuilder": ("experiment_package", "ExperimentBuilder"),
    "InvalidSpecificationError": ("search_errors", "InvalidSpecificationError"),
    "NumericalEstimationError": ("search_errors", "NumericalEstimationError"),
    "EnvironmentDependencyError": ("search_errors", "EnvironmentDependencyError"),
    "FailureRecord": ("search_errors", "FailureRecord"),
    "SearchFailureTracker": ("search_errors", "SearchFailureTracker"),
    "LinearSearchProblem": ("family_search", "LinearSearchProblem"),
    "MultivariateSearchProblem": ("family_search", "MultivariateSearchProblem"),
    # Survival / hazard.  AFT_FAMILIES report time ratios (exp(beta)); the
    # PH_FAMILIES report hazard ratios (exp(beta)).  They are not
    # interchangeable, which is why both sets are exported by name.
    "AFTFitter": ("survival_models", "AFTFitter"),
    "SurvivalModel": ("survival_models", "SurvivalModel"),
    "SurvivalSearchProblem": ("survival_models", "SurvivalSearchProblem"),
    "aft_loglik": ("survival_models", "aft_loglik"),
    "ph_loglik": ("survival_models", "ph_loglik"),
    "AFT_FAMILIES": ("survival_models", "AFT_FAMILIES"),
    "PH_FAMILIES": ("survival_models", "PH_FAMILIES"),
    "ALL_SURVIVAL_FAMILIES": ("survival_models", "ALL_SURVIVAL_FAMILIES"),
    "BayesianModel": ("bayesian_model", "BayesianModel"),
    "DeviceProfileResult": ("device_profiles", "DeviceProfileResult"),
    "DeviceProfileSearch": ("device_profiles", "DeviceProfileSearch"),
    "ProfileRoles": ("device_profiles", "ProfileRoles"),
    "device_kernel": ("device_profiles", "device_kernel"),
    "grouped_folds": ("device_profiles", "grouped_folds"),
    "validate_profiles": ("device_profiles", "validate_profiles"),
    "BayesianModelError": ("bayesian_model", "BayesianModelError"),
    "build_bayesian_model": ("bayesian_model", "build_bayesian_model"),
    "resolve_search_spec": ("bayesian_model", "resolve_search_spec"),
    "ModelConstraints": ("model_constraints", "ModelConstraints"),
    "RPStructuralSpec": ("random_parameter_structure", "RPStructuralSpec"),
    "rp_local_mean": ("random_parameter_structure", "rp_local_mean"),
    "rp_local_logsd": ("random_parameter_structure", "rp_local_logsd"),
    "rp_draws_independent": ("random_parameter_structure", "rp_draws_independent"),
    "rp_draws_correlated": ("random_parameter_structure", "rp_draws_correlated"),
    "standardise_scores": ("random_parameter_structure", "standardise_scores"),
    "structural_equation_latex": (
        "random_parameter_structure", "structural_equation_latex"),
    "SearchOutputConfig": ("output_config", "SearchOutputConfig"),
    "save_fit": ("output_config", "save_fit"),
    "load_fit": ("output_config", "load_fit"),
    # Significance-aware ranking and Wald inference
    "Candidate": ("significance", "Candidate"),
    "Term": ("significance", "Term"),
    "RankingPolicy": ("significance", "RankingPolicy"),
    "RankingDecision": ("significance", "RankingDecision"),
    "InferenceResult": ("significance", "InferenceResult"),
    "JointWaldResult": ("significance", "JointWaldResult"),
    "evaluate": ("significance", "evaluate"),
    "rank": ("significance", "rank"),
    "winner": ("significance", "winner"),
    "evaluate_candidate": ("significance", "evaluate_candidate"),
    "rank_candidates": ("significance", "rank_candidates"),
    "select_winner": ("significance", "select_winner"),
    "coerce_ranking_policy": ("significance", "coerce_ranking_policy"),
    "normal_wald_pvalue": ("significance", "normal_wald_pvalue"),
    "boundary_lrt_pvalue": ("significance", "boundary_lrt_pvalue"),
    "covariance_from_hessian": ("significance", "covariance_from_hessian"),
    "inference_from_covariance": ("significance", "inference_from_covariance"),
    "inference_from_hessian": ("significance", "inference_from_hessian"),
    "joint_wald_test": ("significance", "joint_wald_test"),
    "terms_from_mapping": ("significance", "terms_from_mapping"),
    "StructureEvaluatorLC": ("experiment_package", "StructureEvaluatorLC"),
    "load_example16_3_model_data": ("sample_data", "load_example16_3_model_data"),
    "load_example16_3_raw_data": ("sample_data", "load_example16_3_raw_data"),
    "load_example_crash_data": ("sample_data", "load_example_crash_data"),
    "load_example_duration_data": ("sample_data", "load_example_duration_data"),
    "load_example_linear_data": ("sample_data", "load_example_linear_data"),
    "load_example_panel_data": ("sample_data", "load_example_panel_data"),
    "load_example_platform_gap_duration_data": ("sample_data", "load_example_platform_gap_duration_data"),
    "load_example_platform_speed_data": ("sample_data", "load_example_platform_speed_data"),
    # Help system
    "get_help": ("help", "get_help"),
    "load_book_latent_class_spec": ("fitted_specifications", "load_book_latent_class_spec"),
    "describe_book_latent_class_spec": ("fitted_specifications", "describe_book_latent_class_spec"),
    "load_book_cmf_spec": ("fitted_specifications", "load_book_cmf_spec"),
    "describe_book_cmf_spec": ("fitted_specifications", "describe_book_cmf_spec"),
    "load_book_nb_baseline_spec": ("fitted_specifications", "load_book_nb_baseline_spec"),
    "describe_book_nb_baseline_spec": ("fitted_specifications", "describe_book_nb_baseline_spec"),
    # Helper utilities
    "extract_summary": ("experiment_package", "extract_summary"),
    "extract_search_best": ("experiment_package", "extract_search_best"),
    "compare_models": ("experiment_package", "compare_models"),
    # Validation folds
    "Fold": ("validation", "Fold"),
    "ValidationFolds": ("validation", "ValidationFolds"),
    "make_folds": ("validation", "make_folds"),
    # Nested selection, fit and predict
    "CountModelCandidate": ("nested_validation", "CountModelCandidate"),
    "FitConvergence": ("nested_validation", "FitConvergence"),
    "LikelihoodConstants": ("nested_validation", "LikelihoodConstants"),
    "NestedFoldFit": ("nested_validation", "NestedFoldFit"),
    "NestedValidationResult": ("nested_validation", "NestedValidationResult"),
    "nested_select_fit_predict": ("nested_validation", "nested_select_fit_predict"),
    # Synthetic data generation
    "make_synthetic_count_data": ("experiment_package", "make_synthetic_count_data"),
    # Fit inspection
    "FitResult": ("experiment_package", "FitResult"),
    "print_fit": ("experiment_package", "print_fit"),
    # Plotting
    "generate_all_lc_figures": ("lc_plotting", "generate_all_lc_figures"),
    "plot_search_convergence": ("lc_plotting", "plot_search_convergence"),
    "plot_objective_trace": ("lc_plotting", "plot_objective_trace"),
    "plot_class_profiles": ("lc_plotting", "plot_class_profiles"),
    # CMF
    "generate_all_cmf_figures": ("cmf_plotting", "generate_all_cmf_figures"),
    "plot_cmf_search_convergence": ("cmf_plotting", "plot_cmf_search_convergence"),
    "plot_cmf_obs_vs_pred": ("cmf_plotting", "plot_cmf_obs_vs_pred"),
    "plot_cmf_model_comparison": ("cmf_plotting", "plot_cmf_model_comparison"),
    # Multivariate count regression
    "MultivariateCountRegressor": ("multivariate_count_regressor", "MultivariateCountRegressor"),
    "MultivariateCountFit": ("multivariate_count_regressor", "MultivariateCountFit"),
    "gaussian_copula_loglik": ("multivariate_count_regressor", "gaussian_copula_loglik"),
    "vine_frank_copula_loglik": ("multivariate_count_regressor", "vine_frank_copula_loglik"),
    "fit_multivariate_activity_model": ("multivariate_count_regressor", "fit_multivariate_activity_model"),
    # Bivariate copula NB
    "BivariateCopulaNB": ("bivariate_copula", "BivariateCopulaNB"),
    "BivariateCopulaFit": ("bivariate_copula", "BivariateCopulaFit"),
    "bivariate_copula_loglik": ("bivariate_copula", "bivariate_copula_loglik"),
    "famoye_bivariate_nb_loglik": ("bivariate_copula", "famoye_bivariate_nb_loglik"),
    "marshall_olkin_nb_loglik": ("bivariate_copula", "marshall_olkin_nb_loglik"),
    "frank_logpdf": ("bivariate_copula", "frank_logpdf"),
    "normal_logpdf": ("bivariate_copula", "normal_logpdf"),
    "kimeldorf_sampson_logpdf": ("bivariate_copula", "kimeldorf_sampson_logpdf"),
    "fit_copula_bivariate_nb": ("bivariate_copula", "fit_copula_bivariate_nb"),
    "fit_famoye_nb": ("bivariate_copula", "fit_famoye_nb"),
    "fit_marshall_olkin_nb": ("bivariate_copula", "fit_marshall_olkin_nb"),
    "compare_bivariate_copulas": ("bivariate_copula", "compare_bivariate_copulas"),
    "compare_ifm_vs_joint_mle": (
        "bivariate_copula", "compare_ifm_vs_joint_mle"
    ),
    # Pavement deterioration
    "PavementCLROptimizer": ("pavement_clr", "PavementCLROptimizer"),
    "PavementTemporalComparison": ("pavement_clr", "PavementTemporalComparison"),
    "PavementPanel": ("pavement_joint", "PavementPanel"),
    "PavementJointSearch": ("pavement_joint", "PavementJointSearch"),
    "PavementJointResult": ("pavement_joint", "PavementJointResult"),
    "compare_clusters": ("pavement_forecast", "compare_clusters"),
    "forecast_future": ("pavement_forecast", "forecast_future"),
    "forecast_known": ("pavement_forecast", "forecast_known"),
    "future_rows": ("pavement_forecast", "future_rows"),
    "fit_cluster_structure": ("pavement_joint", "fit_cluster_structure"),
    "log_transform_pavement": ("pavement_clr", "log_transform_pavement"),
    "fit_cluster_ols": ("pavement_clr", "fit_cluster_ols"),
    "fit_cluster_ar1": ("pavement_clr", "fit_cluster_ar1"),
    "fit_cluster_ar2": ("pavement_clr", "fit_cluster_ar2"),
    "fit_cluster_random_walk": ("pavement_clr", "fit_cluster_random_walk"),
    "fit_cluster_nur": ("pavement_clr", "fit_cluster_nur"),
    "TemporalRandomParameterFit": ("temporal_models", "TemporalRandomParameterFit"),
    "TemporalRandomParameterRegressor": ("temporal_models", "TemporalRandomParameterRegressor"),
    "fit_temporal_random_parameter_model": ("temporal_models", "fit_temporal_random_parameter_model"),
    "temporal_covariance": ("temporal_models", "temporal_covariance"),
    "forecast_deterioration": ("pavement_clr", "forecast_deterioration"),
    "forecast_to_threshold": ("pavement_clr", "forecast_to_threshold"),
    # JAX device / backend configuration (GPU support)
    "configure_jax": ("_jax_config", "configure_jax"),
    "device_summary": ("_jax_config", "device_summary"),
    "get_device_info": ("_jax_config", "get_device_info"),
    # Pavement deterioration: continuous-outcome engine
    "PavementConstraints": ("pavement_pipeline", "Constraints"),
    "PavementDeteriorationEvaluator": (
        "pavement_pipeline", "PavementDeteriorationEvaluator"),
    "PavementEvalResult": ("pavement_pipeline", "EvalResult"),
    "MetacountRegressorBridge": ("pavement_pipeline", "MetacountRegressorBridge"),
    "run_pavement_pipeline": ("pavement_pipeline", "run_pipeline"),
    "run_pavement_multiobjective_search": (
        "pavement_search", "run_pavement_multiobjective_search"),
    "run_pavement_sparse_agds": (
        "pavement_search", "run_pavement_sparse_agds"),
    "PavementMultiObjectiveEvaluator": (
        "pavement_search", "PavementMultiObjectiveEvaluator"),
    # pavement building blocks
    "fit_form": ("pavement_forms", "fit_form"),
    "HierarchicalSPFSpec": ("hierarchical_spf", "HierarchicalSPFSpec"),
    "HierarchicalSPF": ("hierarchical_spf", "HierarchicalSPF"),
    "fit_hierarchical_spf": ("hierarchical_spf", "fit_hierarchical_spf"),
    "HierarchicalSPFSearch": ("hierarchical_spf", "HierarchicalSPFSearch"),
    "build_design": ("pavement_forms", "build_design"),
    "transform_col": ("pavement_forms", "transform_col"),
    "discretize": ("pavement_markov", "discretize"),
    "fit_transitions": ("pavement_markov", "fit_transitions"),
    "forward_propagate": ("pavement_markov", "forward_propagate"),
    "markov_bic": ("pavement_markov", "markov_bic"),
    "composite_bic": ("pavement_markov", "composite_bic"),
    "fit_hazard": ("pavement_hazard", "fit_hazard"),
    "GPSymbolicRegressor": ("pavement_gp", "GPSymbolicRegressor"),
    "tree_to_lambda": ("pavement_gp", "tree_to_lambda"),
    # System dynamics (stock-flow twin + GP form discovery)
    "SystemDynamicsModel": ("system_dynamics", "SystemDynamicsModel"),
    "fit_system_dynamics": ("system_dynamics", "fit_system_dynamics"),
    "fit_speed_density": ("system_dynamics", "fit_speed_density"),
    "fit_propensity_lookup": ("system_dynamics", "fit_propensity_lookup"),
    "fit_sd_forms": ("system_dynamics", "fit_sd_forms"),
    "sd_regime": ("system_dynamics", "sd_regime"),
    "sd_predict": ("system_dynamics", "sd_predict"),
    "gp_discover_form": ("system_dynamics", "gp_discover_form"),
    "SD_EDGES": ("system_dynamics", "SD_EDGES"),
    # Continuous functional-form discovery for count models
    "TRANSFORMS": ("functional_forms", "TRANSFORMS"),
    "apply_transform": ("functional_forms", "apply_transform"),
    "expand_forms": ("functional_forms", "expand_forms"),
    "FrozenForms": ("functional_forms", "FrozenForms"),
    "fit_forms": ("functional_forms", "fit_forms"),
    # Expected crashes and CMFs of a fitted two-tier model on new data
    "predict_cmf_mean": ("cmf_counterfactual", "predict_cmf_mean"),
    "counterfactual_cmf": ("cmf_counterfactual", "counterfactual_cmf"),
    "expand_interactions": ("functional_forms", "expand_interactions"),
    "poisson_bic_screen": ("functional_forms", "poisson_bic_screen"),
    "discover_best_form": ("functional_forms", "discover_best_form"),
    "DEFAULT_FORMS": ("functional_forms", "DEFAULT_FORMS"),
    # Searchable temporal functional forms (non-spline)
    "TemporalFormsConfig": ("temporal_forms", "TemporalFormsConfig"),
    "TemporalDesign": ("temporal_forms", "TemporalDesign"),
    "build_temporal_forms": ("temporal_forms", "build_temporal_forms"),
    "event_time_features": ("temporal_forms", "event_time_features"),
    "time_of_day_features": ("temporal_forms", "time_of_day_features"),
    "harmonic_features": ("temporal_forms", "harmonic_features"),
    "lagged_features": ("temporal_forms", "lagged_features"),
    "spatial_lag_features": ("temporal_forms", "spatial_lag_features"),
    "validate_exposure_counts": ("temporal_forms", "validate_exposure_counts"),
    "ExposureReport": ("temporal_forms", "ExposureReport"),
    "check_identifiability": ("temporal_forms", "check_identifiability"),
    "IdentifiabilityReport": ("temporal_forms", "IdentifiabilityReport"),
    "enforce_strong_heredity": ("temporal_forms", "enforce_strong_heredity"),
    "phase_contrasts": ("temporal_forms", "phase_contrasts"),
    "predicted_profile": ("temporal_forms", "predicted_profile"),
    "TEMPORAL_STAGES": ("temporal_forms", "TEMPORAL_STAGES"),
    "PHASE_LEVELS": ("temporal_forms", "PHASE_LEVELS"),
    "DEFAULT_HARMONIC_PERIOD_MINUTES": (
        "temporal_forms", "DEFAULT_HARMONIC_PERIOD_MINUTES"),
    # Separable temporal families and production temporal search
    "TemporalSpec": ("temporal_families", "TemporalSpec"),
    "TemporalBaseline": ("temporal_families", "TemporalBaseline"),
    "TemporalDesignConfig": ("temporal_families", "TemporalDesignConfig"),
    "TemporalFamilyDesign": (
        "temporal_families", "TemporalFamilyDesign"),
    "TemporalFeatureProvenance": (
        "temporal_families", "TemporalFeatureProvenance"),
    "TemporalLeakageError": (
        "temporal_families", "TemporalLeakageError"),
    "build_temporal_design": (
        "temporal_families", "build_temporal_design"),
    "default_temporal_specs": (
        "temporal_families", "default_temporal_specs"),
    "temporal_candidates": ("temporal_families", "candidates"),
    "extended_temporal_candidates": (
        "temporal_families", "extended_candidates"),
    "temporal_neighbours": ("temporal_families", "temporal_neighbours"),
    "TemporalModelHistory": (
        "temporal_families", "TemporalModelHistory"),
    "TemporalFittedModel": (
        "temporal_families", "TemporalFittedModel"),
    "TemporalSearchResult": (
        "temporal_families", "TemporalSearchResult"),
    "fit_temporal_model": ("temporal_families", "fit_temporal_model"),
    "fit_temporal_search": ("temporal_families", "fit_temporal_search"),
    "export_segment_bin_predictions": (
        "temporal_families", "export_segment_bin_predictions"),
    "compare_temporal_forecast_surfaces": (
        "temporal_families", "compare_temporal_forecast_surfaces"),
    "compare_temporal_model_surfaces": (
        "temporal_families", "compare_temporal_model_surfaces"),
    "validate_temporal_features": (
        "temporal_families", "validate_temporal_features"),
    # Pavement structure -> Approximate Bayesian Computation (ABC)
    "export_pavement_bayes": ("pavement_bayes", "export_search_result"),
    "export_pavement_structure": ("pavement_bayes", "export_structure"),
    "run_pavement_abc": ("pavement_bayes", "run_abc"),
    "compare_pavement_coefficients": ("pavement_bayes", "compare_coefficients"),
    "compare_pavement_outcomes": ("pavement_bayes", "compare_outcomes"),
    "make_pavement_bayes_report": ("pavement_bayes", "make_bayes_report"),
    # Sparse risk surfaces
    "RiskPredictor": ("sparse", "RiskPredictor"),
    "RiskPanel": ("sparse", "RiskPanel"),
    "PanelGeometry": ("sparse", "PanelGeometry"),
    "FeatureContract": ("sparse", "FeatureContract"),
    "SparseBayesianRegressor": ("sparse", "SparseBayesianRegressor"),
    "SparseSolver": ("sparse", "SparseSolver"),
    "quick_sparsity_path": ("sparse", "quick_sparsity_path"),
    "VariantRunner": ("sparse", "VariantRunner"),
    "Variant": ("sparse", "Variant"),
    "VariantOutput": ("sparse", "VariantOutput"),
    "BootstrapEnsemble": ("sparse", "BootstrapEnsemble"),
    "SparseVariantFactory": ("sparse", "SparseVariantFactory"),
    "PanelVariantFactory": ("sparse", "PanelVariantFactory"),
    "run_variants": ("sparse", "run_variants"),
    "build_fixture_dataframe": ("sparse", "build_fixture_dataframe"),
}

_LEGACY_EXPORTS = {
    "DataProcessor": (
        "data_split_helper",
        "DataProcessor",
        "DataProcessor is deprecated; use ExperimentBuilder and JAX evaluators instead.",
    ),
    "ObjectiveFunction": (
        "solution",
        "ObjectiveFunction",
        "ObjectiveFunction is deprecated; use ExperimentBuilder and run_search().",
    ),
    "differential_evolution": (
        "metaheuristics",
        "differential_evolution",
        "Legacy metaheuristics are deprecated; use ExperimentBuilder.run(..., algo='de').",
    ),
    "harmony_search": (
        "metaheuristics",
        "harmony_search",
        "Legacy metaheuristics are deprecated; use ExperimentBuilder.run(..., algo='hs').",
    ),
    "simulated_annealing": (
        "metaheuristics",
        "simulated_annealing",
        "Legacy metaheuristics are deprecated; use ExperimentBuilder.run(..., algo='sa').",
    ),
    "sparse_ea_agds": (
        "metaheuristics",
        "sparse_ea_agds",
        "Legacy metaheuristics are deprecated; use ExperimentBuilder.run(..., algo='agds').",
    ),
}


def __getattr__(name):
    target = _EXPORTS.get(name)
    if target is None:
        target = _LEGACY_EXPORTS.get(name)
        if target is not None:
            warnings.warn(target[2], DeprecationWarning, stacklevel=2)
            module_name, attr_name, _ = target
            try:
                module = import_module(f".{module_name}", __name__)
            except ImportError:
                module = import_module(module_name)

            value = getattr(module, attr_name)
            globals()[name] = value
            return value

    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = target
    try:
        module = import_module(f".{module_name}", __name__)
    except ImportError:
        module = import_module(module_name)

    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
