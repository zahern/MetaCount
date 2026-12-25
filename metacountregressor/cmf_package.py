from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import re
from typing import Any, Optional, TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from experiment_package import ExperimentBuilder


@dataclass
class CMFSearchResult:
    selected_baseline: list[str]
    selected_local: list[str]
    rand_baseline: list[bool]
    rand_local: list[bool]
    use_halton: bool
    model: str
    fitness: float


def _validate_cmf_offset(df: pd.DataFrame, aadt_col: str,
                         offset_col: Optional[str]) -> None:
    """Raise if an offset already contains AADT.

    Models that estimate a log(AADT) term already include traffic volume.  If
    the offset is log(AADT) or log(total exposure) with AADT inside it, AADT
    enters the linear predictor twice.  Detect the common column forms and
    raise.
    """
    if offset_col is None or offset_col not in df.columns:
        return
    aadt = pd.to_numeric(df[aadt_col], errors="coerce").to_numpy(dtype=float)
    off = pd.to_numeric(df[offset_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(aadt) & (aadt > 0) & np.isfinite(off)
    if not np.any(valid):
        return
    aadt = aadt[valid]
    off = off[valid]
    log_aadt = np.log(aadt)
    candidates = [("log(AADT)", log_aadt)]
    if "LENGTH" in df.columns:
        length = pd.to_numeric(
            df["LENGTH"], errors="coerce"
        ).to_numpy(dtype=float)[valid]
        if (np.isfinite(length) & (length > 0)).all():
            candidates.append(("log(AADT * LENGTH)", log_aadt + np.log(length)))
            candidates.append((
                "log(AADT * LENGTH * 365 / 1e8)",
                np.log(aadt * length * 365.0 / 1e8),
            ))
            candidates.append(("log(AADT) / LENGTH", log_aadt / length))
    if "EXPOSE" in df.columns:
        expose = pd.to_numeric(
            df["EXPOSE"], errors="coerce"
        ).to_numpy(dtype=float)[valid]
        if (np.isfinite(expose) & (expose > 0)).all():
            candidates.append(("log(EXPOSE)", np.log(expose)))
    for label, candidate in candidates:
        if np.ptp(off) <= 1e-12 and np.ptp(candidate) <= 1e-12:
            continue
        if np.allclose(off, candidate, rtol=1e-7, atol=1e-7):
            raise ValueError(
                f"offset_col={offset_col!r} matches {label}. This model "
                f"already estimates log({aadt_col!r}) as a predictor, so AADT "
                "would be counted twice. Use a log-length offset (for "
                "example np.log(df['LENGTH'])) or offset_col=None."
            )


def _manual_spec_terms(value) -> list[str]:
    """Flatten term lists in a manual specification."""
    if isinstance(value, dict):
        return [term for item in value.values() for term in _manual_spec_terms(item)]
    if isinstance(value, (list, tuple, set)):
        return [term for item in value for term in _manual_spec_terms(item)]
    if isinstance(value, str):
        return [value]
    return []


def _validate_manual_spec_offset(df: pd.DataFrame, manual_spec: dict,
                                 offset_col: Optional[str]) -> None:
    """Reject an AADT-containing offset when a manual spec estimates log(AADT)."""
    if offset_col is None or offset_col not in df.columns:
        return
    fields = ("fixed_terms", "rdm_terms", "rdm_cor_terms", "grouped_terms",
              "hetro_in_means", "hetro_in_variances", "class_fixed",
              "class_rdm_ind", "class_rdm_cor")
    terms = _manual_spec_terms({key: manual_spec.get(key) for key in fields})
    if not any("log_aadt" in term.lower() or "logaadt" in term.lower()
               for term in terms):
        return
    aadt_col = next((col for col in df.columns
                     if str(col).lower() == "aadt"), None)
    if aadt_col is not None:
        _validate_cmf_offset(df, aadt_col, offset_col)


class CMFExperimentBuilder:
    """
    Thin package-friendly wrapper around the GA CMF search code.

    It keeps the original AADT-specific CMF search available while also
    providing a bridge back into the general ExperimentBuilder API for
    latent-class and broader mixed-model searches.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        y_col: str,
        aadt_col: str,
        baseline_vars: list[str],
        local_vars: list[str],
    ):
        self.df = df.copy()
        self.y_col = y_col
        self.aadt_col = aadt_col
        self.baseline_vars = list(baseline_vars)
        self.local_vars = list(local_vars)
        self._validate_columns()

    def _validate_columns(self) -> None:
        required = {self.y_col, self.aadt_col, *self.baseline_vars, *self.local_vars}
        missing = [column for column in required if column not in self.df.columns]
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"Missing required CMF columns: {missing_text}")

    @staticmethod
    def _cmf_api():
        try:
            from .GA_CMF_AADT_JAX import (
                build_summary_table,
                compute_se,
                fit_final_model,
                print_cmf_results,
                print_summary_table,
                run_ga,
            )
        except ImportError:
            from GA_CMF_AADT_JAX import (
                build_summary_table,
                compute_se,
                fit_final_model,
                print_cmf_results,
                print_summary_table,
                run_ga,
            )

        return {
            "build_summary_table": build_summary_table,
            "compute_se": compute_se,
            "fit_final_model": fit_final_model,
            "print_cmf_results": print_cmf_results,
            "print_summary_table": print_summary_table,
            "run_ga": run_ga,
        }

    def run_search(self, R: int = 200, corr_threshold: float = 0.8) -> CMFSearchResult:
        api = self._cmf_api()
        result = api["run_ga"](
            self.df,
            self.baseline_vars,
            self.local_vars,
            R=R,
            corr_threshold=corr_threshold,
        )
        return CMFSearchResult(*result)

    def build_bayesian_model(
        self,
        search_result: CMFSearchResult,
        *,
        id_col: Optional[str] = None,
        offset_col: Optional[str] = None,
        group_id_col: Optional[str] = None,
        priors: Optional[dict[str, float]] = None,
        initvals: Optional[dict[str, Any]] = None,
    ):
        """Compile a legacy CMF result into an optional PyMC model."""
        _validate_cmf_offset(self.df, self.aadt_col, offset_col)
        try:
            from .bayesian_model import build_bayesian_model
        except ImportError:
            from bayesian_model import build_bayesian_model
        return build_bayesian_model(
            search_result,
            builder=self,
            id_col=id_col,
            y_col=self.y_col,
            offset_col=offset_col,
            group_id_col=group_id_col,
            family="cmf",
            priors=priors,
            initvals=initvals,
        )

    def fit_best_model(
        self,
        search_result: CMFSearchResult,
        final_R: int = 500,
    ) -> dict[str, Any]:
        api = self._cmf_api()
        fit_result = api["fit_final_model"](
            self.df,
            search_result.selected_baseline,
            search_result.selected_local,
            search_result.rand_baseline,
            search_result.rand_local,
            model=search_result.model,
            use_halton=search_result.use_halton,
            R=final_R,
        )

        result, y_jax, AADT_jax, baseline_jax, locals_jax, draws, std_info, offset_jax = fit_result
        se, cov = api["compute_se"](
            result,
            y_jax,
            AADT_jax,
            baseline_jax,
            locals_jax,
            search_result.rand_baseline,
            search_result.rand_local,
            draws,
            R=final_R,
            model=search_result.model,
            offset=offset_jax,
        )
        summary = api["build_summary_table"](
            result,
            search_result.selected_baseline,
            search_result.selected_local,
            search_result.rand_baseline,
            search_result.rand_local,
            search_result.model,
            se,
        )

        return {
            "result": result,
            "summary": summary,
            "standard_errors": se,
            "covariance": cov,
        }

    def print_report(
        self,
        search_result: CMFSearchResult,
        fit_result: dict[str, Any],
    ) -> None:
        api = self._cmf_api()
        api["print_summary_table"](fit_result["summary"])
        api["print_cmf_results"](
            fit_result["result"],
            search_result.selected_baseline,
            search_result.selected_local,
            search_result.rand_baseline,
            search_result.rand_local,
            self.df[self.aadt_col].mean(),
            model=search_result.model,
        )

    def print_cmf_interpretation(
        self,
        fit_result: dict[str, Any],
        model_label: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Print CMF (Crash Modification Factor) interpretations for fitted CMF model.

        Converts fitted regression coefficients into intuitive CMF values and 
        percent-change interpretations using the standard HSM formula:
        
        CMF(a → b) = exp(β · (b - a))
        Percent Change = 100 × (exp(β · (b - a)) - 1)

        Parameters
        ----------
        fit_result
            Dictionary returned by fit_best_model() containing fitted parameters
            and summary statistics.

        Returns
        -------
        pd.DataFrame
            CMF interpretation table with columns:
            - Parameter: Variable name
            - Coefficient: Fitted β value
            - CMF(+1): exp(β) for one-unit increase
            - Percent Change: 100 × (exp(β) - 1)
            - Interpretation: Plain-language explanation

        Example
        -------
        cmf_table = builder.print_cmf_interpretation(fit_result)
        print(cmf_table)
        """
        import math

        summary_df = fit_result.get("summary")
        aadt_median = self.df[self.aadt_col].median()

        cmf_rows = []

        # Manual Poisson/NB fits return a metrics dictionary rather than the
        # legacy CMF summary table. Extract their fixed coefficients directly
        # from the fitted parameter index so both estimation paths share the
        # same interpretation output.
        if not (summary_df is not None and hasattr(summary_df, "iterrows")):
            spec = fit_result.get("spec")
            result = fit_result.get("result")
            param_index = fit_result.get("param_index", {})
            params = np.asarray(getattr(result, "params", []), dtype=float)
            if spec is not None and result is not None and spec.latent_classes == 1:
                try:
                    from .experiment_package import _natural_fixed_effects
                except ImportError:
                    from experiment_package import _natural_fixed_effects
                summary_df = pd.DataFrame({
                    "Parameter": list(spec.fixed_names),
                    "Estimate": _natural_fixed_effects(
                        params, spec, param_index, fit_result.get("data")),
                })

        # summary_df is the DataFrame produced by build_summary_table(): columns
        # Parameter/Estimate/Std.Err/z/p-value, with parameter names of the form
        # alpha0, alpha[VAR], sigma_alpha[VAR], beta0, beta[VAR], sigma_beta[VAR]
        # (see GA_CMF_AADT_JAX._param_labels). Intercepts and heterogeneity-sigma
        # rows aren't per-variable CMFs, so they're skipped here.
        if summary_df is not None and hasattr(summary_df, "iterrows"):
            for _, row in summary_df.iterrows():
                param_name = str(row["Parameter"])
                coef_value = float(row["Estimate"])
                if not np.isfinite(coef_value):
                    continue
                if param_name.startswith("sigma_") or param_name in ("alpha0", "beta0", "log_theta"):
                    continue

                baseline_match = re.fullmatch(r"alpha\[(.+)\]", param_name)
                local_match = re.fullmatch(r"beta\[(.+)\]", param_name)

                if baseline_match is None and local_match is None:
                    if param_name in self.baseline_vars:
                        baseline_match = re.fullmatch(r"(.+)", param_name)
                    elif param_name.startswith("__cmf_local__"):
                        local_match = re.fullmatch(
                            r"__cmf_local__(.+)", param_name
                        )
                        if local_match:
                            token = local_match.group(1)
                            for local_var in self.local_vars:
                                if self._safe_token(local_var) == token:
                                    local_match = re.fullmatch(
                                        r"(.+)", local_var
                                    )
                                    break

                if baseline_match:
                    var_name = baseline_match.group(1)
                    try:
                        cmf_one_unit = math.exp(coef_value)
                        percent_change = 100.0 * (cmf_one_unit - 1.0)

                        if percent_change < 0:
                            interpretation = f"{var_name} +1 → {percent_change:.2f}% crashes"
                        elif percent_change > 0:
                            interpretation = f"{var_name} +1 → +{percent_change:.2f}% crashes"
                        else:
                            interpretation = f"{var_name} +1 → No change"

                        cmf_rows.append({
                            "Parameter": var_name,
                            "Component": "Baseline (Inherent Risk)",
                            "Coefficient": coef_value,
                            "CMF(+1)": cmf_one_unit,
                            "Percent Change": percent_change,
                            "Interpretation": interpretation,
                        })
                    except (ValueError, OverflowError):
                        pass
                elif local_match:
                    var_name = local_match.group(1)
                    try:
                        # For AADT-dependent terms, compute effect at median AADT
                        if aadt_median and aadt_median > 0:
                            cmf_at_median = math.exp(coef_value * math.log(aadt_median))
                            percent_change = 100.0 * (cmf_at_median - 1.0)
                            interpretation = (f"{var_name} +1 → Reduces AADT elasticity; "
                                            f"at median AADT ({aadt_median:,.0f}): {percent_change:.2f}% crashes")
                        else:
                            percent_change = 100.0 * (math.exp(coef_value) - 1.0)
                            interpretation = f"{var_name} +1 → {percent_change:+.2f}% (AADT-dependent)"

                        cmf_rows.append({
                            "Parameter": var_name,
                            "Component": "AADT Response (Traffic Sensitivity)",
                            "Coefficient": coef_value,
                            "CMF(+1)": math.exp(coef_value),
                            "Percent Change": percent_change,
                            "Interpretation": interpretation,
                        })
                    except (ValueError, OverflowError):
                        pass

        cmf_df = pd.DataFrame(cmf_rows)
        
        print("\n" + "=" * 110)
        model_suffix = f" ({model_label.upper()})" if model_label else ""
        print(f"  CMF INTERPRETATION  —  HIERARCHICAL CMF MODEL{model_suffix}")
        print("=" * 110 + "\n")
        
        if len(cmf_df) > 0:
            # Print baseline block
            baseline_rows = cmf_df[cmf_df["Component"] == "Baseline (Inherent Risk)"]
            if len(baseline_rows) > 0:
                print("  BASELINE BLOCK (Inherent Crash Risk Factors):")
                print("  " + "─" * 106)
                for _, row in baseline_rows.iterrows():
                    print(f"  {row['Parameter']:25s} β = {row['Coefficient']:+.6f}")
                    print(f"    CMF(+1 unit)     : {row['CMF(+1)']:.4f}")
                    print(f"    Effect (+1 unit) : {row['Percent Change']:+.2f}%")
                    print(f"    ➜ {row['Interpretation']}")
                    print()
            
            # Print AADT-response block
            aadt_rows = cmf_df[cmf_df["Component"] == "AADT Response (Traffic Sensitivity)"]
            if len(aadt_rows) > 0:
                print("  AADT-RESPONSE BLOCK (Traffic-Dependent Factors):")
                print("  " + "─" * 106)
                for _, row in aadt_rows.iterrows():
                    print(f"  {row['Parameter']:25s} β = {row['Coefficient']:+.6f}")
                    print(f"    Elasticity effect: {row['CMF(+1)']:.4f}")
                    print(f"    Effect at {aadt_median:,.0f} AADT: {row['Percent Change']:+.2f}%")
                    print(f"    ➜ {row['Interpretation']}")
                    print()
        else:
            print("  (No coefficients found in summary)")
            print()
        
        print("=" * 110)
        print("  CMF INTERPRETATION GUIDE:")
        print("  ─────────────────────────────────────────────────────────────────────────────────────────────────────")
        print("  Baseline Block:")
        print("    • Shows which features directly affect inherent crash risk")
        print("    • CMF < 1.0 (negative percent change) → Safer design/context (fewer crashes)")
        print("    • CMF > 1.0 (positive percent change) → Riskier design/context (more crashes)")
        print()
        print("  AADT-Response Block:")
        print("    • Shows how crash-volume elasticity changes with each feature")
        print("    • Negative coefficient → Reduces how sensitive crashes are to traffic volume")
        print("    • Effects are AADT-dependent and computed at median traffic")
        print("=" * 110 + "\n")
        
        return cmf_df

    def to_experiment_builder(
        self,
        id_col: str,
        offset_col: Optional[str] = None,
        group_id_col: Optional[str] = None,
    ) -> "ExperimentBuilder":
        _validate_cmf_offset(self.df, self.aadt_col, offset_col)
        try:
            from .experiment_package import ExperimentBuilder
        except ImportError:
            from experiment_package import ExperimentBuilder

        return ExperimentBuilder(
            df=self.df,
            id_col=id_col,
            y_col=self.y_col,
            offset_col=offset_col,
            group_id_col=group_id_col,
        )

    def build_latent_class_evaluator(
        self,
        id_col: str,
        offset_col: Optional[str] = None,
        group_id_col: Optional[str] = None,
        mode: str = "single",
        max_latent_classes: int = 2,
        R: int = 200,
        default_roles: Optional[list[int]] = None,
        membership_override: Optional[dict[str, list[int]]] = None,
        fixed_override: Optional[dict[str, list[int]]] = None,
        exclude: Optional[list[str]] = None,
    ):
        try:
            from .experiment_package import ExperimentBuilder
        except ImportError:
            from experiment_package import ExperimentBuilder

        builder = self.to_experiment_builder(
            id_col=id_col,
            offset_col=offset_col,
            group_id_col=group_id_col,
        )
        variables = [*self.baseline_vars, self.aadt_col, *self.local_vars]
        deduped_variables = list(dict.fromkeys(variables))
        evaluator = builder.build_evaluator(
            variables=deduped_variables,
            fixed_override=fixed_override,
            membership_override=membership_override,
            exclude=exclude,
            mode=mode,
            max_latent_classes=max_latent_classes,
            R=R,
            default_roles=default_roles,
        )
        return builder, evaluator

    @staticmethod
    def _safe_token(name: str) -> str:
        return re.sub(r"[^0-9A-Za-z_]+", "_", name).strip("_") or "var"

    def _cmf_term_map(self) -> dict[str, str]:
        term_map: dict[str, str] = {self.aadt_col: "__cmf_log_aadt"}
        for var in self.local_vars:
            term_map[var] = f"__cmf_local__{self._safe_token(var)}"
        return term_map

    def build_jax_count_evaluator(
        self,
        id_col: str,
        offset_col: Optional[str] = None,
        group_id_col: Optional[str] = None,
        variables: Optional[list[str]] = None,
        fixed_override: Optional[dict[str, list[int]]] = None,
        membership_override: Optional[dict[str, list[int]]] = None,
        exclude: Optional[list[str]] = None,
        mode: str = "single",
        max_latent_classes: int = 1,
        R: int = 200,
        default_roles: Optional[list[int]] = None,
        force_aadt_term: bool = True,
        constraints=None,
    ):
        try:
            from .experiment_package import ExperimentBuilder
        except ImportError:
            from experiment_package import ExperimentBuilder

        # Merge ModelConstraints (if supplied); explicit overrides win
        if constraints is not None:
            _ckw = constraints.to_evaluator_kwargs()
            fixed_override = {
                **_ckw.get("fixed_override", {}),
                **(fixed_override or {}),
            }
            membership_override = {
                **_ckw.get("membership_override", {}),
                **(membership_override or {}),
            }
            _c_ex = _ckw.get("exclude", [])
            exclude = list(dict.fromkeys(list(_c_ex) + list(exclude or [])))
        dist_override = (_ckw.get("dist_override", {})
                         if constraints is not None else {})

        if (self.df[self.aadt_col] <= 0).any():
            raise ValueError(
                f"CMF search requires strictly positive values in aadt_col='{self.aadt_col}'."
            )
        _validate_cmf_offset(self.df, self.aadt_col, offset_col)

        df = self.df.copy()
        term_map = self._cmf_term_map()
        log_aadt_col = term_map[self.aadt_col]
        df[log_aadt_col] = np.log(df[self.aadt_col].astype(float))

        interaction_cols: list[str] = []
        for var in self.local_vars:
            interaction_col = term_map[var]
            df[interaction_col] = df[var].astype(float) * df[log_aadt_col]
            interaction_cols.append(interaction_col)

        auxiliary_vars = []
        for var in variables or []:
            mapped = term_map.get(var, var)
            if mapped not in auxiliary_vars:
                auxiliary_vars.append(mapped)

        search_vars = list(dict.fromkeys([
            *self.baseline_vars,
            log_aadt_col,
            *interaction_cols,
            *auxiliary_vars,
        ]))

        translated_fixed: dict[str, list[int]] = {}
        for mapping in (fixed_override or {}).items():
            key, allowed = mapping
            translated_fixed[term_map.get(key, key)] = allowed

        translated_membership: dict[str, list[int]] = {}
        for mapping in (membership_override or {}).items():
            key, allowed = mapping
            translated_membership[term_map.get(key, key)] = allowed

        translated_exclude = [term_map.get(name, name) for name in (exclude or [])]

        if force_aadt_term:
            translated_fixed.setdefault(log_aadt_col, [1])
            translated_exclude = [name for name in translated_exclude if name != log_aadt_col]

        if default_roles is None:
            default_roles = [0, 1, 2, 3, 5, 6]
            if group_id_col is not None:
                default_roles.append(4)
            if max_latent_classes > 1:
                default_roles.extend([7, 8])

        translated_dists = {term_map.get(name, name): dists
                            for name, dists in dist_override.items()}

        builder = ExperimentBuilder(
            df=df,
            id_col=id_col,
            y_col=self.y_col,
            offset_col=offset_col,
            group_id_col=group_id_col,
        )
        evaluator = builder.build_count_evaluator(
            dist_override=translated_dists,
            variables=search_vars,
            fixed_override=translated_fixed,
            membership_override=translated_membership,
            exclude=translated_exclude,
            mode=mode,
            max_latent_classes=max_latent_classes,
            R=R,
            default_roles=default_roles,
        )

        metadata = {
            "family": "cmf",
            "driver": "jax_count",
            "aadt_col": self.aadt_col,
            "log_aadt_col": log_aadt_col,
            "baseline_vars": list(self.baseline_vars),
            "local_vars": list(self.local_vars),
            "interaction_cols": interaction_cols,
            "term_map": term_map,
            "search_vars": search_vars,
        }
        setattr(evaluator, "cmf_metadata", metadata)
        return builder, evaluator, metadata

    def make_manual_cmf_spec(
        self,
        baseline_fixed: Optional[list[str]] = None,
        baseline_random: Optional[list[str]] = None,
        baseline_correlated: Optional[list[str]] = None,
        local_fixed: Optional[list[str]] = None,
        local_random: Optional[list[str]] = None,
        local_correlated: Optional[list[str]] = None,
        grouped_terms: Optional[list[str]] = None,
        hetro_in_means: Optional[list[str]] = None,
        hetro_in_variances: Optional[list[str]] = None,
        zi_terms: Optional[list[str]] = None,
        membership_terms: Optional[list[str]] = None,
        dispersion: int = 0,
        latent_classes: int = 1,
    ) -> dict[str, Any]:
        term_map = self._cmf_term_map()
        fixed_terms = list(baseline_fixed or [])
        fixed_terms.append(term_map[self.aadt_col])
        fixed_terms.extend(term_map[var] for var in (local_fixed or []))

        def _with_dist(var: str, default: str = "normal") -> str:
            """Attach distribution suffix if not already present."""
            return var if ":" in var else f"{var}:{default}"

        rdm_terms = [_with_dist(var) for var in (baseline_random or [])]
        rdm_terms.extend(_with_dist(term_map.get(var, var)) for var in (local_random or []))

        rdm_cor_terms = [_with_dist(var) for var in (baseline_correlated or [])]
        rdm_cor_terms.extend(_with_dist(term_map.get(var, var)) for var in (local_correlated or []))

        return {
            "fixed_terms": list(dict.fromkeys(fixed_terms)),
            "rdm_terms": rdm_terms,
            "rdm_cor_terms": rdm_cor_terms,
            "grouped_terms": grouped_terms or [],
            "hetro_in_means": hetro_in_means or [],
            "hetro_in_variances": hetro_in_variances or [],
            "zi_terms": zi_terms or [],
            "membership_terms": membership_terms or [],
            "dispersion": int(dispersion),
            "latent_classes": int(latent_classes),
        }

    def make_manual_cmf_spec_unified(
        self,
        baseline_fixed: Optional[list[str]] = None,
        baseline_random: Optional[list[str]] = None,
        baseline_correlated: Optional[list[str]] = None,
        local_fixed: Optional[list[str]] = None,
        local_random: Optional[list[str]] = None,
        local_correlated: Optional[list[str]] = None,
        grouped_terms: Optional[list[str]] = None,
        heterogeneity: Optional[dict[str, list[str]]] = None,
        zi_terms: Optional[list[str]] = None,
        membership_terms: Optional[list[str]] = None,
        dispersion: int = 0,
        latent_classes: int = 1,
    ) -> dict[str, Any]:
        """
        Unified heterogeneity specification.
        
        Parameters
        ----------
        heterogeneity : dict with keys 'means' and/or 'variances'
            heterogeneity = {
                'means': ['z1', 'z2'],           # variables affecting random param MEANS
                'variances': ['z2', 'z3'],       # variables affecting random param VARIANCES
                # Can also use 'both' for variables affecting both:
                'both': ['z4']                   # affects both means and variances
            }
        """
        hetro_in_means = []
        hetro_in_variances = []
        
        if heterogeneity:
            if 'means' in heterogeneity:
                hetro_in_means.extend(heterogeneity['means'])
            if 'variances' in heterogeneity:
                hetro_in_variances.extend(heterogeneity['variances'])
            if 'both' in heterogeneity:
                hetro_in_means.extend(heterogeneity['both'])
                hetro_in_variances.extend(heterogeneity['both'])
        
        return self.make_manual_cmf_spec(
            baseline_fixed=baseline_fixed,
            baseline_random=baseline_random,
            baseline_correlated=baseline_correlated,
            local_fixed=local_fixed,
            local_random=local_random,
            local_correlated=local_correlated,
            grouped_terms=grouped_terms,
            hetro_in_means=hetro_in_means,
            hetro_in_variances=hetro_in_variances,
            zi_terms=zi_terms,
            membership_terms=membership_terms,
            dispersion=dispersion,
            latent_classes=latent_classes,
        )

    def fit_manual_cmf_model(
        self,
        id_col: str,
        manual_spec: dict[str, Any],
        offset_col: Optional[str] = None,
        group_id_col: Optional[str] = None,
        model: str = "poisson",
        R: int = 200,
        lower_level_param_bounds: tuple[float, float] = (-1.0, 1.0),
    ) -> dict[str, Any]:
        """Fit a manual CMF spec; grouped terms use ``group_id_col``."""
        try:
            from .experiment_package import ExperimentBuilder
        except ImportError:
            from experiment_package import ExperimentBuilder

        _validate_cmf_offset(self.df, self.aadt_col, offset_col)
        df = self.df.copy()
        term_map = self._cmf_term_map()
        log_aadt_col = term_map[self.aadt_col]
        if log_aadt_col not in df.columns:
            df[log_aadt_col] = np.log(df[self.aadt_col].astype(float))
        for var in self.local_vars:
            interaction_col = term_map[var]
            if interaction_col not in df.columns:
                df[interaction_col] = df[var].astype(float) * df[log_aadt_col]

        manual_builder = ExperimentBuilder(
            df=df,
            id_col=id_col,
            y_col=self.y_col,
            offset_col=offset_col,
            group_id_col=group_id_col,
        )
        return manual_builder.fit_manual_model(
            manual_spec=manual_spec,
            model=model,
            R=R,
            lower_level_param_bounds=lower_level_param_bounds,
        )
