"""Configuration only for a future hierarchical CMF estimator.

This is the planned estimator's configuration.  The current H0-H4 ladder uses
``cmf_hierarchy.HierarchySpec``; there is no adapter between the two.  The API
is experimental: no fitter accepts this spec.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Literal

from .cmf_exposure import AADT_BASES


@dataclass(frozen=True)
class HierarchicalCMFSpec:
    """Declare a hierarchical CMF structure without fitting a model.

    ``baseline_aadt`` controls the baseline log-AADT term independently of
    ``aadt_interaction``, the treatment-by-log-AADT term. ``offset_col``
    names a separate, already log-scaled offset.
    """

    treatment_col: str
    aadt_col: str
    exposure_basis: str
    reference_aadt: float
    group_col: str | None = None
    site_col: str | None = None
    offset_col: str | None = None
    baseline_aadt: Literal["estimated", "offset", "none"] = "estimated"
    baseline_covariates: tuple[str, ...] = ()
    treatment_covariates: tuple[str, ...] = ()
    aadt_interaction: bool = False
    group_random_intercept: bool = False
    group_random_treatment: bool = False
    site_random_treatment: bool = False
    correlated_group_effects: bool = False
    group_random_aadt_slope: bool = False

    def __post_init__(self) -> None:
        self._validate_columns()
        self._validate_structure()

    def _validate_columns(self) -> None:
        columns = {
            "treatment_col": self.treatment_col,
            "aadt_col": self.aadt_col,
            "group_col": self.group_col,
            "site_col": self.site_col,
            "offset_col": self.offset_col,
        }
        for name, value in columns.items():
            if value is None and name in ("group_col", "site_col", "offset_col"):
                continue
            if (not isinstance(value, str) or not value.strip()
                    or value != value.strip()):
                raise ValueError(
                    f"{name} must be a nonempty column name without "
                    "surrounding spaces")
        present = [value for value in columns.values() if value is not None]
        if len(present) != len(set(present)):
            raise ValueError("treatment, AADT, group, site and offset columns must be distinct")

        for name in ("baseline_covariates", "treatment_covariates"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)):
                raise ValueError(f"{name} must be a sequence of column names")
            values = tuple(values)
            if any(not isinstance(value, str) or not value.strip()
                   or value != value.strip() for value in values):
                raise ValueError(
                    f"{name} must contain column names without surrounding "
                    "spaces")
            if len(values) != len(set(values)) or set(values).intersection(present):
                raise ValueError(f"{name} must be distinct from reserved columns and itself")
            object.__setattr__(self, name, values)

    def _validate_structure(self) -> None:
        if self.exposure_basis not in AADT_BASES:
            raise ValueError(f"exposure_basis must be one of {AADT_BASES}")
        if (isinstance(self.reference_aadt, bool)
                or not isinstance(self.reference_aadt, Real)
                or not isfinite(self.reference_aadt)
                or self.reference_aadt <= 0):
            raise ValueError("reference_aadt must be finite and positive")
        if self.baseline_aadt not in ("estimated", "offset", "none"):
            raise ValueError("baseline_aadt must be 'estimated', 'offset', or 'none'")
        for name in (
            "aadt_interaction", "group_random_intercept", "group_random_treatment",
            "site_random_treatment", "correlated_group_effects", "group_random_aadt_slope",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        if self.correlated_group_effects and not (
            self.group_random_intercept and self.group_random_treatment
        ):
            raise ValueError("correlated group effects require group intercept and treatment effects")
        if self.site_random_treatment and self.site_col is None:
            raise ValueError("site effects require site_col")
        if (self.group_random_intercept or self.group_random_treatment
                or self.group_random_aadt_slope) and self.group_col is None:
            raise ValueError("group effects require group_col")
        if self.group_random_aadt_slope and not self.aadt_interaction:
            raise ValueError("group random AADT slope requires aadt_interaction")


@dataclass(frozen=True)
class LegacyCMFCapability:
    """Structural overlap with a legacy ladder rung, not a fit conversion."""

    legacy_structure: str
    schema_features: tuple[str, ...]
    limitations: str


LEGACY_CMF_CAPABILITIES = MappingProxyType({
    "H0": LegacyCMFCapability(
        "Fixed constant CMF with estimated baseline log-AADT.",
        ("baseline_aadt=estimated", "aadt_interaction=False"),
        "H0 uses an unstandardised fixed NB2 fit and a data-derived reference AADT.",
    ),
    "H1": LegacyCMFCapability(
        "Fixed treatment-by-log-AADT CM-function with estimated baseline log-AADT.",
        ("baseline_aadt=estimated", "aadt_interaction=True"),
        "H1 uses an unstandardised fixed NB2 fit and a data-derived reference AADT.",
    ),
    "H2": LegacyCMFCapability(
        "Site-level random treatment coefficient.",
        ("site_random_treatment=True",),
        "Structural overlap only: the legacy MSL fit uses its own ID and standardisation.",
    ),
    "H3": LegacyCMFCapability(
        "Group-level random treatment coefficient.",
        ("group_random_treatment=True",),
        "Structural overlap only: the legacy MSL fit uses its own grouping and standardisation.",
    ),
    "H4": LegacyCMFCapability(
        "Level-1 treatment, level-2 context, cross-level product and site random intercept.",
        (),
        "Unsupported: site random intercept and general cross-level products are not in this schema; "
        "H4 does not have a group random treatment effect.",
    ),
})
