"""Truthful capability declarations for the spatial-temporal estimators.

The immutable specification layer answers *what features are requested*.  This
module records *what each production adapter actually implements*.  Capability
tokens are validated before compilation or fitting; an adapter never claims a
family, coefficient structure or inference feature merely because a class or
configuration field exists.

The base tokens are the PR-A tokens from :mod:`.specification`.  Extended
tokens describe segment-varying discovery, penalised segment deviations,
inference and prediction.  Random temporal coefficients, true partial pooling
and stochastic AR1/CAR likelihoods are deliberately absent from every current
adapter and therefore rejected explicitly.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping

from .specification import (
    DEPENDENCE_AR1,
    DEPENDENCE_CAR,
    EVENT_COVARIATES,
    EVENT_RELATIVE_TIME,
    EVENT_WINDOWS,
    IDENTITY_EXPOSURE,
    IDENTITY_OFFSET,
    INTERACTIONS,
    LOG_EXPOSURE,
    PR_A_CAPABILITIES,
    SPATIAL_FIXED_EFFECTS,
    TEMPORAL_CYCLIC,
    TEMPORAL_HARMONICS,
    TEMPORAL_PIECEWISE,
    TEMPORAL_POLYNOMIAL,
    TEMPORAL_SPLINES,
    TEMPORAL_TREND,
    EstimatorCapabilities,
    SpatialTemporalSpec,
    SpecificationError,
    UnsupportedCapabilityError,
)

__all__ = [
    "CAPABILITY_MATRIX",
    "ESTIMATOR_CAPABILITIES",
    "EXTENDED_CAPABILITY_DESCRIPTIONS",
    "SEGMENT_FIXED_EFFECTS",
    "SEGMENT_VARYING_TEMPORAL",
    "SEGMENT_SPARSE_REGULARIZATION",
    "RANDOM_TEMPORAL_COEFFICIENTS",
    "PARTIAL_POOLING",
    "TEMPORAL_INFERENCE",
    "GROUPED_SIGNIFICANCE_PENALTIES",
    "OUT_OF_SAMPLE_PREDICTION",
    "SEGMENT_TIME_PREDICTION",
    "SUPPORTED_FAMILIES",
    "estimator_capabilities",
    "required_capabilities_for_spec",
    "validate_capabilities_for_family",
    "capability_matrix",
]

SEGMENT_FIXED_EFFECTS = "segment_fixed_effects"
SEGMENT_VARYING_TEMPORAL = "segment_varying_temporal"
SEGMENT_SPARSE_REGULARIZATION = "segment_sparse_regularization"
RANDOM_TEMPORAL_COEFFICIENTS = "random_temporal_coefficients"
PARTIAL_POOLING = "partial_pooling"
TEMPORAL_INFERENCE = "temporal_inference"
GROUPED_SIGNIFICANCE_PENALTIES = "grouped_significance_penalties"
OUT_OF_SAMPLE_PREDICTION = "out_of_sample_prediction"
SEGMENT_TIME_PREDICTION = "segment_time_prediction"

EXTENDED_CAPABILITY_DESCRIPTIONS = MappingProxyType(
    {
        SEGMENT_FIXED_EFFECTS: (
            "Compile and estimate reference-coded segment/unit fixed effects."
        ),
        SEGMENT_VARYING_TEMPORAL: (
            "Estimate segment-specific temporal deviations from the shared "
            "temporal profile."
        ),
        SEGMENT_SPARSE_REGULARIZATION: (
            "Penalise segment-specific temporal deviations toward the shared "
            "profile with a configurable ridge penalty."
        ),
        RANDOM_TEMPORAL_COEFFICIENTS: (
            "Estimate random temporal coefficient distributions with a "
            "specified likelihood; not implemented by the P0 adapters."
        ),
        PARTIAL_POOLING: (
            "Estimate hierarchical empirical-Bayes partial pooling of "
            "segment profiles; not implemented by the P0 adapters."
        ),
        TEMPORAL_INFERENCE: (
            "Report coefficient estimates, standard errors and exploratory "
            "Wald p-values for temporal terms."
        ),
        GROUPED_SIGNIFICANCE_PENALTIES: (
            "Optionally penalise candidates with insignificant coefficient "
            "groups during search ranking (never post-selection inference)."
        ),
        OUT_OF_SAMPLE_PREDICTION: (
            "Predict held-out observations using a frozen training baseline."
        ),
        SEGMENT_TIME_PREDICTION: (
            "Export segment-by-time means with link-scale components and "
            "exposure/offset semantics."
        ),
    }
)

_BASE_IMPLEMENTED = frozenset(
    {
        SPATIAL_FIXED_EFFECTS,
        TEMPORAL_TREND,
        TEMPORAL_CYCLIC,
        TEMPORAL_HARMONICS,
        TEMPORAL_POLYNOMIAL,
        TEMPORAL_PIECEWISE,
        TEMPORAL_SPLINES,
        EVENT_WINDOWS,
        EVENT_RELATIVE_TIME,
        EVENT_COVARIATES,
        INTERACTIONS,
        SEGMENT_FIXED_EFFECTS,
        SEGMENT_VARYING_TEMPORAL,
        SEGMENT_SPARSE_REGULARIZATION,
        TEMPORAL_INFERENCE,
        GROUPED_SIGNIFICANCE_PENALTIES,
        OUT_OF_SAMPLE_PREDICTION,
        SEGMENT_TIME_PREDICTION,
    }
)

_COUNT_CAPABILITIES = frozenset(_BASE_IMPLEMENTED | {LOG_EXPOSURE})
_GAUSSIAN_CAPABILITIES = frozenset(
    _BASE_IMPLEMENTED | {IDENTITY_EXPOSURE, IDENTITY_OFFSET}
)

ESTIMATOR_CAPABILITIES = MappingProxyType(
    {
        "poisson": EstimatorCapabilities(
            name="spatial_temporal_poisson_log",
            supported=_COUNT_CAPABILITIES,
        ),
        "nb": EstimatorCapabilities(
            name="spatial_temporal_nb2_log",
            supported=_COUNT_CAPABILITIES,
        ),
        "nb2": EstimatorCapabilities(
            name="spatial_temporal_nb2_log",
            supported=_COUNT_CAPABILITIES,
        ),
        "nb1": EstimatorCapabilities(
            name="spatial_temporal_nb1_log",
            supported=_COUNT_CAPABILITIES,
        ),
        "gaussian": EstimatorCapabilities(
            name="spatial_temporal_gaussian_identity",
            supported=_GAUSSIAN_CAPABILITIES,
        ),
    }
)

SUPPORTED_FAMILIES = tuple(ESTIMATOR_CAPABILITIES)


def _canonical_family(family: str) -> str:
    if not isinstance(family, str):
        raise ValueError(f"family must be a string; got {family!r}")
    key = family.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "normal": "gaussian",
        "ols": "gaussian",
        "gaussian_identity": "gaussian",
        "negbin": "nb",
        "negative_binomial": "nb",
        "negativebinomial": "nb",
        "nb_2": "nb2",
        "nb_1": "nb1",
    }
    key = aliases.get(key, key)
    if key not in ESTIMATOR_CAPABILITIES:
        raise ValueError(
            "family must be one of "
            + ", ".join(repr(name) for name in SUPPORTED_FAMILIES)
            + f"; got {family!r}"
        )
    return key


def estimator_capabilities(family: str) -> EstimatorCapabilities:
    """Return the truthful capability declaration for ``family``."""

    key = _canonical_family(family)
    return ESTIMATOR_CAPABILITIES[key]


def required_capabilities_for_spec(spec: SpatialTemporalSpec) -> frozenset[str]:
    """Return all base and extended capabilities required by ``spec``.

    The immutable specification's own :meth:`required_capabilities` method is
    preserved for backward compatibility.  This helper adds segment-varying
    tokens inferred from the semantic interaction terms, not from class names.
    """

    if not isinstance(spec, SpatialTemporalSpec):
        raise TypeError("spec must be a SpatialTemporalSpec")
    tokens = set(spec.required_capabilities())
    unit = spec.spatial.unit_col
    for interaction in spec.interactions:
        if interaction.left == unit or interaction.right == unit:
            tokens.add(SEGMENT_VARYING_TEMPORAL)
            tokens.add(SEGMENT_FIXED_EFFECTS)
    if spec.dependence.ar1:
        tokens.add(DEPENDENCE_AR1)
    if spec.dependence.car:
        tokens.add(DEPENDENCE_CAR)
    return frozenset(tokens)


def validate_capabilities_for_family(
    spec: SpatialTemporalSpec,
    family: str,
    capabilities: Any = None,
) -> dict[str, Any]:
    """Validate ``spec`` against an adapter's advertised capability set.

    Returns a JSON-safe report.  Raises :class:`UnsupportedCapabilityError`
    naming every missing token.
    """

    caps = estimator_capabilities(family) if capabilities is None else capabilities
    required = required_capabilities_for_spec(spec)
    if isinstance(caps, EstimatorCapabilities):
        name = caps.name
        supported = caps.supported
    elif isinstance(caps, Mapping):
        name = str(caps.get("name", family))
        supported = frozenset(caps.get("supported", ()))
    elif hasattr(caps, "supported"):
        name = str(getattr(caps, "name", family))
        supported = frozenset(getattr(caps, "supported"))
    else:
        name = str(family)
        supported = frozenset(caps)
    missing = sorted(required - supported)
    report = {
        "family": family,
        "estimator": name,
        "required": sorted(required),
        "supported": sorted(required & supported),
        "missing": missing,
        "ok": not missing,
    }
    if missing:
        raise UnsupportedCapabilityError(
            f"estimator {name!r} does not support required spatial-temporal "
            "capability: " + ", ".join(missing)
        )
    return report


def capability_matrix() -> dict[str, dict[str, bool]]:
    """Return an auditable capability table for all shipped adapters."""

    tokens = sorted(
        set().union(*(caps.supported for caps in ESTIMATOR_CAPABILITIES.values()))
        | {
            RANDOM_TEMPORAL_COEFFICIENTS,
            PARTIAL_POOLING,
            DEPENDENCE_AR1,
            DEPENDENCE_CAR,
        }
    )
    return {
        family: {
            token: bool(ESTIMATOR_CAPABILITIES[family].supports(token))
            for token in tokens
        }
        for family in SUPPORTED_FAMILIES
    }


CAPABILITY_MATRIX = MappingProxyType(
    {family: MappingProxyType(row) for family, row in capability_matrix().items()}
)
