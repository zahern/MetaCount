from dataclasses import FrozenInstanceError, asdict

import pytest

from metacountregressor import (
    LEGACY_CMF_CAPABILITIES,
    HierarchicalCMFSpec,
    hypothesis_ladder,
)
from metacountregressor.cmf_exposure import AADT_BASES


def spec(**kwargs):
    return HierarchicalCMFSpec(
        treatment_col="treatment", aadt_col="aadt",
        exposure_basis="segment_two_way", reference_aadt=10000, **kwargs,
    )


def test_full_spec_is_immutable_and_round_trips():
    controls = ["lanes"]
    result = spec(
        group_col="county", site_col="site", offset_col="log_years",
        baseline_aadt="offset", baseline_covariates=controls,
        treatment_covariates=["lanes"], aadt_interaction=True,
        group_random_intercept=True, group_random_treatment=True,
        site_random_treatment=True, correlated_group_effects=True,
        group_random_aadt_slope=True,
    )
    controls.append("changed")
    assert result.baseline_covariates == ("lanes",)
    assert HierarchicalCMFSpec(**asdict(result)) == result
    with pytest.raises(FrozenInstanceError):
        result.reference_aadt = 1


@pytest.mark.parametrize("basis", AADT_BASES)
@pytest.mark.parametrize("baseline", ["estimated", "offset", "none"])
@pytest.mark.parametrize("interaction", [False, True])
def test_aadt_options_are_independent(basis, baseline, interaction):
    result = HierarchicalCMFSpec(
        "treatment", "aadt", basis, 10000,
        baseline_aadt=baseline, aadt_interaction=interaction,
    )
    assert result.baseline_aadt == baseline
    assert result.aadt_interaction == interaction


@pytest.mark.parametrize("change", [
    {"treatment_col": ""}, {"aadt_col": " "}, {"group_col": 2},
    {"site_col": ""}, {"offset_col": "aadt"},
    {"group_col": "treatment"}, {"group_col": "same", "site_col": "same"},
    {"baseline_covariates": ("aadt",)}, {"treatment_covariates": ("treatment",)},
    {"baseline_covariates": ("x", "x")}, {"treatment_covariates": ("",)},
    {"baseline_covariates": "lanes"}, {"treatment_col": " treatment"},
    {"baseline_covariates": (" lanes",)},
    {"reference_aadt": 0}, {"reference_aadt": -1},
    {"reference_aadt": float("nan")}, {"reference_aadt": float("inf")},
    {"reference_aadt": True}, {"exposure_basis": "unknown"},
    {"baseline_aadt": "invalid"}, {"aadt_interaction": 1},
    {"group_random_intercept": True}, {"group_random_treatment": True},
    {"site_random_treatment": True}, {"correlated_group_effects": True},
    {"group_col": "county", "group_random_intercept": True,
     "correlated_group_effects": True},
    {"group_col": "county", "group_random_treatment": True,
     "correlated_group_effects": True},
    {"aadt_interaction": True, "group_random_aadt_slope": True},
    {"group_col": "county", "group_random_aadt_slope": True},
])
def test_invalid_configurations(change):
    values = {
        "treatment_col": "treatment", "aadt_col": "aadt",
        "exposure_basis": "segment_two_way", "reference_aadt": 10000,
    }
    values.update(change)
    with pytest.raises(ValueError):
        HierarchicalCMFSpec(**values)


def test_correlated_effects_fail_before_missing_group_col():
    with pytest.raises(ValueError, match="correlated group effects"):
        spec(correlated_group_effects=True)


def test_legacy_mapping_does_not_change_ladder():
    ladder = hypothesis_ladder("treatment", group_col="county", site_col="site")
    assert tuple(LEGACY_CMF_CAPABILITIES) == ("H0", "H1", "H2", "H3", "H4")
    assert [item.name.split("_")[0] for item in ladder] == list(LEGACY_CMF_CAPABILITIES)
    assert [item.varying for item in ladder] == [False, True, False, False, False]
    assert ladder[2].spec.random == ("treatment",)
    assert ladder[3].spec.grouped == ("treatment",)
    assert ladder[4].spec.random == ("const",)
    assert ladder[4].spec.grouped == ()
    assert "Unsupported" in LEGACY_CMF_CAPABILITIES["H4"].limitations
    with pytest.raises(TypeError):
        LEGACY_CMF_CAPABILITIES["H4"] = LEGACY_CMF_CAPABILITIES["H3"]
