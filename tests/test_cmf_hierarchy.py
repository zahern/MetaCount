"""The CMF ladder must declare its levels, not hide them in a design matrix.

These tests cover the unstandardised fixed CM-function, the hierarchy
validation, the two-level spec construction, the partial-pooling shrinkage
table and the package-record extraction.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
EXPOSURE = ROOT / "metacountregressor" / "cmf_exposure.py"
EXPOSURE_SPEC = importlib.util.spec_from_file_location(
    "cmf_exposure", EXPOSURE)
exposure = importlib.util.module_from_spec(EXPOSURE_SPEC)
sys.modules[EXPOSURE_SPEC.name] = exposure
EXPOSURE_SPEC.loader.exec_module(exposure)

MODULE = ROOT / "metacountregressor" / "cmf_hierarchy.py"
SPEC = importlib.util.spec_from_file_location("cmf_hierarchy_test", MODULE)
hierarchy = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = hierarchy
SPEC.loader.exec_module(hierarchy)


def _counts(n=900, seed=0, gradient=0.0, level=0.5):
    rng = np.random.default_rng(seed)
    aadt = np.exp(rng.normal(np.log(12_000.0), 0.7, n))
    multi = rng.integers(0, 2, n).astype(float)
    context = rng.normal(size=n)
    group = rng.integers(0, 12, n)
    ref = float(np.exp(np.log(aadt).mean()))
    eta = (-6.5 + 0.8 * np.log(aadt)
           + (level + gradient * np.log(aadt / ref)) * multi
           + 0.15 * context)
    alpha = 0.7
    y = rng.negative_binomial(1.0 / alpha, 1.0 / (1.0 + alpha * np.exp(eta)))
    return pd.DataFrame({
        "site": np.arange(n), "group": group, "total": y,
        "aadt": aadt, "multi": multi, "context": context,
        "offset": np.log(5.0), "const": 1.0,
    })


def test_cmf_function_matches_the_definition():
    assert hierarchy.cmf_at(0.0, 0.0, 5_000, ref=5_000) == 1.0
    assert hierarchy.cmf_at(0.4, 0.0, 5_000, ref=5_000) == pytest.approx(
        np.exp(0.4))
    assert hierarchy.cmf_grid(0.0, 0.5, 10_000)["50000"] == pytest.approx(
        np.sqrt(5.0))


def test_fixed_fit_recovers_a_constant_cmf():
    df = _counts(level=0.5)
    fit = hierarchy.fit_fixed_cmf(
        df, y_col="total", aadt_col="aadt", candidate_col="multi",
        controls=("context",), offset_col="offset", varying=False)
    assert fit["n"] == len(df)
    assert fit["level"] == pytest.approx(0.5, abs=0.16)
    assert fit["gradient"] == 0.0
    assert fit["cmf_at_ref"] == pytest.approx(np.exp(fit["level"]))
    assert fit["bic"] > 0


def test_fixed_fit_dispersion_matches_independent_nb2_likelihood():
    from scipy.optimize import minimize_scalar

    df = _counts(n=900, seed=17, level=0.5)
    fit = hierarchy.fit_fixed_cmf(
        df, y_col="total", aadt_col="aadt", candidate_col="multi",
        controls=("context",), offset_col="offset", varying=False)
    eta = (fit["params"]["Intercept"]
           + fit["params"]["ln_aadt_c"] * np.log(df["aadt"] / fit["ref"])
           + fit["level"] * df["multi"]
           + fit["params"]["context"] * df["context"] + df["offset"])
    mu = np.exp(eta)
    y = df["total"].to_numpy()
    result = minimize_scalar(
        lambda log_alpha: -stats.nbinom.logpmf(
            y, np.exp(-log_alpha),
            1 / (1 + np.exp(log_alpha) * mu)).sum(),
        bounds=(-4, 2), method="bounded")
    assert result.success
    assert fit["alpha"] == pytest.approx(np.exp(result.x), abs=1e-4)
    assert fit["loglik"] == pytest.approx(-result.fun, abs=1e-5)
    assert fit["n_params"] == len(fit["params"]) + 1


def test_fixed_fit_recovers_the_aadt_gradient():
    df = _counts(gradient=0.25)
    fit = hierarchy.fit_fixed_cmf(
        df, y_col="total", aadt_col="aadt", candidate_col="multi",
        controls=("context",), offset_col="offset", varying=True)
    assert fit["gradient"] == pytest.approx(0.25, abs=0.13)
    assert fit["cmf"]["5000"]["cmf"] < fit["cmf"]["50000"]["cmf"]
    assert fit["cmf"]["5000"]["lo"] < fit["cmf"]["5000"]["hi"]
    expected = np.mean(np.exp(
        fit["level"] + fit["gradient"] * np.log(
            df["aadt"] / fit["ref"])))
    assert fit["cmf_sample_mean"] == pytest.approx(expected)
    assert fit["cmf_sample_mean"] != pytest.approx(fit["cmf_at_ref"])


def test_a_zero_offset_is_a_valid_one_year_site():
    # The offset is already on the log scale; logging it again would turn a
    # one-year site into -inf and make the Hessian singular.
    df = _counts(n=400)
    df["offset"] = 0.0
    fit = hierarchy.fit_fixed_cmf(
        df, y_col="total", aadt_col="aadt", candidate_col="multi",
        controls=("context",), offset_col="offset", varying=False)
    assert np.isfinite(fit["bic"])
    assert np.isfinite(fit["level"])


def test_level_two_variable_must_be_constant_within_group():
    df = _counts()
    df["context_group"] = np.arange(len(df)) % 2
    spec = hierarchy.HierarchySpec(level2=("context_group",),
                                   group_col="group")
    with pytest.raises(ValueError, match="varies within group"):
        spec.design(df)


def test_cross_level_product_is_added_and_validated():
    df = _counts()
    df["group_urban"] = df["group"].map(
        df.groupby("group")["group"].first().mod(2)).astype(float)
    spec = hierarchy.HierarchySpec(level2=("group_urban",),
                                   cross=(("multi", "group_urban"),),
                                   group_col="group")
    out = spec.design(df)
    assert "multi__x__group_urban" in out.columns
    expected = out["multi"] * out["group_urban"]
    assert out["multi__x__group_urban"].tolist() == expected.tolist()


def test_a_term_cannot_be_fixed_and_random():
    spec = hierarchy.HierarchySpec(level1=("multi",), random=("multi",),
                                   group_col="group")
    with pytest.raises(ValueError, match="both fixed and random"):
        spec._check_roles()


def test_hypothesis_ladder_declares_both_levels():
    ladder = hierarchy.hypothesis_ladder(
        "multi", controls=("context",), level2=("group_urban",),
        cross=(("multi", "group_urban"),), group_col="group")
    assert [h.name for h in ladder] == [
        "H0_constant_cmf", "H1_aadt_varying_cmf",
        "H2_random_parameter_cmf", "H3_partial_pooling_cmf",
        "H4_two_level_cmf"]
    assert ladder[0].varying is False
    assert ladder[1].varying is True
    assert ladder[2].spec.random == ("multi",)
    assert ladder[3].spec.grouped == ("multi",)
    assert ladder[4].spec.level1 == ("multi",)
    assert ladder[4].spec.random == ("const",)
    assert ladder[4].spec.grouped == ()
    assert ladder[4].spec.level2 == ("group_urban",)


def test_partial_pooling_weight_and_shrinkage():
    levels = pd.DataFrame({
        "group": ["a", "b"],
        "n": [20, 20],
        "level": [1.0, 0.0],
        "se": [0.5, 2.0],
    })
    out = hierarchy.partial_pooling_table(
        levels, tau=1.0, population_level=0.4)
    row_a = out.set_index("group").loc["a"]
    row_b = out.set_index("group").loc["b"]
    assert row_a["weight"] == pytest.approx(0.8)
    assert row_a["shrunk_level"] == pytest.approx(0.88)
    assert row_b["weight"] == pytest.approx(0.2)
    assert row_b["shrunk_level"] == pytest.approx(0.32)


def test_zero_tau_is_complete_pooling():
    levels = pd.DataFrame({
        "group": ["a", "b"], "n": [10, 10],
        "level": [1.0, -1.0], "se": [0.2, 0.2],
    })
    out = hierarchy.partial_pooling_table(
        levels, tau=0.0, population_level=0.3)
    assert (out["weight"] == 0).all()
    assert np.allclose(out["shrunk_level"], 0.3)


def test_boundary_lrt_is_half_the_chi_square_tail():
    assert hierarchy.boundary_lrt(10.0, 10.0) == 1.0
    expected = 0.5 * stats.chi2.sf(7.68, 1)
    assert hierarchy.boundary_lrt(10.0, 6.16) == pytest.approx(
        expected, rel=1e-9)


def test_comparison_table_marks_the_lowest_bic():
    records = [
        {"name": "H0", "kind": "fixed", "status": "ok", "bic": 10.0,
         "n_params": 4},
        {"name": "H1", "kind": "fixed", "status": "ok", "bic": 9.0,
         "n_params": 5},
        {"name": "H2", "kind": "package", "status": "ok", "bic": 11.0,
         "n_params": 6},
    ]
    table = hierarchy.comparison_table(records)
    assert table.set_index("hypothesis").loc["H0", "delta_bic"] == 1.0
    assert bool(table.set_index("hypothesis").loc["H1", "best"]) is True


class _FakeBuilder:
    instances = []

    def __init__(self, **kwargs):
        self.df = kwargs.get("df")
        self.baseline_vars = kwargs.get("baseline_vars", [])
        self.local_vars = kwargs.get("local_vars", [])
        self.manual = None
        _FakeBuilder.instances.append(self)

    def make_manual_cmf_spec(self, **kwargs):
        self.manual = kwargs
        return dict(kwargs)

    def fit_manual_cmf_model(self, **kwargs):
        return {
            "params": {"__INTERCEPT__": -6.0, "mean(multi)": 0.4,
                       "multi": 0.2, "multi__x__group_urban": 0.6,
                       "sd(multi)": 0.2, "dispersion": 0.7},
            "bse": {"__INTERCEPT__": 0.1, "mean(multi)": 0.08,
                    "multi": 0.07, "multi__x__group_urban": 0.09,
                    "sd(multi)": 0.05, "dispersion": 0.03},
            "summary": {"loglik": -100.0, "bic": 210.0, "n_obs": 100.0},
        }


def test_fit_hypotheses_records_package_sigma_and_mean():
    df = _counts(n=80)
    ladder = hierarchy.hypothesis_ladder("multi", controls=("context",),
                                         group_col="group")
    builder = _FakeBuilder()
    records = hierarchy.fit_hypotheses(
        builder, df, ladder[2:3], y_col="total", aadt_col="aadt",
        id_col="site", offset_col="offset", R=20)
    record = records[0]
    assert record["status"] == "ok"
    assert record["sigma"] == {"sd(multi)": 0.2}
    assert record["cmf_mean"] == pytest.approx(
        np.exp(0.4 + 0.5 * 0.2 ** 2))
    assert builder.manual["baseline_random"] == ["multi:normal"]


def test_two_level_hypothesis_receives_the_cross_design():
    df = _counts(n=80)
    group_urban = df.groupby("group")["group"].first().mod(2)
    df["group_urban"] = df["group"].map(group_urban).astype(float)
    spec = hierarchy.HierarchySpec(
        level2=("group_urban",), cross=(("multi", "group_urban"),),
        random=("const",), grouped=("multi",), group_col="group")
    hypothesis = hierarchy.CMFHypothesis(
        name="H4", description="two-level", spec=spec, fit_kind="package")
    _FakeBuilder.instances.clear()
    records = hierarchy.fit_hypotheses(
        _FakeBuilder(), df, [hypothesis], y_col="total", aadt_col="aadt",
        id_col="site", offset_col="offset", R=10)
    assert records[0]["status"] == "ok"
    assert records[0]["cmf_mean"] == pytest.approx(
        np.mean(np.exp(0.2 + 0.6 * df["group_urban"])))
    assert records[0]["cmf_mean"] != pytest.approx(np.exp(0.2))
    assert any(builder.df is not None
               and "multi__x__group_urban" in builder.df.columns
               for builder in _FakeBuilder.instances)


def _grouped_counts(groups=12, per_group=8, seed=5, group_sd=0.5):
    """Synthetic two-level data with a real group-level treatment spread."""
    rng = np.random.default_rng(seed)
    n = groups * per_group
    group = np.repeat(np.arange(groups), per_group)
    aadt = np.exp(rng.normal(np.log(15_000.0), 0.5, n))
    multi = rng.integers(0, 2, n).astype(float)
    gamma = rng.normal(0.2, group_sd, groups)
    eta = -6.0 + 0.8 * np.log(aadt) + gamma[group] * multi
    alpha = 0.5
    mu = np.exp(eta)
    y = rng.negative_binomial(1.0 / alpha, 1.0 / (1.0 + alpha * mu))
    return pd.DataFrame({
        "site": np.arange(n), "group": group, "total": y.astype(float),
        "aadt": aadt, "multi": multi, "offset": 0.0,
    })


def test_h3_ladder_passes_every_group_and_estimates_group_sd(monkeypatch):
    """The H3 rung must send the real group IDs to the likelihood.

    Before the fix the manual fit read ``group_id_col`` only from the spec, so
    the ladder's H3 fit saw one group and the group SD sat on the variance
    floor.  This test captures the real fit and checks both the group IDs and
    a non-zero estimated SD.
    """
    from metacountregressor.cmf_package import CMFExperimentBuilder  # noqa: PLC0415

    df = _grouped_counts()
    builder = CMFExperimentBuilder(
        df=df, y_col="total", aadt_col="aadt",
        baseline_vars=["multi"], local_vars=[],
    )
    ladder = hierarchy.hypothesis_ladder(
        "multi", controls=(), group_col="group", site_col="site")
    captured = {}
    original = CMFExperimentBuilder.fit_manual_cmf_model

    def capture(self, *args, **kwargs):
        fit = original(self, *args, **kwargs)
        captured["fit"] = fit
        return fit

    monkeypatch.setattr(CMFExperimentBuilder, "fit_manual_cmf_model", capture)
    records = hierarchy.fit_hypotheses(
        builder, df, ladder[3:4], y_col="total", aadt_col="aadt",
        id_col="site", offset_col="offset", R=32, dispersion=1,
    )
    record = records[0]
    assert record["status"] == "ok", record.get("error")
    fit = captured["fit"]
    ids = np.unique(np.asarray(fit["data"]["group_ids"]))
    assert ids.size == df["group"].nunique()
    sd = record["sigma"]["group_sd(multi)"]
    min_group_sd = 0.2
    max_group_sd = 0.8
    assert min_group_sd < sd < max_group_sd


def test_manual_fit_keeps_an_explicit_group_column(monkeypatch):
    """An explicit spec value must win over the builder's group column."""
    import metacountregressor.experiment_package as ep  # noqa: PLC0415

    captured = {}

    def stop_at_build(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop before the fit")

    monkeypatch.setattr(ep, "build_model_from_manual_spec", stop_at_build)
    df = _grouped_counts()
    builder = ep.ExperimentBuilder(
        df=df, id_col="site", y_col="total", offset_col="offset",
        group_id_col="group")
    with pytest.raises(RuntimeError, match="stop before the fit"):
        builder.fit_manual_model(
            manual_spec={"group_id_col": "other", "fixed_terms": ["multi"]},
            model="nb", R=8)
    assert captured["manual_spec"]["group_id_col"] == "other"
