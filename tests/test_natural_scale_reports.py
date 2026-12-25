"""Reported values are in the units of the data, not those of the optimiser.

SDs and dispersion are fitted as logs and predictors are standardised, so each
table is checked against the same quantity worked out from the raw parameters.
"""
import contextlib
import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from metacountregressor import CMFExperimentBuilder, ExperimentBuilder
from metacountregressor import cmf_catalogue, parameter_report
from metacountregressor import main_hpc_lc_patch as lc
from metacountregressor.survival_models import AFTFitter

jnp = lc.jnp


def _quietly(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        return function(*args, **kwargs), out.getvalue()


def _panel(n=240, years=3):
    r = np.random.default_rng(4)
    row = np.repeat(np.arange(n), years)
    d = pd.DataFrame({"id": row, "g": row // 12,
                      "a": r.normal(50, 8, len(row)), "b": r.normal(3, 2, len(row)),
                      "c": r.normal(-4, 5, len(row)), "h": r.normal(7, 3, len(row)),
                      "m": r.normal(20, 4, n)[row]})
    d["y"] = r.poisson(np.exp(0.5 + 0.01 * d["a"] - 0.05 * d["b"]))
    return d


def _model(d, latent_classes=1, **changes):
    manual = dict(fixed_terms=[], rdm_terms=[], rdm_cor_terms=[], grouped_terms=[],
                  hetro_in_means=[], hetro_in_variances=[], zi_terms=[],
                  membership_terms=[], dispersion=1, latent_classes=latent_classes)
    manual.update(changes)
    data, spec = lc.build_model_from_manual_spec(
        df=d, manual_spec=manual, id_col="id", y_col="y", R=12)
    index = lc.build_param_index(spec)
    theta = np.random.default_rng(6).normal(-0.4, 0.15, index["total_params"])
    fit = {"spec": spec, "data": data, "param_index": index,
           "result": SimpleNamespace(params=theta)}
    return fit, theta


def test_coefficient_table_undoes_logs_and_standardisation():
    d = _panel()
    fit, theta = _model(
        d, fixed_terms=["a"], rdm_terms=["b:lognormal"],
        rdm_cor_terms=["c:normal", "h:uniform"], group_id_col="g")
    table, printed = _quietly(
        ExperimentBuilder(d, id_col="id", y_col="y").print_coefficients, fit)
    got = table.set_index("Parameter")["Estimate"]
    index, unit = fit["param_index"], d[["a", "b", "c", "h"]].std()
    raw = {k: theta[slice(*v)] for k, v in index.items() if isinstance(v, tuple)}
    lower = np.array([[np.exp(raw["chol"][0]), 0],
                      [raw["chol"][1], np.exp(raw["chol"][2])]])
    expected = {
        "__INTERCEPT__": raw["fixed"][0] - raw["fixed"][1] * d["a"].mean() / unit["a"],
        "a": raw["fixed"][1] / unit["a"],
        "b (ind. mean)": raw["ind_mean"][0] - np.log(unit["b"]),
        "b (ind. SD)": np.exp(raw["ind_sd"][0]),
        "c (cor. mean)": raw["cor_mean"][0] / unit["c"],
        "h (cor. mean)": raw["cor_mean"][1] / unit["h"],
        "c (cor. SD)": np.linalg.norm(lower[0]) / unit["c"],
        "h (cor. SD)": np.linalg.norm(lower[1]) / unit["h"],
        "Dispersion": np.exp(theta[index["dispersion"]])}
    assert got.to_dict() == pytest.approx(expected, rel=1e-6)
    assert f"{expected['b (ind. SD)']:+.6f}" in printed


@pytest.mark.parametrize("latent_classes", [1, 2])
def test_cmf_table_is_for_one_unit_of_the_data(latent_classes):
    d = _panel()
    fit, theta = _model(d, latent_classes, fixed_terms=["a", "b"])
    table, _ = _quietly(ExperimentBuilder(
        d, id_col="id", y_col="y").print_cmf_interpretation, fit)
    slopes = theta[[1, 2, 5, 6][:2 * latent_classes]]
    units = np.tile(d[["a", "b"]].std(), latent_classes)
    assert table["CMF(+1)"].to_numpy() == pytest.approx(np.exp(slopes / units))
    if latent_classes == 1:
        cmf = CMFExperimentBuilder(d, y_col="y", aadt_col="a",
                                   baseline_vars=["b"], local_vars=["c"])
        table, _ = _quietly(cmf.print_cmf_interpretation, {**fit, "summary": {}})
        assert table.set_index("Parameter").loc["b", "CMF(+1)"] == pytest.approx(
            np.exp(slopes[1] / units[1]))


def test_class_membership_table_is_in_raw_units():
    d = _panel()
    fit, theta = _model(d, 2, fixed_terms=["a"], membership_terms=["m"])
    spec, index = fit["spec"], fit["param_index"]
    natural = np.asarray(parameter_report.all_natural_parameters(
        theta, spec, index, fit["data"]["scaler"]))
    names = parameter_report.all_parameter_names(spec, index)
    assert names[-2:] == ["membership(const) [Class 2]", "membership(m) [Class 2]"]
    # The reported logit, applied to the raw variable, is the fitted one.
    standardised = (d["m"] - d["m"].mean()) / d["m"].std()
    assert (natural[-2] + natural[-1] * d["m"]).to_numpy() == pytest.approx(
        (theta[-2] + theta[-1] * standardised).to_numpy())

    se = np.full(len(theta), 0.1)
    _, printed = _quietly(
        lc.print_summary, SimpleNamespace(params=theta),
        lambda p: lc.mixed_model_loglik(p, fit["data"], spec),
        fit["data"], spec, index, se=se)
    line = next(x for x in printed.splitlines() if x.split()[:1] == ["m"])
    assert [float(v) for v in line.split()[1:3]] == pytest.approx(
        [theta[-1] / d["m"].std(), 0.1 / d["m"].std()], abs=6e-5)


# --- durations ------------------------------------------------------------------

def _durations(n=400):
    r = np.random.default_rng(2)
    x = r.normal(10, 4, (n, 2))
    slope = 0.1 + 0.05 * r.normal(size=n)
    t = np.exp(0.5 + slope * x[:, 0] - 0.05 * x[:, 1] + 0.4 * r.normal(size=n))
    return pd.DataFrame({"id": np.arange(n), "x1": x[:, 0], "x2": x[:, 1],
                         "t": t, "e": (r.random(n) < 0.9).astype(int)})


def test_duration_table_reports_scales_and_raw_units():
    d = _durations()
    manual = dict(fixed_terms=["x2"], rdm_terms=["x1:normal"], rdm_cor_terms=[],
                  grouped_terms=[], hetro_in_means=[], zi_terms=[],
                  membership_terms=[], dispersion=0, latent_classes=1)
    builder = ExperimentBuilder(d, id_col="id", y_col="t", event_col="e")
    fit, _ = _quietly(builder.fit_manual_model, manual_spec=manual,
                      model="weibull", R=60)
    assert fit["survival_family"] == "weibull"
    table = fit["coef_table"].set_index("Parameter")
    raw = np.asarray(fit["result"].params)
    unit = d[["x1", "x2"]].std()
    expected = [raw[0] - raw[1] * d["x2"].mean() / unit["x2"], raw[1] / unit["x2"],
                raw[2] / unit["x1"], np.exp(raw[3]) / unit["x1"],
                np.log1p(np.exp(raw[4]))]
    assert table["Estimate"].to_numpy() == pytest.approx(expected, rel=1e-6)
    assert table.loc["x2", "time_ratio"] == pytest.approx(np.exp(expected[1]))
    assert table.loc[["sd(x1)", "sigma"], "time_ratio"].isna().all()
    # The true slope is -0.05 for each unit, not for each standard deviation.
    assert table.loc["x2", "Estimate"] == pytest.approx(
        -0.05, abs=3 * table.loc["x2", "Std.Err"])
    assert table.loc["x2", "Std.Err"] < 0.02


def test_aft_fitter_reports_and_predicts_with_its_random_coefficient():
    d = _durations()
    d["x1"] /= 10
    fit = AFTFitter(random_terms=["x1"], n_draws=400, n_restarts=1).fit(
        d, "t", "e", ["x1", "x2"])
    raw, summary = fit._model.params, fit.summary_
    assert list(summary.index) == ["__INTERCEPT__", "x2", "mean(x1)", "sd(x1)", "sigma"]
    sd, sigma = np.exp(raw[3]), np.log1p(np.exp(raw[4]))
    assert summary["coef"].to_numpy() == pytest.approx([*raw[:3], sd, sigma])
    assert summary["raw_coef"].to_numpy() == pytest.approx(raw)
    eta = raw[0] + raw[1] * d["x2"] + raw[2] * d["x1"]
    mean = np.exp(eta + 0.5 * (sd * d["x1"]) ** 2 + 0.5 * sigma ** 2)
    assert fit.predict_mean(d[["x1", "x2"]]).to_numpy() == pytest.approx(
        mean.to_numpy(), rel=0.04)
    draws = fit.simulate_draw(20_000)["x1"]
    assert (draws.mean(), draws.std()) == pytest.approx((raw[2], sd), abs=0.02)


def test_hazard_is_the_slope_of_the_cumulative_hazard():
    d = _durations(30)
    model = AFTFitter("weibull_ph", n_draws=2, n_restarts=1).fit(
        d, "t", "e", ["x1", "x2"])._model
    model.params = np.array([-1.0, 0.1, -0.05, 0.9])
    shape = np.log1p(np.exp(0.9))
    risk = np.exp(-1.0 + 0.1 * d["x1"] - 0.05 * d["x2"])
    step = 1e-5
    slope = risk * ((2 + step) ** shape - (2 - step) ** shape) / (2 * step)
    assert model.predict_hazard(2.0) == pytest.approx(slope.to_numpy(), rel=1e-6)


# --- numba-rp and CMFs ------------------------------------------------------------

def test_numba_summary_matches_its_raw_parameters():
    pytest.importorskip("numba")
    from metacountregressor.numba_rp import NumbaRandomCountEvaluator

    d = _panel()
    d[["a", "b", "c", "h"]] = (d[["a", "b", "c", "h"]] - d[["a", "b", "c", "h"]].mean()) / 5
    engine = NumbaRandomCountEvaluator(d, "id", "y", list(d), {}, {}, R=12)
    manual = dict(fixed_terms=["a"], rdm_terms=["b:truncated_normal"],
                  rdm_cor_terms=["c:normal", "h:normal"], grouped_terms=[],
                  hetro_in_means=[], hetro_in_variances=[], zi_terms=[],
                  membership_terms=[], dispersion=1, latent_classes=1)
    fit = engine.fit_manual(manual, maxiter=1)
    raw = np.array([1.0, 0.2, 0.1, -0.1, -0.5, 0.3, -0.7, 0.2, -0.6, -1.0])
    names, half = np.array(fit["param_names"]), np.log(2)
    assert names[-3:].tolist() == ["mean_b", "sd_raw_b", "log_alpha"]
    fit = {**fit, "params": raw, "cov": np.eye(len(raw)) * 0.01}
    table = engine.summary(fit).set_index("Parameter")
    curve = np.exp(-0.6)
    expected = {
        "chol(c,c)": (half * np.exp(-0.5), half * np.exp(-0.5)),
        "chol(h,c)": (half * 0.3, half),
        "chol(h,h)": (half * np.exp(-0.7), half * np.exp(-0.7)),
        "sd(b)": (np.log1p(curve), curve / (1 + curve)),
        "dispersion": (np.exp(-1.0), np.exp(-1.0))}
    for name, (value, slope) in expected.items():
        assert table.loc[name, "Estimate"] == pytest.approx(value)
        assert table.loc[name, "Std.Err"] == pytest.approx(0.1 * abs(slope))
    random = engine.summary(fit).attrs["random_effects"].set_index("Parameter")
    lower = half * np.array([[np.exp(-0.5), 0], [0.3, np.exp(-0.7)]])
    assert random.loc["SD(h)", "Estimate"] == pytest.approx(np.linalg.norm(lower[1]))
    # The dictionary on the fit itself is on the same scale.
    fitted = engine.fit_manual(manual, maxiter=2)
    table = engine.summary({**fitted, "cov": np.eye(len(raw))})
    assert dict(zip(table["Parameter"], table["Estimate"])) == pytest.approx(
        fitted["estimates"])


def test_conditional_cmf_refuses_a_transformed_independent_coefficient():
    d = _panel()
    fit, theta = _model(d, rdm_terms=["b:lognormal"])
    index = fit["param_index"]
    with pytest.raises(ValueError, match="mixing distribution"):
        cmf_catalogue.conditional_cmf_from_fit(
            theta, fit["spec"], index, "b", "upper")
    fit, theta = _model(d, rdm_terms=["b:normal"])
    assert cmf_catalogue.conditional_cmf_from_fit(
        theta, fit["spec"], index, "b", "upper").sigma == pytest.approx(
        np.exp(theta[index["ind_sd"][0]]))
