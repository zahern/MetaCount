"""The final model as reported and saved, tested through production code.

The central check: reported values, put into the model with raw predictors,
must give the likelihood of the fit they describe.  Labels, transformations and
units all have to be right for that to hold.
"""
import json
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import metacountregressor.experiment_package as ep
from metacountregressor import load_fit, main_hpc as hpc, save_fit
from metacountregressor.output_config import SearchOutputConfig
from metacountregressor.random_parameter_structure import (
    RPStructuralSpec, rp_draws_correlated, rp_draws_independent,
    standardise_scores,
)

jnp = hpc.jnp


def _toy_data(sites=40, years=3, seed=1):
    rng = np.random.default_rng(seed)

    def site(mean, sd):
        return np.repeat(rng.normal(mean, sd, sites), years)

    n = sites * years
    return pd.DataFrame({
        "id": np.repeat(np.arange(sites), years),
        "grp": np.repeat(np.arange(sites) % 8, years),
        "f": rng.normal(5, 2, n), "a": rng.normal(3, 2, n),
        "b": rng.normal(1, 0.5, n), "c": rng.normal(2, 0.7, n),
        "z1": site(4, 3), "z2": site(-1, 0.5), "w": site(3, 2),
        "y": rng.poisson(3, n)})


def _spec(**changes):
    base = dict(fixed_terms=["f"], rdm_terms=[], rdm_cor_terms=[],
                grouped_terms=[], hetro_in_means=[], hetro_in_variances=[],
                zi_terms=[], membership_terms=[], dispersion=0,
                latent_classes=1)
    return {**base, **changes}


def _build(frame, spec, standardize, model="poisson", R=20):
    data, built = ep.build_model_from_manual_spec(
        df=frame, manual_spec=spec, id_col="id", y_col="y",
        standardize=standardize, R=R)
    return data, hpc.replace(built, model=model)


def _nll(theta, data, spec):
    return float(hpc.mixed_model_loglik(jnp.asarray(theta), data, spec))


def _to_optimiser_scale(table, values, model):
    """Undo the positive transforms, independently of the package."""
    raw = np.array(values, dtype=float)
    for i, name in enumerate(table["Parameter"]):
        diagonal = (name.startswith("chol(")
                    and len(set(name[5:-1].split(","))) == 1)
        if diagonal or name.startswith(("sd(", "group_sd(")) or name == "dispersion":
            raw[i] = np.log(raw[i])
        elif name == "sigma":
            raw[i] = np.log(np.expm1(raw[i]))
    return raw


def _report(theta, data, spec, **kwargs):
    objective = hpc.partial(hpc.mixed_model_loglik, data=data, spec=spec)
    return ep.print_summary(SimpleNamespace(params=jnp.asarray(theta)), objective,
                            data, spec, hpc.build_param_index(spec),
                            return_df=True, **kwargs)


SCORES = standardise_scores(np.random.default_rng(8).normal(size=(40, 2)))
CASES = {
    "correlated, helpers, GSE, NB2": ("nb", dict(
        rdm_cor_terms=["a:normal", "b:normal"], hetro_in_means=["z1", "z2"],
        hetro_in_variances=["w"], gse_scores=SCORES)),
    "correlated lognormal and triangular": ("poisson", dict(
        rdm_cor_terms=["a:lognormal", "b:triangular"], hetro_in_means=["z1"],
        hetro_in_variances=["w"])),
    "independent and correlated": ("poisson", dict(
        rdm_terms=["c:neglognormal"], rdm_cor_terms=["a:uniform", "b:normal"],
        hetro_in_means=["z1", "z2"], hetro_in_variances=["w"])),
    "grouped with helpers": ("nb1", dict(
        grouped_terms=["a:normal", "b:normal"], hetro_in_means=["z1", "z2"],
        group_id_col="grp")),
    "gaussian": ("gaussian", dict(rdm_terms=["a:normal"])),
}


@pytest.mark.parametrize("case", CASES)
def test_reported_values_reproduce_the_likelihood_in_raw_units(case):
    model, changes = CASES[case]
    frame, manual = _toy_data(), _spec(**changes)
    data, spec = _build(frame, manual, True, model)
    raw_data, raw_spec = _build(frame, manual, False, model)
    k = hpc.build_param_index(spec)["total_params"]
    theta = np.random.default_rng(3).uniform(-0.25, 0.1, k)

    # Given SEs, the report skips the Hessian, which is not under test here.
    table = _report(theta, data, spec, se=np.full(k, 0.1))
    assert _nll(_to_optimiser_scale(table, table["Estimate_MLE"], model),
                raw_data, raw_spec) == pytest.approx(
                    _nll(theta, data, spec), rel=1e-9)


def test_centred_zero_inflation_terms_report_their_constant():
    frame, manual = _toy_data(), _spec(zi_terms=["c"])
    data, spec = _build(frame, manual, True)
    theta = np.array([0.9, 0.05, -0.6])
    table = _report(theta, data, spec, se=np.full(3, 0.1))
    constant, se = table.attrs["report"].zero_inflation_constant
    raw = _spec(fixed_terms=["f"], zi_terms=["one", "c"])
    raw_data, raw_spec = _build(frame.assign(one=1.0), raw, False)
    b0, b1, slope = table["Estimate_MLE"]
    assert _nll([b0, b1, constant, slope], raw_data, raw_spec) == pytest.approx(
        _nll(theta, data, spec), rel=1e-9)
    assert se == pytest.approx(0.1 * frame["c"].mean() / frame["c"].std())


def test_heterogeneity_labels_name_the_parameter_the_likelihood_uses():
    model, changes = CASES["correlated, helpers, GSE, NB2"]
    _, spec = _build(_toy_data(), _spec(**changes), True, model)
    names = ep._param_names_for_spec(spec)
    blocks = hpc.unpack_params(np.arange(len(names)), spec)
    for block, prefix, helpers in (("gamma", "hetro", ["z1", "z2"]),
                                   ("gamma_var", "hetro_var", ["w"])):
        for i, helper in enumerate(helpers):
            for j, coefficient in enumerate(["a", "b"]):
                assert names[int(blocks[block][i, j])] == (
                    f"{prefix}({coefficient}|{helper})")


def test_mle_column_is_on_the_reported_scale():
    data, spec = _build(_toy_data(), _spec(rdm_terms=["a:normal"], dispersion=1),
                        False, "nb")
    theta = np.array([0.4, 0.05, 0.1, np.log(0.2), np.log(0.5)])
    table = _report(theta, data, spec).set_index("Parameter")
    assert table.loc["sd(a)", "Estimate (MLE)"] == pytest.approx(0.2)
    assert table.loc["dispersion", "Estimate (MLE)"] == pytest.approx(0.5)
    # Only the fixed effects are shrunk.
    assert table.loc[["mean(a)", "sd(a)", "dispersion"], "Shrinkage"].abs().max() == 0


def test_unidentified_parameters_get_no_standard_error():
    """PARTE used to replace the missing SEs with 1/sqrt(ridge)."""
    frame = _toy_data()
    frame["f2"] = 2.0 * frame["f"]
    data, spec = _build(frame, _spec(fixed_terms=["f"], rdm_terms=["f2:normal"]),
                        False)
    table = _report(np.array([0.9, 0.02, 0.0, np.log(0.02)]), data, spec
                    ).set_index("Parameter")
    assert np.isnan(table.loc["mean(f2)", "Std.Err"])
    assert np.isnan(table.loc["mean(f2)", "p-value"])
    assert table.loc["mean(f2)", "Inference"] == "not identified"


@pytest.mark.parametrize("dist", ["normal", "lognormal", "triangular",
                                  "uniform", "neglognormal"])
@pytest.mark.parametrize("correlated", [True, False])
def test_random_coefficient_moments_match_simulated_draws(dist, correlated):
    key = "rdm_cor_terms" if correlated else "rdm_terms"
    data, spec = _build(_toy_data(), _spec(
        fixed_terms=[], **{key: ["a:normal", f"b:{dist}"]}), False)
    mean = np.array([0.3, -0.4])
    lower = np.array([[0.5, 0.0], [0.24, 0.32]])
    draws = np.random.default_rng(0).standard_normal((1, 2, 400_000))
    if correlated:
        packed = [np.log(0.5), 0.24, np.log(0.32)]
        theta = np.r_[0.2, mean, packed]
        logged = lower + np.diag(np.log(np.diag(lower)) - np.diag(lower))
        b = rp_draws_correlated(mean, logged, draws, ["normal", dist])[0]
    else:
        theta = np.r_[0.2, mean, np.log([0.5, 0.4])]
        b = rp_draws_independent(mean, np.log([0.5, 0.4]), draws,
                                 ["normal", dist])[0]
    effects = _report(theta, data, spec, se=np.full(len(theta), 0.1)).attrs["report"].random_effects
    value = effects.set_index("Parameter")["Estimate"]
    assert value["E(b)"] == pytest.approx(b[1].mean(), abs=4e-3)
    assert value["SD(b)"] == pytest.approx(b[1].std(), abs=4e-3)
    if correlated:
        assert value["Corr(b,a)"] == pytest.approx(0.6)


# --- GSE alignment ---------------------------------------------------------

def _gse_nll(frame, scores, **extra):
    manual = _spec(rdm_cor_terms=["a:normal", "b:normal"], gse_scores=scores,
                   **extra)
    data, spec = _build(frame, manual, True)
    theta = np.linspace(-0.2, 0.3, hpc.build_param_index(spec)["total_params"])
    return _nll(theta, data, spec)


def test_labelled_gse_scores_are_matched_by_site_and_coefficient():
    frame = _toy_data()
    expected = _gse_nll(frame, SCORES)
    labelled = pd.DataFrame(SCORES, columns=["a", "b"], index=np.arange(40))
    order = np.random.default_rng(2).permutation(40)
    shuffled = frame.set_index("id").loc[order].reset_index()
    assert _gse_nll(shuffled, labelled.loc[order[::-1], ["b", "a"]]
                    ) == pytest.approx(expected, rel=1e-12)
    # An array has no labels; unsorted data are flagged.
    with pytest.warns(RuntimeWarning, match="not sorted by site id"):
        _gse_nll(shuffled, SCORES)


@pytest.mark.parametrize("scores, extra, message", [
    (SCORES[:, :1], {}, "one column per random coefficient"),
    (SCORES[:30], {}, "30 rows"),
    (np.where(np.arange(40)[:, None] == 3, np.nan, SCORES), {}, "missing"),
    (SCORES, {"gse_random_vars": ["b", "a"]}, "order must match"),
    (pd.DataFrame(SCORES, columns=["a", "x"]), {}, "do not match"),
    (pd.DataFrame(SCORES[1:], columns=["a", "b"], index=range(1, 40)), {},
     "no row for 1 site"),
])
def test_misaligned_gse_scores_are_rejected(scores, extra, message):
    with pytest.raises(ValueError, match=message):
        _gse_nll(_toy_data(), scores, **extra)


def test_gse_scores_without_random_coefficients_are_rejected():
    with pytest.raises(ValueError, match="no random coefficients"):
        _build(_toy_data(), _spec(gse_scores=SCORES), True)


# --- estimate, save, reopen and print --------------------------------------

TRUTH = {"cor_mean(a)": 0.3, "cor_mean(b)": -0.2, "hetro(a|z)": 0.15,
         "hetro(b|z)": -0.1, "hetro_var(a|w)": 0.3, "hetro_var(b|w)": 0.0,
         "gse(a)": 0.25, "gse(b)": 0.15, "dispersion": 0.2}


def _combined_data(sites=400, years=5, seed=11):
    rng = np.random.default_rng(seed)
    z, w = rng.normal(2, 1, sites), rng.uniform(-1, 1, sites)
    scores = standardise_scores(rng.normal(size=(sites, 2)))
    lower = np.array([[0.4, 0.0], [0.21, 0.28]])          # SDs 0.40, 0.35; corr 0.6
    noise = (lower @ rng.normal(size=(2, sites))).T * np.exp(
        np.column_stack([0.3 * w, 0.0 * w]))
    effect = (np.array([0.3, -0.2]) + np.outer(z, [0.15, -0.1])
              + scores * [0.25, 0.15] + noise)
    row = np.repeat(np.arange(sites), years)
    a, b = rng.normal(size=(2, len(row)))
    mean = np.exp(0.7 + effect[row, 0] * a + effect[row, 1] * b)
    y = rng.poisson(mean * rng.gamma(1 / 0.2, 0.2, len(row)))
    return pd.DataFrame({"id": row, "a": a, "b": b, "z": z[row], "w": w[row],
                         "y": y}), scores


@pytest.fixture(scope="module")
def combined(tmp_path_factory):
    frame, scores = _combined_data()
    manual = RPStructuralSpec(["a", "b"], ["z"], ["w"], gse=True).to_manual_spec(
        correlated=True, dispersion=1, gse_scores=scores)
    builder = ep.ExperimentBuilder(frame, id_col="id", y_col="y")
    # No model argument: the family has to come from the specification.
    fit = builder.fit_manual_model(manual, R=200, continuous_de_warm_start=False)
    folder = tmp_path_factory.mktemp("fit")
    frame.to_csv(folder / "data.csv", index=False)
    return SimpleNamespace(fit=fit, frame=frame, manual=manual, folder=folder,
                           path=save_fit(fit, folder / "model.json"))


def test_combined_model_is_estimated_and_recovers_the_truth(combined):
    fit = combined.fit
    assert fit["spec"].model == "nb"
    assert fit["final_model"]["status"] == "ok"
    for name, truth in TRUTH.items():
        assert abs(fit["params"][name] - truth) < 4 * fit["bse"][name], name
        assert fit["bse"][name] < 0.2, name
    effects = fit["random_effects"].set_index("Parameter")
    for name, truth in (("SD(a)", 0.40), ("SD(b)", 0.35), ("Corr(b,a)", 0.6)):
        assert abs(effects.loc[name, "Estimate"] - truth) < (
            4 * effects.loc[name, "Std.Err"]), name
    assert fit["summary"]["num_parm"] == 13      # nothing dropped from the count


def test_standard_errors_match_the_raw_unit_information_matrix(combined):
    """The delta method against the inverse Hessian of a separate model."""
    fit, model = combined.fit, "nb"
    table = fit["coef_table"]
    data, spec = _build(combined.frame, combined.manual, False, model, R=200)
    theta = _to_optimiser_scale(table, table["Estimate_MLE"], model)
    objective = hpc.partial(hpc.mixed_model_loglik, data=data, spec=spec)
    hessian = np.asarray(hpc.jax.hessian(objective)(jnp.asarray(theta)))
    raw_se = np.sqrt(np.diag(np.linalg.inv(hessian)))
    expected = np.array([
        se * value if name in {"chol(a,a)", "chol(b,b)", "dispersion"} else se
        for name, se, value in zip(table["Parameter"], raw_se,
                                   table["Estimate_MLE"])])
    free = table["Parameter"] != "__INTERCEPT__"  # the only shrunk parameter
    np.testing.assert_allclose(table["Std.Err"][free], expected[free], rtol=0.01)


def test_report_gives_wald_tests_only_where_they_are_valid(combined):
    table = combined.fit["coef_table"].set_index("Parameter")
    effects = combined.fit["random_effects"].set_index("Parameter")
    for name in ("chol(a,a)", "chol(b,b)", "dispersion"):
        assert np.isfinite(table.loc[name, "Std.Err"])
        assert np.isnan(table.loc[name, "p-value"])
        assert table.loc[name, "Inference"] == "boundary"
    assert np.isnan(effects.loc[["SD(a)", "SD(b)"], "p-value"]).all()
    for name in ("cor_mean(a)", "hetro(a|z)", "hetro_var(a|w)", "gse(a)"):
        assert 0 <= table.loc[name, "p-value"] < 1
    text = repr(combined.fit)
    for label in (*TRUTH, "E(a)", "SD(a)", "SD(b)", "Corr(b,a)"):
        assert label in text, label


def test_saved_model_reopens_in_a_new_process(combined):
    script = textwrap.dedent("""
        import json, sys
        import numpy as np, pandas as pd
        import metacountregressor.experiment_package as ep
        from metacountregressor import load_fit, main_hpc as hpc
        fit = load_fit(sys.argv[1])
        record = fit["final_model"]
        data, spec = ep.build_model_from_manual_spec(
            df=pd.read_csv(sys.argv[2]), manual_spec=fit["manual_spec"],
            id_col="id", y_col="y", R=record["draws"]["R"])
        spec = hpc.replace(spec, model=record["model"])
        value = -float(hpc.mixed_model_loglik(
            hpc.jnp.asarray(record["raw_parameters"]), data, spec))
        print("RESULT" + json.dumps({"loglik": value, "text": repr(fit),
                                     "params": fit.params}))
    """)
    out = subprocess.run(
        [sys.executable, "-c", script, str(combined.path),
         str(combined.folder / "data.csv")],
        capture_output=True, text=True, check=True,
        cwd=Path(__file__).resolve().parents[1]).stdout
    reopened = json.loads(out.split("RESULT", 1)[1])
    fit = combined.fit
    assert reopened["loglik"] == pytest.approx(fit["summary"]["loglik"], rel=1e-9)
    assert reopened["text"] == repr(fit)
    assert reopened["params"] == pytest.approx(fit["params"])


def test_saved_record_keeps_raw_and_reported_values(combined):
    fit, saved = combined.fit, load_fit(combined.path)
    record = saved["final_model"]
    np.testing.assert_allclose(record["raw_parameters"],
                               np.asarray(fit["result"].params))
    names = record["parameter_names"]
    i = names.index("dispersion")
    assert np.exp(record["raw_parameters"][i]) == pytest.approx(
        saved["params"]["dispersion"])
    assert np.sqrt(record["covariance"][i, i]) == pytest.approx(
        saved["bse"]["dispersion"])
    pd.testing.assert_frame_equal(saved["random_effects"], fit["random_effects"])
    for key in ("loglik", "aic", "bic", "num_parm"):
        assert saved["summary"][key] == pytest.approx(fit["summary"][key])
    np.testing.assert_allclose(saved["manual_spec"]["gse_scores"],
                               combined.manual["gse_scores"])


# --- the search's own final refit ------------------------------------------

def _search(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame, _ = _combined_data(sites=80, years=3)
    builder = ep.ExperimentBuilder(frame, id_col="id", y_col="y")
    evaluator = builder.build_evaluator(
        variables=["a", "b", "z", "w"], R=30, default_roles=[1],
        fixed_override={"a": [3], "b": [3], "z": [5], "w": [9]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return builder.run(
            evaluator, algo="agds", max_iter=1, seed=0, pop_size=4,
            output_config=SearchOutputConfig(output_dir=str(tmp_path / "out"),
                                             experiment_name="t"))


def test_search_saves_the_refitted_model_it_prints(tmp_path, monkeypatch, capsys):
    fits = []
    original = hpc.refit_and_print
    monkeypatch.setattr(ep, "refit_and_print",
                        lambda *a: fits.append(1) or original(*a))
    result = _search(tmp_path, monkeypatch)
    printed = capsys.readouterr().out
    record = result["final_model"]
    assert record["status"] in {"ok", "not converged"}
    assert len(fits) == 1
    spec = record["manual_spec"]
    assert sorted(spec["rdm_cor_terms"]) == sorted(
        result["model_spec"]["rdm_cor_terms"])
    assert len(spec["rdm_cor_terms"]) == 2 and spec["hetro_in_means"] == ["z"]
    assert spec["hetro_in_variances"] == ["w"]

    saved = load_fit(result["saved_to"])
    assert repr(saved) == record["summary_text"]
    assert record["summary_text"] in printed
    text = next((tmp_path / "results").glob("agds_seed0*.txt")).read_text("utf-8")
    assert record["summary_text"] in text
    assert {"hetro(a|z)", "hetro_var(b|w)", "chol(b,a)"} <= set(saved["params"])
    assert saved["summary"]["loglik"] == pytest.approx(record["loglik"])


def test_failed_final_refit_leaves_no_model_behind(tmp_path, monkeypatch):
    def broken(*args):
        raise FloatingPointError("singular")

    monkeypatch.setattr(ep, "refit_and_print", broken)
    result = _search(tmp_path, monkeypatch)
    assert result["final_model"]["status"] == "failed"
    assert "singular" in result["final_model"]["error"]
    assert result["best_solution"] is not None            # the search survives
    assert not list(tmp_path.glob("results/*.txt"))
    with pytest.raises(ValueError, match="no model"):
        load_fit(result["saved_to"])
    with pytest.raises(ValueError, match="no fitted model"):
        save_fit(result, tmp_path / "model.json")
    assert not (tmp_path / "model.json").exists()
