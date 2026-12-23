"""EXP-M01..EXP-M15 exposure handling audit tests.

All datasets are synthetic and seeded.  Tests call the actual production
MetaCountRegressor APIs (``ExperimentBuilder``, ``build_model_from_manual_spec``,
``mixed_model_loglik``, ``predict_model`` and ``CountModel``), with independent
oracles only for numerical cross-checking.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln

from metacountregressor import ExperimentBuilder, ModelConstraints
from metacountregressor.exposure_audit import (
    DEFAULT_EXPOSURE_POLICY,
    ExposureValidationError,
    compare_exposure_variants,
    diagnose_predictions,
    fit_exposure_model,
    independent_latent_mean,
    independent_nb2_loglik,
    independent_nb2_logpmf,
    independent_poisson_loglik,
    independent_poisson_logpmf,
    prepare_exposure_frame,
    replace_exposure_model,
    validate_log_offset,
    validate_raw_exposure,
)
from metacountregressor.family_search import terms_from_fit_result
from metacountregressor.main_hpc import (
    build_model_from_manual_spec,
    extract_offset,
    jnp,
    mixed_model_loglik,
    predict_model,
)
from metacountregressor.main_hpc_lc_patch import build_param_index
from metacountregressor.significance import RankingPolicy, evaluate, rank
from metacountregressor.significance import Candidate, Term


def _exposure_frame(
    *,
    seed: int = 0,
    n: int = 260,
    gamma: float = 1.0,
    family: str = "poisson",
    alpha: float = 0.5,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "ID": np.arange(n),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    frame["exposure"] = np.exp(rng.normal(0.0, 0.45, size=n))
    frame["log_exposure"] = np.log(frame["exposure"].to_numpy())
    eta = 0.4 + 0.45 * frame["x"].to_numpy() + gamma * frame["log_exposure"].to_numpy()
    mu = np.exp(eta)
    if family == "poisson":
        y = rng.poisson(mu)
    else:
        r = 1.0 / alpha
        probability = r / (r + mu)
        y = rng.negative_binomial(r, probability)
    frame["y"] = y.astype(float)
    return frame


def _manual_eta_from_model(model):
    Xf = np.asarray(model.data["Xf"])[:, 0, :]
    offset = np.asarray(model.data["offset"])[:, 0, 0]
    y = np.asarray(model.data["y"])[:, 0, 0]
    params = np.asarray(model.params, dtype=float)
    return y, Xf, offset, params


def _classes_from_latent_fit(model):
    """Independent class probabilities and per-class linear predictors."""

    data = model.data
    spec = model.spec
    params = np.asarray(model.params, dtype=float)
    pidx = build_param_index(spec)
    Xf = np.asarray(data["Xf"])
    offset = np.asarray(data["offset"])
    Kf = Xf.shape[2]
    C = int(spec.latent_classes)
    offsets = list(pidx["class_offsets"])
    lengths = list(pidx["class_K_base"])
    Xmem = np.asarray(data["Xmem"])
    K_mem = Xmem.shape[2]
    cm_idx = getattr(spec, "class_membership_idx", ())
    logits_cols = []
    for c in range(C - 1):
        goff = int(pidx["class_gamma_offsets"][c])
        gsize = int(pidx["class_gamma_sizes"][c])
        gamma = params[goff : goff + gsize]
        if cm_idx and c < len(cm_idx) and cm_idx[c]:
            z = Xmem[:, :, list(cm_idx[c])].mean(axis=1)
        elif K_mem > 0:
            z = Xmem.mean(axis=1)
        else:
            z = np.zeros((Xf.shape[0], 0))
        Z = np.concatenate([np.ones((Xf.shape[0], 1)), z], axis=1)
        logits_cols.append(Z @ gamma)
    logits = np.column_stack([np.zeros(Xf.shape[0]), *logits_cols])
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=1, keepdims=True)
    class_means = []
    class_etas = []
    offset_flat = offset[:, :, 0]
    for c in range(C):
        start = offsets[c]
        length = lengths[c]
        beta = params[start : start + length]
        # Class-specific fixed block is the leading Kf coefficients for
        # non-per-class-fixed models used in this fixture.
        eta = np.einsum("npk,k->np", Xf[:, :, :Kf], beta[:Kf]) + offset_flat
        class_etas.append(eta[:, 0] if eta.shape[1] == 1 else eta)
        class_means.append(np.exp(eta[:, 0] if eta.shape[1] == 1 else eta))
    return probs, np.stack(class_etas), np.stack(class_means)


@pytest.fixture(scope="module")
def latent_exposure_fixture():
    rng = np.random.default_rng(11)
    n = 90
    frame = pd.DataFrame(
        {
            "ID": np.arange(n),
            "x": rng.normal(size=n),
            "m": rng.normal(size=n),
        }
    )
    frame["exposure"] = np.exp(rng.normal(0.0, 0.4, size=n))
    log_exposure = np.log(frame["exposure"].to_numpy())
    p = 1.0 / (1.0 + np.exp(-1.5 * frame["m"].to_numpy()))
    cls = rng.binomial(1, p)
    eta = np.where(
        cls == 1,
        0.8 + 0.2 * frame["x"].to_numpy(),
        0.1 + 0.5 * frame["x"].to_numpy(),
    ) + 1.0 * log_exposure
    frame["y"] = rng.poisson(np.exp(eta)).astype(float)
    model = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="fixed_offset",
        exposure_col="exposure",
        membership_terms=["m"],
        latent_classes=2,
        R=1,
        fit_kwargs={"latent_fast_mode": True},
    )
    return frame, model


# ---------------------------------------------------------------------------
# EXP-M01..EXP-M05
# ---------------------------------------------------------------------------


def test_exp_m01_poisson_offset_matches_independent_oracle():
    frame = _exposure_frame(seed=1, n=300, gamma=1.0, family="poisson")
    model = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="fixed_offset",
        exposure_col="exposure",
        R=1,
    )
    y, Xf, offset, params = _manual_eta_from_model(model)
    eta = Xf @ params
    oracle_ll = independent_poisson_loglik(y, eta, offset)
    prod_ll = -float(mixed_model_loglik(jnp.asarray(params), model.data, model.spec))
    assert math.isfinite(oracle_ll)
    assert prod_ll == pytest.approx(oracle_ll, rel=1e-10, abs=1e-8)
    assert model.loglik == pytest.approx(oracle_ll, rel=1e-10, abs=1e-8)
    oracle_mu = np.exp(eta + offset)
    np.testing.assert_allclose(model.predict(frame), oracle_mu, rtol=1e-8, atol=1e-8)
    # Fixed offset is not an estimated coefficient.
    assert model.exposure_mode == "fixed_offset"
    assert model.offset_col is None
    assert model.derived_offset_col == "__log_exposure__"
    assert "__log_exposure__" not in model.coefficient_summary()


def test_exp_m02_nb2_offset_likelihood_dispersion_and_prediction_oracle():
    frame = _exposure_frame(seed=2, n=300, gamma=1.0, family="nb", alpha=0.6)
    model = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="nb",
        exposure_mode="fixed_offset",
        exposure_col="exposure",
        R=1,
    )
    y, Xf, offset, params = _manual_eta_from_model(model)
    beta = params[:-1]
    log_alpha = float(params[-1])
    eta = Xf @ beta
    oracle_ll = independent_nb2_loglik(y, eta, log_alpha, offset)
    prod_ll = -float(mixed_model_loglik(jnp.asarray(params), model.data, model.spec))
    assert prod_ll == pytest.approx(oracle_ll, rel=1e-9, abs=1e-7)
    assert model.loglik == pytest.approx(oracle_ll, rel=1e-9, abs=1e-7)
    assert math.isfinite(float(np.exp(log_alpha)))
    assert float(np.exp(log_alpha)) > 0.0
    pmf_oracle = independent_nb2_logpmf(y, eta, log_alpha, offset)
    alpha = float(np.exp(log_alpha))
    r = 1.0 / alpha
    mu = np.exp(eta + offset)
    expected_pmf = (
        gammaln(y + r)
        - gammaln(r)
        - gammaln(y + 1.0)
        + r * np.log(r / (r + mu))
        + y * np.log(mu / (r + mu))
    )
    np.testing.assert_allclose(pmf_oracle, expected_pmf, rtol=1e-10, atol=1e-10)
    assert math.isfinite(float(np.sum(pmf_oracle)))
    oracle_mu = np.exp(eta + offset)
    np.testing.assert_allclose(model.predict(frame), oracle_mu, rtol=1e-8, atol=1e-8)


def test_exp_m03_estimated_exposure_elasticity_recovers_known_coefficient():
    frame = _exposure_frame(seed=3, n=500, gamma=0.7, family="poisson")
    model = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="estimated",
        exposure_col="exposure",
        R=1,
    )
    coeffs = model.coefficient_summary()
    assert model.exposure_mode == "estimated"
    assert model.offset_col is None
    assert model.derived_offset_col is None
    assert "__log_exposure__" in coeffs
    assert coeffs["__log_exposure__"] == pytest.approx(0.7, abs=0.13)
    assert "__log_exposure__" not in (
        model.derived_offset_col or ""
    )
    # Estimated exposure term is a real estimated parameter with uncertainty.
    table = model.fit_result["coef_table"]
    row = table[table["Parameter"] == "__log_exposure__"].iloc[0]
    assert np.isfinite(float(row["StdErr_raw"]))
    assert float(row["StdErr_raw"]) > 0.0
    assert np.isfinite(float(row["p-value"]))
    assert model.bic > 0.0


def test_exp_m04_constrained_exposure_respects_declared_bounds():
    frame = _exposure_frame(seed=4, n=400, gamma=1.2, family="poisson")
    unconstrained = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="estimated",
        exposure_col="exposure",
        R=1,
    )
    assert unconstrained.coefficient_summary()["__log_exposure__"] > 0.7
    constrained = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="constrained",
        exposure_col="exposure",
        elasticity_bounds={"__log_exposure__": (0.25, 0.55)},
        R=1,
    )
    coeff = constrained.coefficient_summary()["__log_exposure__"]
    assert 0.25 - 1e-6 <= coeff <= 0.55 + 1e-6
    assert coeff == pytest.approx(0.55, abs=0.02)
    assert constrained.fit_result["coefficient_bounds"]["__log_exposure__"] == (0.25, 0.55)
    assert np.isfinite(constrained.loglik)
    with pytest.raises(ValueError, match="not a fixed-effect coefficient"):
        builder = ExperimentBuilder(
            df=frame, id_col="ID", y_col="y", offset_col="log_exposure"
        )
        builder.fit_manual_model(
            manual_spec={"fixed_terms": ["x"], "dispersion": 0, "model": "poisson"},
            model="poisson",
            R=1,
            print_report=False,
            continuous_de_warm_start=False,
            use_slsqp=False,
            coefficient_bounds={"not_a_term": (0.0, 1.0)},
        )


def test_exp_m05_latent_class_offset_applied_to_every_class_and_mixture(latent_exposure_fixture):
    frame, model = latent_exposure_fixture
    probs, class_etas, class_means = _classes_from_latent_fit(model)
    offset = np.asarray(model.data["offset"])[:, 0, 0]
    y = np.asarray(model.data["y"])[:, 0, 0]
    # Independent Poisson class log-likelihoods and mixture log-likelihood.
    class_logpmf = (
        y[None, :] * class_etas
        - np.exp(class_etas)
        - gammaln(y[None, :] + 1.0)
    )
    log_terms = class_logpmf + np.log(np.maximum(probs.T, 1e-300))
    max_log = log_terms.max(axis=0, keepdims=True)
    log_mix = max_log[0] + np.log(np.exp(log_terms - max_log).sum(axis=0))
    mix_logpmf = log_mix
    class_eta_no_offset = class_etas - offset[None, :]
    for c in range(class_etas.shape[0]):
        eta_c = class_eta_no_offset[c] + offset
        np.testing.assert_allclose(class_etas[c], eta_c)
    expected_mean = (probs.T * class_means).sum(axis=0)
    prediction = model.predict(frame)
    np.testing.assert_allclose(prediction, expected_mean, rtol=1e-8, atol=1e-8)
    prod_ll = -float(
        mixed_model_loglik(jnp.asarray(model.params), model.data, model.spec)
    )
    assert prod_ll == pytest.approx(float(np.sum(mix_logpmf)), rel=1e-9, abs=1e-7)
    # Offset is common to every class; doubling it multiplies every class mean
    # (and therefore the mixture mean) by 2 under the log link.
    data_doubled = dict(model.data)
    data_doubled["offset"] = jnp.asarray(np.asarray(model.data["offset"]) + np.log(2.0))
    pred_doubled = np.asarray(
        predict_model(
            jnp.asarray(model.params),
            data_doubled,
            model.spec,
            level="population",
        )
    )[:, 0]
    np.testing.assert_allclose(pred_doubled, 2.0 * prediction, rtol=1e-8, atol=1e-8)


# ---------------------------------------------------------------------------
# EXP-M06..EXP-M10
# ---------------------------------------------------------------------------


def test_exp_m06_analytical_gradients_match_finite_differences():
    import jax

    frame = _exposure_frame(seed=6, n=100, gamma=1.0, family="poisson")
    data, spec = build_model_from_manual_spec(
        frame.assign(log_exposure=frame["log_exposure"]),
        {"fixed_terms": ["x"], "dispersion": 0, "model": "poisson"},
        id_col="ID",
        y_col="y",
        offset_col="log_exposure",
        R=1,
        standardize=False,
    )
    p0 = np.array([0.2, 0.3, 0.0], dtype=float)
    for family in ("poisson", "nb"):
        if family == "nb":
            data_f, spec_f = build_model_from_manual_spec(
                frame,
                {"fixed_terms": ["x"], "dispersion": 1, "model": "nb"},
                id_col="ID",
                y_col="y",
                offset_col="log_exposure",
                R=1,
                standardize=False,
            )
            p = np.array([0.2, 0.3, -1.0], dtype=float)
        else:
            data_f, spec_f = data, spec
            p = p0
        objective = lambda q: mixed_model_loglik(jnp.asarray(q), data_f, spec_f)
        grad = np.asarray(jax.grad(objective)(jnp.asarray(p)), dtype=float)
        eps = 1e-6
        numeric = np.zeros_like(p)
        for i in range(len(p)):
            plus = p.copy()
            minus = p.copy()
            plus[i] += eps
            minus[i] -= eps
            numeric[i] = (
                float(objective(plus)) - float(objective(minus))
            ) / (2.0 * eps)
        rel = np.max(np.abs(grad - numeric) / np.maximum(1.0, np.abs(numeric)))
        assert rel <= 1e-5, (family, grad, numeric, rel)


def test_exp_m07_preprocessing_is_training_only_and_frozen():
    train = _exposure_frame(seed=7, n=170, gamma=0.6, family="poisson")
    test = _exposure_frame(seed=8, n=40, gamma=0.6, family="poisson")
    test["x"] = test["x"] * 50.0 + 100.0
    test["z"] = test["z"] * 20.0 - 50.0
    model = fit_exposure_model(
        train,
        "y",
        id_col="ID",
        features=["x", "z"],
        family="poisson",
        exposure_mode="estimated",
        exposure_col="exposure",
        R=1,
    )
    saved_scaler = dict(model.scaler)
    assert "x" in saved_scaler and "z" in saved_scaler
    assert "__log_exposure__" not in saved_scaler
    from metacountregressor.exposure_audit import apply_scaler, compute_scaler

    expected_scaler = compute_scaler(train, ["x", "z"])
    assert saved_scaler == pytest.approx(expected_scaler)
    pred_before = model.predict(test)
    # Mutating held-out outcomes/exposures must not change fitted transforms.
    changed = test.copy()
    changed["y"] = changed["y"] * 0.0 + 999
    pred_changed = model.predict(changed)
    np.testing.assert_allclose(pred_before, pred_changed, rtol=0, atol=0)
    # Prediction applies the frozen training scaler, not a new test scaler.
    transformed = apply_scaler(test, saved_scaler)
    Xf = np.column_stack(
        [
            np.ones(len(test)),
            transformed["x"].to_numpy(dtype=float),
            transformed["z"].to_numpy(dtype=float),
            np.log(test["exposure"].to_numpy(dtype=float)),
        ]
    )
    expected = np.exp(Xf @ model.params)
    np.testing.assert_allclose(pred_before, expected, rtol=1e-8, atol=1e-8)
    assert model.scaler == pytest.approx(saved_scaler)


def test_exp_m08_fit_predict_exposure_semantics_consistent_out_of_sample():
    train = _exposure_frame(seed=9, n=240, gamma=1.0, family="poisson")
    fixed = fit_exposure_model(
        train,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="fixed_offset",
        exposure_col="exposure",
        R=1,
    )
    estimated_train = _exposure_frame(seed=10, n=240, gamma=0.5, family="poisson")
    estimated = fit_exposure_model(
        estimated_train,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="estimated",
        exposure_col="exposure",
        R=1,
    )
    new = pd.DataFrame(
        {
            "ID": np.arange(1000, 1007),
            "x": np.array([0.1, -0.2, 0.4, 1.0, -1.0, 0.0, 0.3]),
            "exposure": np.array([0.02, 0.5, 1.0, 2.5, 10.0, 0.15, 4.0]),
        }
    )
    fixed_pred = fixed.predict(new)
    estimated_pred = estimated.predict(new)
    from metacountregressor.exposure_audit import apply_scaler

    fixed_scaled = apply_scaler(new, dict(fixed.scaler))
    Xf_fixed = np.column_stack(
        [np.ones(len(new)), fixed_scaled["x"].to_numpy(dtype=float)]
    )
    expected_fixed = np.exp(Xf_fixed @ fixed.params + np.log(new["exposure"].to_numpy()))
    np.testing.assert_allclose(fixed_pred, expected_fixed, rtol=1e-8, atol=1e-8)
    est_scaled = apply_scaler(new, dict(estimated.scaler))
    Xf_est = np.column_stack(
        [
            np.ones(len(new)),
            est_scaled["x"].to_numpy(dtype=float),
            np.log(new["exposure"].to_numpy()),
        ]
    )
    expected_est = np.exp(Xf_est @ estimated.params)
    np.testing.assert_allclose(estimated_pred, expected_est, rtol=1e-8, atol=1e-8)
    doubled = new.copy()
    doubled["exposure"] = doubled["exposure"] * 2.0
    np.testing.assert_allclose(fixed.predict(doubled), fixed_pred * 2.0, rtol=1e-8)
    elasticity = estimated.coefficient_summary()["__log_exposure__"]
    np.testing.assert_allclose(
        estimated.predict(doubled), estimated_pred * (2.0 ** elasticity), rtol=1e-8
    )
    # Semantics are not interchangeable.
    assert not np.allclose(fixed_pred, estimated_pred)


def _run_count_search(frame, *, mode: str, variables, offset_col, max_iter=1):
    builder = ExperimentBuilder(
        df=frame,
        id_col="ID",
        y_col="y",
        offset_col=offset_col,
    )
    constraints = (
        ModelConstraints()
        .force_fixed(*variables)
        .force_include(*variables)
    )
    evaluator = builder.build_evaluator(
        variables=list(variables),
        constraints=constraints,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=1,
    )
    result = builder.run(
        evaluator=evaluator,
        algo="sa",
        max_iter=max_iter,
        n_starts=1,
        seed=1,
        refit=False,
    )
    return result, builder


def test_exp_m09_production_search_selects_offset_or_estimated_elasticity():
    offset_frame = _exposure_frame(seed=91, n=150, gamma=1.0, family="poisson")
    offset_result, _ = _run_count_search(
        offset_frame,
        mode="fixed_offset",
        variables=["x"],
        offset_col="log_exposure",
    )
    estimated_result, _ = _run_count_search(
        offset_frame,
        mode="estimated",
        variables=["x", "log_exposure"],
        offset_col=None,
    )
    assert offset_result["model_spec"]["fixed_terms"] == ["x"]
    assert estimated_result["model_spec"]["fixed_terms"] == ["x", "log_exposure"]
    assert float(offset_result["best_score"]) < float(estimated_result["best_score"])
    assert offset_result["model_spec"].get("dispersion", 0) in (0, 1)
    # Distinct fixture where exposure elasticity is genuinely not 1: the
    # estimated-elasticity model is selected by the configured BIC objective.
    estimated_frame = _exposure_frame(seed=92, n=240, gamma=0.35, family="poisson")
    fixed_bad, _ = _run_count_search(
        estimated_frame,
        mode="fixed_offset",
        variables=["x"],
        offset_col="log_exposure",
    )
    estimated_good, _ = _run_count_search(
        estimated_frame,
        mode="estimated",
        variables=["x", "log_exposure"],
        offset_col=None,
    )
    assert float(estimated_good["best_score"]) < float(fixed_bad["best_score"])


def test_exp_m10_significance_ranking_excludes_offset_and_penalizes_estimated_terms():
    frame = _exposure_frame(seed=93, n=180, gamma=1.0, family="poisson")
    # Production count search with a fixed offset and an irrelevant covariate.
    builder = ExperimentBuilder(
        df=frame, id_col="ID", y_col="y", offset_col="log_exposure"
    )
    constraints = ModelConstraints().force_fixed("x", "noise").force_include("x", "noise")
    evaluator = builder.build_evaluator(
        variables=["x", "noise"],
        constraints=constraints,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=1,
    )
    result = builder.run(
        evaluator=evaluator,
        algo="sa",
        max_iter=1,
        n_starts=1,
        seed=1,
        refit=False,
        ranking_policy=RankingPolicy(mode="significance_penalized", penalty_per_term=5.0),
        ranking_max_candidates=2,
    )
    ranking = result["significance_ranking"]
    assert ranking["offset_excluded_from_terms"] == "log_exposure"
    assert ranking["winner_eligible"] is True
    for decision in ranking["ranked"]:
        names = [term["name"] for term in decision["terms"]]
        assert "log_exposure" not in names
        assert "__log_exposure__" not in names
    assert result["fit_result"] is not None
    # Estimated elasticity is an ordinary term: uncertainty and penalty apply.
    estimated_frame = _exposure_frame(seed=94, n=240, gamma=0.5, family="poisson")
    estimated = fit_exposure_model(
        estimated_frame.assign(noise=estimated_frame["noise"]),
        "y",
        id_col="ID",
        features=["x", "noise"],
        family="poisson",
        exposure_mode="estimated",
        exposure_col="exposure",
        R=1,
    )
    terms = terms_from_fit_result(estimated.fit_result)
    by_name = {term.name: term for term in terms}
    assert "__log_exposure__" in by_name
    assert "__log_exposure__" not in by_name or by_name["__log_exposure__"].se > 0
    candidate = Candidate(
        id="estimated",
        bic=estimated.bic,
        terms=terms,
        refit_ok=True,
    )
    policy = RankingPolicy(mode="significance_penalized", penalty_per_term=5.0)
    decision = evaluate(candidate, policy)
    assert decision.eligible
    # The fixed offset is not a term in the fixed-offset model, so it cannot
    # be penalized even if a strong penalty is configured.
    fixed = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x", "noise"],
        family="poisson",
        exposure_mode="fixed_offset",
        exposure_col="exposure",
        R=1,
    )
    fixed_terms = terms_from_fit_result(fixed.fit_result)
    assert all(t.name not in {"log_exposure", "__log_exposure__"} for t in fixed_terms)
    strong = evaluate(
        Candidate(id="fixed", bic=fixed.bic, terms=fixed_terms, refit_ok=True),
        RankingPolicy(mode="significance_penalized", penalty_per_term=100.0),
    )
    assert strong.eligible
    assert strong.score >= fixed.bic


# ---------------------------------------------------------------------------
# EXP-M11..EXP-M15
# ---------------------------------------------------------------------------


def test_exp_m11_extreme_prediction_and_sse_concentration_diagnostics():
    y = np.array([0.0] * 19 + [2.0])
    pred = np.array([1.0] * 19 + [1000.0])
    ids = np.arange(100, 120)
    exposure = np.array([1.0] * 19 + [500.0])
    report = diagnose_predictions(
        y,
        pred,
        exposure=exposure,
        row_ids=ids,
        training_exposure_range=(0.1, 5.0),
        top_k=3,
    )
    assert report["max_prediction"] == pytest.approx(1000.0)  # not clipped
    assert report["largest_sse_row_id"] == 119
    assert report["largest_sse_share"] > 0.99
    assert report["sse_concentrated"] is True
    assert report["exposure"]["n_out_of_range"] == 1
    assert report["exposure"]["out_of_range_rows"] == [119]
    assert len(report["top_sse_rows"]) == 3
    # Non-finite predictions are reported, not replaced.
    report_nonfinite = diagnose_predictions([0.0, 1.0], [1.0, np.inf], row_ids=["a", "b"])
    assert report_nonfinite["n_nonfinite_predictions"] == 1
    # A production fitted model's diagnostics detect a held-out extreme row.
    frame = _exposure_frame(seed=11, n=120, gamma=1.0, family="poisson")
    model = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="fixed_offset",
        exposure_col="exposure",
        R=1,
    )
    extreme = frame.head(5).copy()
    lo, hi = model.training_exposure_range
    extreme["exposure"] = [
        lo + 0.1 * (hi - lo),
        lo + 0.3 * (hi - lo),
        lo + 0.5 * (hi - lo),
        lo + 0.8 * (hi - lo),
        500.0,
    ]
    predicted = model.predict(extreme)
    assert np.isfinite(predicted).all()
    diag = model.diagnose(extreme, y_pred=predicted)
    assert diag["max_prediction"] >= float(np.max(predicted))
    assert diag["exposure"]["n_out_of_range"] == 1
    assert diag["largest_sse_row_id"] in extreme["ID"].tolist()


def test_exp_m12_production_model_replacement_reproduces_predictions_and_metadata():
    frame = _exposure_frame(seed=12, n=200, gamma=0.55, family="poisson")
    model = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="estimated",
        exposure_col="exposure",
        R=1,
    )
    before = model.predict(frame.head(20))
    metadata_before = dict(model.metadata)
    replacement = replace_exposure_model(model)
    after = replacement.predict(frame.head(20))
    np.testing.assert_allclose(before, after, rtol=1e-8, atol=1e-8)
    assert replacement.exposure_mode == model.exposure_mode
    assert replacement.exposure_col == model.exposure_col
    assert replacement.derived_offset_col == model.derived_offset_col
    assert replacement.metadata["estimated_exposure_term"] == model.metadata["estimated_exposure_term"]
    assert replacement.manual_spec == model.manual_spec
    assert replacement.scaler == pytest.approx(dict(model.scaler))
    assert replacement.loglik == pytest.approx(model.loglik, rel=1e-7, abs=1e-7)
    # Supplying an explicit production refit result also preserves metadata.
    replacement2 = replace_exposure_model(model, model.fit_result)
    np.testing.assert_allclose(replacement2.predict(frame.head(20)), before, rtol=1e-8, atol=1e-8)
    # Fixed-offset replacement too.
    fixed = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="fixed_offset",
        exposure_col="exposure",
        R=1,
    )
    fp_before = fixed.predict(frame.head(20))
    fp_replaced = replace_exposure_model(fixed)
    np.testing.assert_allclose(fp_replaced.predict(frame.head(20)), fp_before, rtol=1e-8, atol=1e-8)
    assert fp_replaced.derived_offset_col == "__log_exposure__"


def test_exp_m13_input_and_numerical_exposure_validation_policy():
    frame = _exposure_frame(seed=13, n=100, gamma=1.0, family="poisson")
    for bad in (0.0, -1.0, np.nan, np.inf, "bad"):
        values = np.array([1.0, 2.0, bad], dtype=object)
        with pytest.raises(ExposureValidationError):
            validate_raw_exposure(values, name="exposure")
    with pytest.raises(ExposureValidationError, match="missing"):
        validate_log_offset([0.0, np.nan], name="log_exposure")
    with pytest.raises(ExposureValidationError, match="non-finite"):
        validate_log_offset([0.0, np.inf], name="log_exposure")
    # Negative finite log-offsets are mathematically valid (small exposure).
    assert validate_log_offset([-2.0, 0.5], name="log_exposure").tolist() == [-2.0, 0.5]
    with pytest.raises(ExposureValidationError, match="not both"):
        prepare_exposure_frame(
            frame, exposure_col="exposure", offset_col="log_exposure"
        )
    bad_frame = frame.copy()
    bad_frame.loc[0, "exposure"] = 0.0
    with pytest.raises(ExposureValidationError, match="strictly positive"):
        fit_exposure_model(
            bad_frame,
            "y",
            id_col="ID",
            features=["x"],
            family="poisson",
            exposure_mode="fixed_offset",
            exposure_col="exposure",
            R=1,
        )
    missing_offset = frame.copy()
    missing_offset.loc[0, "log_exposure"] = np.nan
    with pytest.raises(ValueError, match="missing|finite"):
        extract_offset(missing_offset, "ID", "log_exposure")
    nonfinite_offset = frame.copy()
    nonfinite_offset.loc[0, "log_exposure"] = np.inf
    with pytest.raises(ValueError, match="non-finite|finite"):
        extract_offset(nonfinite_offset, "ID", "log_exposure")
    # Extreme but finite exposures are allowed at fit time; predictions report
    # overflow explicitly rather than silently clipping.
    extreme = frame.head(5).copy()
    model = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="fixed_offset",
        exposure_col="exposure",
        R=1,
    )
    extreme["log_exposure"] = 20.0
    extreme["exposure"] = np.exp(20.0)
    pred = model.predict(extreme)
    assert np.isfinite(pred).all()
    extreme_overflow = extreme.copy()
    extreme_overflow["log_exposure"] = 800.0
    extreme_overflow["exposure"] = np.inf
    # Raw exposure inf is rejected at validation time instead of overflowing.
    with pytest.raises(ExposureValidationError):
        model.predict(extreme_overflow)
    # A finite offset far outside the training range is accepted by the
    # likelihood (which has an internal linear-predictor clip) but a prediction
    # that would overflow fails closed with a clear error.
    extreme_offset = np.full(len(frame.head(5)), 800.0)
    with pytest.raises(ExposureValidationError, match="non-finite|overflow"):
        model.predict(extreme.head(5), offset=extreme_offset)
    # A model parameterised directly by a precomputed log-offset accepts a
    # finite extreme offset at validation time and also fails closed on
    # prediction overflow instead of returning inf.
    offset_model = fit_exposure_model(
        frame,
        "y",
        id_col="ID",
        features=["x"],
        family="poisson",
        exposure_mode="fixed_offset",
        offset_col="log_exposure",
        R=1,
    )
    extreme_offset_frame = frame.head(5).copy()
    extreme_offset_frame["log_exposure"] = 800.0
    with pytest.raises(ExposureValidationError, match="non-finite|overflow"):
        offset_model.predict(extreme_offset_frame)
    assert dict(DEFAULT_EXPOSURE_POLICY)["prediction"].startswith("no clipping")


def test_exp_m14_em_convergence_diagnostics_and_failed_fit_exclusion(latent_exposure_fixture):
    frame, model = latent_exposure_fixture
    em = model.fit_result.get("em_diagnostics")
    assert em is not None
    assert isinstance(em["attempts"], list) and em["attempts"]
    first = em["attempts"][0]
    for key in (
        "em_trace_available",
        "em_iterations",
        "em_final_delta_ll",
        "em_converged",
        "em_cap_hit",
        "em_class_shares",
        "em_run_error",
    ):
        assert key in first
    assert first["em_iterations"] >= 1
    assert np.isfinite(float(first["em_final_delta_ll"]))
    assert first["em_class_shares"]
    assert abs(sum(first["em_class_shares"]) - 1.0) < 1e-3
    # A direct EM trace with a tiny cap records a cap hit.
    from metacountregressor.main_hpc import fit_em

    data = model.data
    spec = model.spec
    init = np.asarray(model.params, dtype=float)
    em_out = fit_em(
        init_params=init,
        data=data,
        spec=spec,
        max_iter=1,
        tol=1e-12,
        verbose=False,
        return_trace=True,
    )
    assert isinstance(em_out, tuple) and len(em_out) == 2
    _params, trace = em_out
    assert len(trace) == 1
    assert trace[0][4] >= 0.0
    # Failed or non-converged candidates cannot silently win significance-aware
    # selection: the existing ranking layer rejects refit_ok=False candidates.
    good = Candidate(
        id="good",
        bic=200.0,
        terms=(Term(name="x", estimate=1.0, se=0.1, p_value=0.001),),
        refit_ok=True,
    )
    failed = Candidate(
        id="failed",
        bic=100.0,
        terms=(Term(name="x", estimate=1.0, se=0.1, p_value=0.001),),
        refit_ok=False,
    )
    policy = RankingPolicy(mode="significance_constrained")
    ordered = rank([good, failed], policy, final=True)
    assert [d.candidate.id for d in ordered] == ["good", "failed"]
    assert ordered[0].eligible and not ordered[1].eligible
    assert "refit" in ordered[1].reason.lower()


def test_exp_m15_end_to_end_production_search_ranking_replacement_and_holdout():
    train = _exposure_frame(seed=15, n=220, gamma=1.0, family="poisson")
    holdout = _exposure_frame(seed=16, n=70, gamma=1.0, family="poisson")
    builder = ExperimentBuilder(
        df=train, id_col="ID", y_col="y", offset_col="log_exposure"
    )
    constraints = ModelConstraints().force_fixed("x", "noise").force_include("x", "noise")
    evaluator = builder.build_evaluator(
        variables=["x", "noise"],
        constraints=constraints,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=1,
    )
    result = builder.run(
        evaluator=evaluator,
        algo="sa",
        max_iter=1,
        n_starts=1,
        seed=1,
        refit=False,
        ranking_policy="significance_penalized",
        ranking_max_candidates=2,
    )
    assert result["model_spec"] is not None
    assert result["model_spec"].get("dispersion", 0) in (0, 1)
    selected_family = (
        "nb" if int(result["model_spec"].get("dispersion", 0)) else "poisson"
    )
    fit = builder.fit_manual_model(
        manual_spec=result["model_spec"],
        model=selected_family,
        R=1,
        print_report=False,
        continuous_de_warm_start=False,
        use_slsqp=False,
    )
    assert np.isfinite(float(fit["summary"].get("loglik", float("nan"))))
    assert "log_exposure" not in [t.name for t in terms_from_fit_result(fit)]
    # Held-out prediction through the production exposure helper and
    # replacement path.
    model = fit_exposure_model(
        train,
        "y",
        id_col="ID",
        features=["x", "noise"],
        family="poisson",
        exposure_mode="fixed_offset",
        exposure_col="exposure",
        R=1,
    )
    pred = model.predict(holdout)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    y_hold = holdout["y"].to_numpy(dtype=float)
    oracle_loglik = independent_poisson_loglik(
        y_hold,
        np.log(np.maximum(pred, 1e-12)) - holdout["log_exposure"].to_numpy(),
        holdout["log_exposure"].to_numpy(),
    )
    assert np.isfinite(oracle_loglik)
    mae = float(np.mean(np.abs(pred - y_hold)))
    assert math.isfinite(mae)
    replacement = replace_exposure_model(model)
    np.testing.assert_allclose(
        replacement.predict(holdout), pred, rtol=1e-8, atol=1e-8
    )
    replacement_explicit = replace_exposure_model(model, model.fit_result)
    np.testing.assert_allclose(
        replacement_explicit.predict(holdout), pred, rtol=1e-8, atol=1e-8
    )
    assert replacement.metadata["exposure_mode"] == "fixed_offset"
