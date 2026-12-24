"""Site-level variables in panels where sites have different numbers of years.

Short panels are padded with rows of zeros.  Site-level variables (helpers for
the means and variances of random coefficients, GSE columns, and class
membership) are averaged over a site's years, and must ignore that padding.

The reference is that a site's likelihood cannot depend on how many years
*other* sites have: each site must get the same value from the full panel as
from a balanced panel holding only the sites with equally many years.
"""
import numpy as np
import pandas as pd
import pytest

import metacountregressor.experiment_package as ep
from metacountregressor import main_hpc as hpc
from metacountregressor.main_hpc_lc_patch import compute_lc_posteriors

jnp = hpc.jnp
SITES, R = 24, 30
YEARS = 1 + np.arange(SITES) % 3


def _frame(seed=4):
    rng = np.random.default_rng(seed)
    row = np.repeat(np.arange(SITES), YEARS)
    n = len(row)
    return pd.DataFrame({
        "id": row, "f": rng.normal(size=n), "a": rng.normal(size=n),
        "b": rng.normal(size=n),
        # z is constant within a site; w, g1, g2 and m vary over the years.
        "z": rng.normal(3, 1, SITES)[row], "w": rng.normal(2, 1, n),
        "g1": rng.normal(1, 1, n), "g2": rng.normal(-1, 1, n),
        "m": rng.normal(4, 1, n), "y": rng.poisson(2, n)})


def _manual(**changes):
    return {**dict(fixed_terms=["f"], rdm_terms=[], rdm_cor_terms=[],
                   grouped_terms=[], hetro_in_means=[], hetro_in_variances=[],
                   zi_terms=[], membership_terms=[], dispersion=0,
                   latent_classes=1), **changes}


DRAWS = np.random.default_rng(9).standard_normal((SITES, 2, R))


def _model(frame, manual, sites):
    kinds = {"rdm_terms": "draws_ind", "rdm_cor_terms": "draws_cor"}
    draws = {name: DRAWS[sites, :len(manual[key])]
             for key, name in kinds.items() if manual[key]}
    return hpc.build_model_from_manual_spec(
        frame[frame["id"].isin(sites)], manual, id_col="id", y_col="y", R=R,
        standardize=False, **draws)


def _per_group(manual, evaluate):
    """``evaluate`` on the full panel, and on each balanced group of sites."""
    frame, everyone = _frame(), np.arange(SITES)
    data, spec = _model(frame, manual, everyone)
    theta = jnp.asarray(np.random.default_rng(6).uniform(
        -0.2, 0.3, hpc.build_param_index(spec)["total_params"]))
    full = np.asarray(evaluate(theta, data, spec))
    expected = np.empty_like(full)
    for years in (1, 2, 3):
        sites = everyone[YEARS == years]
        expected[sites] = np.asarray(
            evaluate(theta, *_model(frame, manual, sites)))
    return full, expected


def _site_loglik(theta, data, spec):
    return hpc.mixed_model_loglik(theta, data, spec, indivi=True)


RANDOM = {"independent": dict(rdm_terms=["a:normal", "b:triangular"]),
          "correlated": dict(rdm_cor_terms=["a:normal", "b:normal"])}


@pytest.mark.parametrize("structure", RANDOM)
@pytest.mark.parametrize("helpers", [
    dict(hetro_in_means=["z", "w"]), dict(hetro_in_variances=["w"]),
    dict(gse_cols=["g1", "g2"])], ids=["means", "variances", "gse"])
def test_site_likelihood_does_not_depend_on_other_sites_years(structure, helpers):
    full, expected = _per_group(_manual(**RANDOM[structure], **helpers),
                                _site_loglik)
    np.testing.assert_allclose(full, expected, rtol=1e-10)


@pytest.mark.parametrize("evaluate", [
    _site_loglik,
    lambda *a: compute_lc_posteriors(*a)[1],
    hpc._prediction_class_weights,
], ids=["likelihood", "log prior", "prediction weights"])
def test_class_membership_ignores_padding(evaluate):
    manual = _manual(membership_terms=["m"], latent_classes=2)
    full, expected = _per_group(manual, evaluate)
    np.testing.assert_allclose(full, expected, rtol=1e-10)


def test_reported_class_probabilities_ignore_padding():
    frame = _frame()
    data, spec = _model(frame, _manual(membership_terms=["m"], latent_classes=2),
                        np.arange(SITES))
    theta = np.linspace(-0.3, 0.4, hpc.build_param_index(spec)["total_params"])
    fit = {"spec": spec, "data": data,
           "result": type("Result", (), {"params": theta})}
    table = ep.ExperimentBuilder(frame, id_col="id", y_col="y"
                                 ).compute_latent_class_probabilities(fit)
    logit = theta[-2] + theta[-1] * frame.groupby("id")["m"].mean().to_numpy()
    np.testing.assert_allclose(table["class_2_prob"], 1 / (1 + np.exp(-logit)))


def test_survival_class_membership_ignores_padding():
    from metacountregressor.survival_models import survival_mixed_model_loglik

    def evaluate(_, data, spec):
        data = {**data, "event": data["mask"], "y": data["y"] + 1.0}
        spec = hpc.replace(spec, model="weibull")
        size = hpc.build_param_index(hpc.replace(spec, latent_classes=1))
        theta = jnp.linspace(-0.2, 0.3, 2 * size["total_params"] + 2)
        return survival_mixed_model_loglik(theta, data, spec, "weibull", indivi=True)

    full, expected = _per_group(
        _manual(membership_terms=["m"], latent_classes=2), evaluate)
    np.testing.assert_allclose(full, expected, rtol=1e-10)


def test_numba_engine_averages_over_observed_years_only():
    pytest.importorskip("numba")
    from metacountregressor import numba_rp

    frame = _frame()
    means = frame.groupby("id")[["z", "w", "g1", "g2", "m"]].mean()
    engine = numba_rp.NumbaRandomCountEvaluator(
        frame, "id", "y", ["f", "a", "b"], {}, {}, R=R)
    manual = _manual(rdm_terms=["a:normal", "b:normal"], hetro_in_means=["z"],
                     hetro_in_variances=["w"], gse_cols=["g1", "g2"])
    arrays = engine._build_arrays(manual)
    np.testing.assert_allclose(arrays[4], means[["z"]])
    np.testing.assert_allclose(arrays[5], means[["w"]])
    np.testing.assert_allclose(arrays[6], means[["g1", "g2"]])
    classes = engine._build_lc_arrays({**manual, "latent_classes": 2,
                                       "membership_terms": ["m"]})
    np.testing.assert_allclose(classes["Xmem_m"], means[["m"]])
