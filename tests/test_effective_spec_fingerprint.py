"""Effective-spec fingerprint unit and real-decoder tests (PR #46)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from metacountregressor.search_fingerprint import (
    canonicalize_spec,
    effective_decision_fingerprint,
    score_is_failed,
    spec_fingerprint,
)


def _small_df():
    rng = np.random.default_rng(4)
    n = 24
    return pd.DataFrame(
        {
            "FREQ": rng.poisson(2.0, n),
            "AADT": rng.uniform(1000, 5000, n),
            "LENGTH": rng.uniform(0.2, 1.5, n),
            "X": rng.normal(size=n),
            "W": rng.normal(size=n),
        }
    )


def _legacy_cmf_objective():
    from metacountregressor.family_search import CMFMetaheuristicObjective

    return CMFMetaheuristicObjective(
        df=_small_df(), baseline_vars=["X"], local_vars=["W"], R=4
    )


def test_canonical_fingerprint_is_deterministic_and_order_insensitive():
    a = {
        "fixed_terms": ["b", "a"],
        "rdm_terms": ["x:normal"],
        "rdm_cor_terms": [],
        "grouped_terms": [],
        "hetro_in_means": [],
        "dispersion": 1.0,
        "latent_classes": 1,
    }
    b = {
        "latent_classes": 1,
        "dispersion": 1,
        "fixed_terms": ["a", "b"],
        "rdm_terms": ["x"],
        "rdm_cor_terms": [],
        "grouped_terms": [],
        "hetro_in_means": [],
    }
    fp_a = spec_fingerprint(a)
    fp_b = spec_fingerprint(b)
    assert fp_a == fp_b
    assert isinstance(fp_a, str) and len(fp_a) == 32
    assert fp_a == spec_fingerprint(a)
    assert canonicalize_spec(a)["dispersion"] == 1
    # Heterogeneity matters only when a random term exists.
    no_random = {
        "fixed_terms": ["a"],
        "rdm_terms": [],
        "rdm_cor_terms": [],
        "grouped_terms": [],
        "hetro_in_means": ["h"],
    }
    assert spec_fingerprint(no_random) == spec_fingerprint(
        {**no_random, "hetro_in_means": []}
    )
    assert fp_a != spec_fingerprint({**a, "hetro_in_means": ["h"]})


def test_fingerprint_covers_likelihood_fields_and_ignores_metadata():
    base = {
        "fixed_terms": ["x"],
        "rdm_terms": ["r:normal"],
        "rdm_cor_terms": [],
        "grouped_terms": [],
        "hetro_in_means": ["h"],
        "hetero_placeholder": [],
        "zi_terms": ["z"],
        "dispersion": 0,
        "latent_classes": 2,
        "model": "poisson",
    }
    fp = spec_fingerprint(base)
    assert fp != spec_fingerprint({**base, "dispersion": 1})
    assert fp != spec_fingerprint({**base, "model": "nb"})
    assert fp != spec_fingerprint({**base, "rdm_terms": ["r:lognormal"]})
    assert fp != spec_fingerprint({**base, "rdm_cor_terms": ["q:normal"]})
    assert fp != spec_fingerprint({**base, "hetro_in_means": ["other"]})
    assert fp != spec_fingerprint({**base, "zi_terms": []})
    assert fp != spec_fingerprint({**base, "latent_classes": 1})
    # Non-likelihood metadata must not perturb the structural fingerprint.
    assert fp == spec_fingerprint({**base, "metadata": {"note": "x"}})


def test_cmf_tier_equivalent_encodings_collapse_but_distributions_matter():
    a = {
        "upper": ["X", "W"],
        "lower": [],
        "rand_upper": [True, False],
        "rand_lower": [],
        "dist_upper": ["normal", "lognormal"],
        "dist_lower": [],
        "model": "poisson",
        "rho": 0.0,
    }
    # W is fixed, so its unused distribution is irrelevant; ordering is too.
    b = {
        "upper": ["W", "X"],
        "lower": [],
        "rand_upper": [False, True],
        "rand_lower": [],
        "dist_upper": ["triangular", "normal"],
        "dist_lower": [],
        "model": "poisson",
        "rho": 0.0,
    }
    assert spec_fingerprint(a) == spec_fingerprint(b)
    c = {**a, "dist_upper": ["lognormal", "lognormal"], "rand_upper": [True, True]}
    assert spec_fingerprint(a) != spec_fingerprint(c)
    # Active random distribution, model family and correlation rho all
    # enter cache identity.
    active = {
        **a,
        "rand_upper": [True, False],
        "dist_upper": ["normal", "lognormal"],
    }
    fp_active = spec_fingerprint(active)
    assert fp_active != spec_fingerprint(
        {**active, "dist_upper": ["lognormal", "lognormal"]}
    )
    assert fp_active != spec_fingerprint({**active, "model": "nb"})
    assert fp_active != spec_fingerprint({**active, "rho": 0.5})


def test_real_legacy_cmf_decoder_inactive_gene_change_has_same_fingerprint():
    obj = _legacy_cmf_objective()
    # [baseline_mask(X), local_mask(W), use_halton, model, rand_baseline, rand_local]
    v1 = np.array([1, 0, 1, 0, 1, 0], dtype=int)
    v2 = np.array([1, 0, 1, 0, 1, 1], dtype=int)
    spec1 = obj.decode_solution(v1)
    spec2 = obj.decode_solution(v2)
    assert spec1 != spec2  # inactive rand_local_all gene differs
    assert spec_fingerprint(spec1) == spec_fingerprint(spec2)
    # Halton/random-effects choices are likelihood-relevant.
    v3 = np.array([1, 0, 0, 0, 1, 0], dtype=int)
    assert spec_fingerprint(spec1) != spec_fingerprint(obj.decode_solution(v3))
    assert effective_decision_fingerprint(obj, v1) == spec_fingerprint(spec1)


def test_real_cmf_agds_decoder_inactive_distribution_is_ignored():
    from metacountregressor.cmf_agds_search import CMFAGDSObjective

    obj = CMFAGDSObjective(
        _small_df(),
        ["X", "W"],
        R=4,
        n_hops=0,
        allow_models=("poisson",),
        allow_dists=("normal", "lognormal"),
        allow_rho=(0.0,),
    )
    # K=2 layout: [inc_x, inc_w, up_x, up_w, lo_x, lo_w, model, rho]
    a = [1, 0, 1, 0, 0, 0, 1, 0]
    b = [1, 0, 1, 1, 0, 0, 1, 0]  # W inactive: upper slot irrelevant
    c = [1, 0, 2, 0, 0, 0, 1, 0]  # X becomes random-normal instead of fixed
    assert spec_fingerprint(obj.spec(a)) == spec_fingerprint(obj.spec(b))
    assert spec_fingerprint(obj.spec(a)) != spec_fingerprint(obj.spec(c))


def test_real_cmf_objective_reuses_fingerprint_cache_and_skips_second_fit(monkeypatch):
    import metacountregressor.GA_CMF_AADT_JAX as G

    calls = {"n": 0}

    def fake_eval(*args, **kwargs):
        calls["n"] += 1
        return 105.0, {
            "bic": 100.0,
            "n_insig": 1,
            "coefficients": {"alpha0": 0.1},
            "standard_errors": {"alpha0": 0.1},
            "p_values": {"alpha0": 0.3},
            "p_values_available": {"alpha0": True},
        }

    monkeypatch.setattr(G, "evaluate_model", fake_eval)
    obj = _legacy_cmf_objective()
    v1 = np.array([1, 0, 1, 0, 1, 0], dtype=int)
    v2 = np.array([1, 0, 1, 0, 1, 1], dtype=int)
    r1 = obj.get_fitness(v1)
    r2 = obj.get_fitness(v2)
    assert calls["n"] == 1
    assert r1["bic"] == r2["bic"]
    assert r2["layout"] == v2.tolist()
    assert len(obj.fingerprint_cache) == 1


def test_score_failure_detection_handles_scalar_vector_and_legacy_dict():
    assert score_is_failed(float("nan"))
    assert score_is_failed(1e12)
    assert score_is_failed(np.array([1.0, float("inf")]))
    assert score_is_failed({"bic": 1e12})
    assert score_is_failed({"bic": 5.0}, limit=1.0)
    assert not score_is_failed(np.array([1.0, 2.0]))
    assert not score_is_failed({"bic": 5.0})


def test_fingerprint_covers_transforms_hierarchy_exposure_and_interactions():
    base = {
        "fixed_terms": ["A", "B"],
        "rdm_terms": ["R:normal"],
        "transform_terms": ["A:log", "B:identity"],
        "exposure_terms": ["LENGTH"],
        "offset_terms": ["logAADT"],
        "interaction_terms": ["A:B"],
        "hierarchy_terms": ["A:B"],
        "class_fixed": [["A", "B"], ["A"]],
        "class_membership": [["M"], ["N"]],
        "dispersion": 0,
        "latent_classes": 2,
        "model": "nb",
        "metadata": {"ignored": True},
    }
    fp = spec_fingerprint(base)
    # Order of unordered term lists is irrelevant.
    permuted = {
        **base,
        "fixed_terms": ["B", "A"],
        "transform_terms": ["B:identity", "A:log"],
        "class_fixed": [["B", "A"], ["A"]],
    }
    assert spec_fingerprint(permuted) == fp
    for field, new_value in (
        ("transform_terms", ["A:sqrt", "B:identity"]),
        ("exposure_terms", ["OTHER"]),
        ("offset_terms", ["OTHER"]),
        ("interaction_terms", ["A:C"]),
        ("hierarchy_terms", ["B:A"]),
        ("class_fixed", [["A"], ["A", "B"]]),
        ("class_membership", [["OTHER"], ["N"]]),
        ("latent_classes", 1),
        ("model", "poisson"),
    ):
        assert spec_fingerprint({**base, field: new_value}) != fp


def test_delphos_effective_spec_ignores_inactive_terms_and_fixed_dist():
    from metacountregressor.copilot.delphos.env import state_effective_spec
    from metacountregressor.copilot.delphos.state import (
        CountModelState,
        ModelTerm,
        SearchSpace,
        VariableSpec,
    )

    space = SearchSpace(
        (
            VariableSpec(
                "X",
                (("identity", "x_id"), ("log", "x_log")),
                ("fixed", "random_ind"),
                allowed_distributions=("normal", "lognormal"),
            ),
            VariableSpec(
                "Y",
                (("identity", "y_id"),),
                ("excluded",),
            ),
        ),
        max_latent_classes=2,
        allow_dispersion=True,
        family="count",
    )
    base = CountModelState(
        terms=(
            ModelTerm("X", "log", "random_ind", "lognormal", "outcome", True),
            ModelTerm("Y", "identity", "excluded", "normal", "outcome", False,
                      outcome_class=2),
        ),
        dispersion=1,
        latent_classes=2,
        family="count",
    )
    same_inactive = CountModelState(
        terms=(
            ModelTerm("X", "log", "random_ind", "lognormal", "outcome", True),
            ModelTerm("Y", "identity", "excluded", "normal", "outcome", False,
                      outcome_class=0, membership_class=1),
        ),
        dispersion=1,
        latent_classes=2,
        family="count",
    )
    fp = spec_fingerprint(state_effective_spec(base, space))
    assert spec_fingerprint(state_effective_spec(same_inactive, space)) == fp
    # Active transform / distribution / dispersion / class count matter.
    changed_dist = base.with_term(0, distribution="normal")
    assert spec_fingerprint(state_effective_spec(changed_dist, space)) != fp
    changed_transform = base.with_term(0, transform="identity")
    assert spec_fingerprint(state_effective_spec(changed_transform, space)) != fp
    assert spec_fingerprint({
        **state_effective_spec(base, space), "dispersion": 0
    }) != fp
    assert spec_fingerprint({
        **state_effective_spec(base, space), "latent_classes": 1
    }) != fp
    # Fixed role ignores the unused random distribution gene.
    fixed_a = CountModelState(
        terms=(
            ModelTerm("X", "log", "fixed", "normal", "outcome", True),
            ModelTerm("Y", "identity", "excluded", "normal", "outcome", False),
        ),
        dispersion=0, latent_classes=1, family="count",
    )
    fixed_b = CountModelState(
        terms=(
            ModelTerm("X", "log", "fixed", "lognormal", "outcome", True),
            ModelTerm("Y", "identity", "excluded", "normal", "outcome", False),
        ),
        dispersion=0, latent_classes=1, family="count",
    )
    assert spec_fingerprint(state_effective_spec(fixed_a, space)) == (
        spec_fingerprint(state_effective_spec(fixed_b, space))
    )


def test_single_class_ignores_inactive_latent_class_and_membership_terms():
    base = {
        "fixed_terms": ["x"],
        "membership_terms": ["m"],
        "class_fixed": [["x"], []],
        "class_rdm_ind": [[], []],
        "class_rdm_cor": [[], []],
        "class_membership": [["m"], []],
        "dispersion": 0,
        "latent_classes": 1,
    }
    variant = {
        **base,
        "membership_terms": ["n", "m"],
        "class_fixed": [["x", "y"], ["z"]],
        "class_membership": [[], ["n"]],
    }
    assert spec_fingerprint(base) == spec_fingerprint(variant)
    assert spec_fingerprint({**base, "latent_classes": 2}) != spec_fingerprint(variant)


def test_legacy_objective_effective_spec_covers_transforms_distributions_roles():
    from metacountregressor.solution import ObjectiveFunction

    obj = object.__new__(ObjectiveFunction)
    obj._characteristics = 3
    obj._characteristics_names = ["A", "B", "C"]

    def vec(roles, dists, transforms, dispersion=0):
        return list(roles) + list(dists) + list(transforms) + [dispersion]

    def fp(roles, dists, transforms, dispersion=0):
        assert len(roles) == len(dists) == len(transforms) == 3
        return spec_fingerprint(
            obj.effective_spec(vec(roles, dists, transforms, dispersion))
        )

    # Transforms of random/correlated/grouped roles enter cache identity.
    for role in (2, 3, 4):
        base = fp([role, 0, 0], ["normal"] * 3, ["no"] * 3)
        transformed = fp([role, 0, 0], ["normal"] * 3, ["log", "no", "no"])
        assert base != transformed, role
    # Identity aliases collapse.
    aliases = [
        fp([2, 0, 0], ["normal"] * 3, [tr, "no", "no"])
        for tr in ("no", "nil", "identity", 0, 1)
    ]
    assert len(set(aliases)) == 1
    # Random distribution enters cache identity; aliases collapse.
    normal_fp = fp([2, 0, 0], ["normal", "normal", "normal"], ["no"] * 3)
    assert normal_fp == fp([2, 0, 0], ["n", "normal", "normal"], ["no"] * 3)
    assert normal_fp != fp(
        [2, 0, 0], ["triangular", "normal", "normal"], ["no"] * 3
    )
    assert fp(
        [2, 0, 0], ["ln_normal", "normal", "normal"], ["no"] * 3
    ) == fp([2, 0, 0], ["lognormal", "normal", "normal"], ["no"] * 3)

    # A single heterogeneity term is discarded by
    # define_selfs_fixed_rdm_cor; two heterogeneity terms matter with their
    # distributions/transforms when a random partner exists.
    with_random = fp([2, 0, 0], ["normal"] * 3, ["no"] * 3)
    one_hetro = fp([2, 5, 0], ["normal"] * 3, ["no"] * 3)
    assert one_hetro == with_random
    pair_a = fp([2, 5, 5], ["normal", "normal", "triangular"], ["no"] * 3)
    pair_b = fp([2, 5, 5], ["normal", "triangular", "normal"], ["no"] * 3)
    assert pair_a != pair_b
    pair_tr = fp([2, 5, 5], ["normal"] * 3, ["no", "log", "no"])
    pair_no = fp([2, 5, 5], ["normal"] * 3, ["no"] * 3)
    assert pair_no != pair_tr

    # Roles 6 and 9 are not read by the legacy likelihood and collapse.
    assert fp([1, 6, 0], ["normal"] * 3, ["no"] * 3) == fp(
        [1, 0, 0], ["normal"] * 3, ["no"] * 3
    )
    assert fp([1, 9, 0], ["normal"] * 3, ["no"] * 3) == fp(
        [1, 0, 0], ["normal"] * 3, ["no"] * 3
    )


def test_cmf_objective_does_not_cache_failed_ranking_penalties(monkeypatch):
    import metacountregressor.family_search as family_search
    import metacountregressor.GA_CMF_AADT_JAX as G

    calls = {"n": 0}

    def fake_eval(*args, **kwargs):
        calls["n"] += 1
        return 105.0, {
            "bic": 100.0,
            "n_insig": 1,
            "coefficients": {"alpha0": 0.1},
            "standard_errors": {"alpha0": 0.1},
            "p_values": {"alpha0": 0.3},
            "p_values_available": {"alpha0": True},
        }

    class PenaltyDecision:
        score = 1e12

        def as_dict(self):
            return {"score": self.score, "eligible": False}

    monkeypatch.setattr(G, "evaluate_model", fake_eval)
    monkeypatch.setattr(
        family_search,
        "evaluate_ranking",
        lambda *args, **kwargs: PenaltyDecision(),
    )
    obj = _legacy_cmf_objective()
    v1 = np.array([1, 0, 1, 0, 1, 0], dtype=int)
    v2 = np.array([1, 0, 1, 0, 1, 1], dtype=int)
    r1 = obj.get_fitness(v1)
    r2 = obj.get_fitness(v2)
    assert r1["bic"] == 1e12 and r2["bic"] == 1e12
    assert calls["n"] == 2  # finite penalty not reused from fingerprint cache
    assert obj.fingerprint_cache == {}
    assert obj._cache == {}


def test_search_context_does_not_adopt_tuple_valued_objective_cache():
    from metacountregressor.search_fingerprint import SearchContext

    obj = _legacy_cmf_objective()
    obj.fingerprint_cache["sentinel"] = (123.0, {"bic": 100.0})
    context = SearchContext(obj)
    assert context.cache_store is not obj.fingerprint_cache
    assert context.cache_store == {}


def test_latent_class_masks_beyond_active_classes_are_ignored():
    base = {
        "fixed_terms": ["a", "b"],
        "latent_classes": 2,
        "class_fixed": [["a", "b"], ["a"], ["unused"]],
        "class_membership": [["m"], ["unused_member"]],
        "dispersion": 0,
    }
    altered_unused = {
        **base,
        "class_fixed": [["a", "b"], ["a"], ["different"]],
        "class_membership": [["m"], ["other"]],
    }
    assert spec_fingerprint(base) == spec_fingerprint(altered_unused)
    altered_active = {
        **base,
        "class_fixed": [["a"], ["a", "b"], ["unused"]],
    }
    assert spec_fingerprint(base) != spec_fingerprint(altered_active)
