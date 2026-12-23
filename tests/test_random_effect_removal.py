"""A09 / P0.3: removing random effects deletes their spec and parameters.

Checks evaluator decoding for random and heterogeneous roles and fits the
production random-slope model against the reduced fixed-effects model.
"""

import numpy as np
import pandas as pd

from metacountregressor import ExperimentBuilder, ModelConstraints


def test_a09_random_and_hetero_roles_are_removed_from_spec_and_fit():
    rng = np.random.default_rng(8)
    n = 70
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    h = rng.normal(size=n)
    y = rng.poisson(np.exp(0.2 + 0.4 * x + 0.3 * z))
    frame = pd.DataFrame(
        {"ID": np.arange(n), "Y": y, "x": x, "z": z, "h": h}
    )
    builder = ExperimentBuilder(df=frame, id_col="ID", y_col="Y")

    constraints = ModelConstraints()
    constraints.set_roles("x", [0, 1, 2])
    constraints.set_roles("z", [0, 1, 5])
    constraints.set_roles("h", [0, 1])
    evaluator = builder.build_evaluator(
        variables=["x", "z", "h"],
        constraints=constraints,
        default_roles=[0, 1],
        max_latent_classes=1,
        R=4,
    )
    full_decision = np.array([2, 5, 1, 0, 0, 0, 0], dtype=int)
    full_spec = evaluator.build_spec(full_decision)
    assert full_spec is not None
    assert full_spec["rdm_terms"] == ["x:normal"]
    assert full_spec["hetro_in_means"] == ["z"]
    assert full_spec["fixed_terms"] == ["h"]

    reduced_decision = np.array([0, 0, 1, 0, 0, 0, 0], dtype=int)
    reduced_spec = evaluator.build_spec(reduced_decision)
    assert reduced_spec is not None
    assert reduced_spec["rdm_terms"] == []
    assert reduced_spec["hetro_in_means"] == []
    assert reduced_spec["fixed_terms"] == ["h"]
    assert "x" not in reduced_spec["fixed_terms"]

    # Production estimator: random x + fixed h vs reduced fixed x + h.
    random_spec = builder.make_manual_spec(
        fixed_terms=["h"], rdm_terms=["x:normal"]
    )
    random_fit = builder.fit_manual_model(
        manual_spec=random_spec, model="poisson", R=4, print_report=False
    )
    random_names = random_fit["coef_table"]["Parameter"].tolist()
    assert "mean(x)" in random_names
    assert "sd(x)" in random_names
    assert "h" in random_names
    assert random_fit["param_index"]["total_params"] == 4
    assert "ind_mean" in random_fit["param_index"]
    assert "ind_sd" in random_fit["param_index"]

    fixed_spec = builder.make_manual_spec(fixed_terms=["x", "h"])
    fixed_fit = builder.fit_manual_model(
        manual_spec=fixed_spec, model="poisson", R=4, print_report=False
    )
    fixed_names = fixed_fit["coef_table"]["Parameter"].tolist()
    assert fixed_names == ["__INTERCEPT__", "x", "h"]
    assert fixed_fit["spec"].random_ind_names == ()
    assert fixed_fit["param_index"]["total_params"] == 3
    assert "ind_mean" not in fixed_fit["param_index"]
    assert "ind_sd" not in fixed_fit["param_index"]
