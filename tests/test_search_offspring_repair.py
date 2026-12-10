"""Search offspring are repaired before they are scored.

1.0.226 dropped ``SparseEA_AGDS._repair`` while ``run_agds_search`` kept driving
the search through that class.  The objective's own ``repair_layout`` was never
called, so every offspring that broke a hard constraint was scored with the
penalty sentinel and never fitted.

The tests below drive ``_reproduce`` with a toy objective whose budget rule the
genetic operators cannot know.  Its repair writes a value (``REPAIRED``) that no
operator can produce, so a child that reaches ``get_fitness`` without the repair
is visible in what was evaluated.  They raise or fail before the hook is back
in place; they do not fail on a poor score.
"""

import numpy as np
import pytest

import metacountregressor.metaheuristics as M

REPAIRED = 7  # a gene value the genetic operators cannot produce


class _BudgetObjective:
    """A three-gene toy search with one rule: gene 0 must be non-zero.

    Implements just the ``ObjectiveFunction`` surface ``SparseEA_AGDS`` uses.
    """

    def __init__(self, n_genes=3, choices=(0, 1, 2), repair=True):
        self.algorithm = None
        self.instance_name = "budget-objective"
        self.is_multi = False
        self._obj_1 = "bic"
        self._obj_2 = "aic"
        self._D = n_genes
        self._discrete_values = {i: list(choices) for i in range(n_genes)}
        self.Last_Sol = None
        self.evaluated = []
        self.repaired = []
        self._repair_kind = "budget" if repair else None

    # -- layout description ------------------------------------------------
    def get_num_parameters(self):
        return self._D

    def is_discrete(self, i):
        return True

    def get_value(self, i, j=None):
        return 1

    def _get_obj1(self):
        return self._obj_1

    def _get_obj2(self):
        return self._obj_2

    # -- scoring -----------------------------------------------------------
    def get_fitness(self, layout, multi=False, max_routine=2):
        self.evaluated.append(list(layout))
        return {self._obj_1: float(np.sum(layout)), self._obj_2: 0.0}

    # -- the budget repair -------------------------------------------------
    def repair_layout(self, layout):
        self.repaired.append(list(layout))
        fixed = list(layout)
        if self._repair_kind == "budget":
            fixed[0] = REPAIRED
        elif self._repair_kind == "none":
            return None
        elif self._repair_kind == "short":
            return fixed[:-1]
        return fixed


def _search(objective, tmp_path):
    objective.instance_name = str(tmp_path / "agds")
    return M.SparseEA_AGDS(objective, _pop_size=4, _max_iter=1)


def _parents():
    return [
        {"layout": [1, 1, 1], "bic": 1.0, "aic": 0.0},
        {"layout": [0, 2, 1], "bic": 2.0, "aic": 0.0},
    ]


def test_offspring_are_repaired_before_they_are_scored(tmp_path):
    """Every child goes through ``repair_layout`` before ``get_fitness``."""
    objective = _BudgetObjective()
    search = _search(objective, tmp_path)

    children = search._reproduce(_parents())

    assert len(children) == 2
    # One repair and one evaluation per child: the hook is on the offspring
    # path, not on the parents and not on a post-hoc check of the score.
    assert len(objective.repaired) == 2
    assert len(objective.evaluated) == 2
    # A child that skips the repair is scored with gene 0 as the operators left
    # it; the budget rule then never reaches the model.
    for layout in objective.evaluated:
        assert layout[0] == REPAIRED
    for child in children:
        assert child["layout"][0] == REPAIRED


def test_offspring_are_unchanged_without_a_repair_hook(tmp_path):
    """An objective with no budget rule is passed through, not rejected."""
    objective = _BudgetObjective(repair=False)
    objective.repair_layout = None  # this objective has no budget rule
    search = _search(objective, tmp_path)

    layout = [1, 0, 2]
    assert search._repair(layout) == layout
    assert len(search._reproduce(_parents())) == 2


@pytest.mark.parametrize("kind, message", [
    ("none", "returned None"),
    ("short", "changed the layout length"),
])
def test_a_repair_that_breaks_the_layout_is_reported(tmp_path, kind, message):
    """A repair that cannot keep the layout is an error, not a silent pass."""
    objective = _BudgetObjective()
    objective._repair_kind = kind
    search = _search(objective, tmp_path)

    with pytest.raises(RuntimeError, match=message):
        search._repair([1, 0, 2])
