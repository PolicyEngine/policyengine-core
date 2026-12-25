"""An override cannot change the current-law snapshot a branch reads."""

import numpy as np
import pytest

from policyengine_core import periods
from tests.core.test_current_law_reads import (
    OTHER_MONTHLY_SALARY,
    _clone_announced_as_a_branch,
    _declared_simulation,
)

MONTH_PERIOD = periods.period("2022-01")


def _comparison(kind):
    simulation = _declared_simulation()
    if kind == "assigned":
        simulation.baseline = _declared_simulation(reform=None)
    if kind == "clone":
        simulation.current_law_simulation()
        simulation = _clone_announced_as_a_branch(simulation)
        simulation.set_input("salary", MONTH_PERIOD, OTHER_MONTHLY_SALARY)
        assert simulation.current_law_simulation().parent_branch is simulation
    return simulation


@pytest.mark.parametrize("kind", ["assigned", "reform", "clone"])
def test_override_keeps_every_calculation_after_current_law_read(kind):
    simulation = _comparison(kind)
    copy = simulation.current_law_simulation()
    copy.calculate("declared_monthly_tax", MONTH_PERIOD)
    simulation.calculate("income_tax_change", MONTH_PERIOD)
    branch = simulation.get_branch("override")
    branch.set_input("declared_monthly_tax", MONTH_PERIOD, [1, 2])

    fresh = _comparison(kind)
    fresh.current_law_simulation()
    fresh.set_input("declared_monthly_tax", MONTH_PERIOD, [1, 2])
    for name in ("income_tax", "income_tax_change"):
        assert branch.get_array(name, MONTH_PERIOD) is not None
        np.testing.assert_array_equal(
            branch.calculate(name, MONTH_PERIOD), fresh.calculate(name, MONTH_PERIOD)
        )

    branch.set_input("income_tax", MONTH_PERIOD, [4, 5])
    assert branch.get_array("income_tax_change", MONTH_PERIOD) is None
    np.testing.assert_array_equal(
        branch.calculate("income_tax_change", MONTH_PERIOD),
        np.array([4, 5], dtype=np.float32)
        - np.asarray(copy.calculate("declared_monthly_tax", MONTH_PERIOD)),
    )


@pytest.mark.parametrize("current_law", [True, False])
def test_only_branches_of_current_law_skip_the_merge(current_law):
    from policyengine_core.simulations._frames import _formula_simulation

    caller = _comparison("assigned")
    source = caller.current_law_simulation() if current_law else _declared_simulation()
    branch = source.get_branch("first").get_branch("second")
    token = _formula_simulation.set(caller)
    try:
        branch.calculate("declared_monthly_tax", MONTH_PERIOD)
    finally:
        _formula_simulation.reset(token)
    caller.calculate("income_tax", MONTH_PERIOD)
    caller = caller.get_branch("override")
    caller.set_input("declared_monthly_tax", MONTH_PERIOD, [1, 2])
    assert (caller.get_array("income_tax", MONTH_PERIOD) is not None) == current_law
