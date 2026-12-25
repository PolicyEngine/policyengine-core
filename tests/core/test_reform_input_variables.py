"""Inputs supplied by reforms remain listed when results are reset."""

import numpy as np
import pytest

from policyengine_core.periods import period
from policyengine_core.reforms import Reform
from tests.fixtures.reform_holders import build, change_default


def supply(simulation, name, values):
    class Supply(Reform):
        def apply(self):
            simulation.set_input(name, "2025", values)

    return Supply


@pytest.mark.parametrize("target", ["original", "clone", "branch"])
def test_reform_lists_new_and_replaced_inputs_only_on_target(target):
    parent = build()
    simulation = parent
    if target == "clone":
        simulation = parent.clone()
    elif target == "branch":
        simulation = parent.get_branch("b")
    simulation.apply_reform(
        (
            supply(simulation, "award", [7, 9]),
            (supply(simulation, "income", [1, 2]), supply(simulation, "award", [3, 4])),
            supply(simulation, "eligible", [True, True]),
        )
    )
    for name in ("award", "income", "eligible"):
        assert simulation.input_variables.count(name) == 1
    if target != "original":
        assert parent.input_variables == ["eligible"]
    np.testing.assert_array_equal(simulation.calculate("award", "2025"), [3, 4])


def test_reform_replaces_unlisted_input():
    simulation = build()
    simulation.set_input("income", period("2025"), [1, 2])
    simulation.set_input("award", period("2025"), [3, 4])
    simulation.apply_reform((supply(simulation, "income", [5, 6]),))
    assert simulation.input_variables == ["eligible", "income"]


def test_nested_reform_does_not_list_unrelated_inputs_replayed_from_cache():
    simulation = build()
    simulation.set_input("annual_value", period("2025"), [1, 2])

    class Nested(Reform):
        def apply(self):
            simulation.set_input("award", period("2025"), [3, 4])
            simulation.apply_reform((supply(simulation, "income", [5, 6]),))
            simulation.set_input("group_value", period("2025"), [7])

    simulation.apply_reform((Nested,))
    assert set(simulation.input_variables) == {
        "eligible",
        "award",
        "income",
        "group_value",
    }


def test_no_stored_input_keeps_shared_list():
    simulation = build()
    original = simulation.input_variables
    simulation.apply_reform((change_default(20),))
    assert simulation.input_variables is original
    simulation.tax_benefit_system.neutralize_variable("income")
    with pytest.warns(Warning, match="neutralized"):
        simulation.apply_reform((supply(simulation, "income", [1, 2]),))
    assert simulation.input_variables is original


def test_failed_reform_only_lists_surviving_visible_inputs():
    simulation = build()

    class Failing(Reform):
        def apply(self):
            simulation.set_input("income", period("2025"), [1, 2])
            simulation.set_input("award", period("2025"), [3, 4])
            simulation.get_holder("award").delete_arrays()
            simulation.get_holder("annual_value").set_input(
                period("2025"), [5, 6], branch_name="hidden"
            )
            message = "failed"
            raise ValueError(message)

    with pytest.raises(ValueError, match="failed"):
        simulation.apply_reform((Failing,))
    assert simulation.input_variables == ["eligible", "income"]
