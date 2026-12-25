"""Group populations given members as a list, or asked for an unknown variable.

``GroupPopulation.members_entity_id`` accepts a list, as the property tests
of group reductions give it. The role filter of ``sum`` indexes it with a
boolean array, which a list doesn't allow, so the setter keeps an array: the
same array when it is given one, and the values of a pandas Series without
its index. A group population asked for a variable that doesn't exist names
it, as a person population does.
"""

import numpy as np
import pandas as pd
import pytest

from policyengine_core import periods
from policyengine_core.country_template import entities
from policyengine_core.errors import VariableNotFoundError
from policyengine_core.populations import GroupPopulation
from policyengine_core.simulations import SimulationBuilder

PARENT = entities.Household.PARENT
MONTH = "2016-01"
JANUARY = periods.Period((periods.MONTH, periods.Instant((2016, 1, 1)), 1))


def two_households(tax_benefit_system):
    builder = SimulationBuilder()
    builder.set_default_period(MONTH)
    simulation = builder.build_from_entities(
        tax_benefit_system,
        {
            "persons": {"a": {}, "b": {}, "c": {}},
            "households": {
                "h1": {"parents": ["a"], "children": ["b"]},
                "h2": {"parents": ["c"]},
            },
        },
    )
    household = simulation.populations["household"]
    assert isinstance(household, GroupPopulation)
    return household


def test_members_given_as_a_list_sum_by_role(tax_benefit_system):
    household = two_households(tax_benefit_system)
    household.members_entity_id = [0, 0, 1]

    salaries = np.array([100.0, 20.0, 3.0])

    np.testing.assert_array_equal(
        household.sum(salaries, role=PARENT), [100.0, 3.0], strict=True
    )


def test_members_given_as_an_array_are_kept(tax_benefit_system):
    household = two_households(tax_benefit_system)
    member_groups = np.array([0, 0, 1])

    household.members_entity_id = member_groups

    assert household.members_entity_id is member_groups


def test_members_given_as_a_series_are_stored_as_an_array(tax_benefit_system):
    household = two_households(tax_benefit_system)

    household.members_entity_id = pd.Series([0, 0, 1], index=[10, 11, 12])

    assert isinstance(household.members_entity_id, np.ndarray)
    np.testing.assert_array_equal(household.members_entity_id, [0, 0, 1], strict=True)


def test_unknown_variable_for_a_group_names_it(tax_benefit_system):
    household = two_households(tax_benefit_system)

    with pytest.raises(VariableNotFoundError, match="no_such_variable"):
        household("no_such_variable", JANUARY)
