"""A group declared without members gives its inputs to the groups Core creates.

Country tests often write a singular key with no members, such as
``spm_unit: {receives_snap: true}``, so each person lands in a group Core
creates. Core 3.49.19 copied that group's numbers to the created groups but
left their flags at the default. These tests check both reach every group.
"""

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import entities
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable


class GetsHelp(Variable):
    entity = entities.Household
    definition_period = periods.YEAR
    value_type = bool
    default_value = False
    label = "Household gets help"


class HelpAmount(Variable):
    entity = entities.Household
    definition_period = periods.YEAR
    value_type = float
    label = "Household help amount"


@pytest.fixture
def system(isolated_tax_benefit_system: TaxBenefitSystem) -> TaxBenefitSystem:
    isolated_tax_benefit_system.add_variable(GetsHelp)
    isolated_tax_benefit_system.add_variable(HelpAmount)
    return isolated_tax_benefit_system


@pytest.mark.parametrize("with_axis", [False, True], ids=["plain", "axis"])
@pytest.mark.parametrize("flag", [True, "true"], ids=["native", "text"])
@pytest.mark.parametrize("people", [1, 3])
def test_memberless_group_inputs_reach_created_groups(
    system: TaxBenefitSystem, *, people: int, flag: bool | str, with_axis: bool
) -> None:
    household = {"GetsHelp": {"2026": flag}, "HelpAmount": {"2026": 500}}
    situation: dict = {
        "persons": {f"person{index}": {} for index in range(people)},
        "household": household,
    }
    if with_axis:
        axis = {"name": "salary", "period": "2026-01", "min": 0, "max": 100, "count": 2}
        situation["axes"] = [[axis]]
    simulation = SimulationBuilder().build_from_dict(system, situation)
    year = periods.period(2026)
    assert year is not None
    groups = (people + 1) * (2 if with_axis else 1)
    assert simulation.household.count == groups
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", year), [True] * groups
    )
    np.testing.assert_array_equal(
        simulation.get_array("HelpAmount", year), [500] * groups
    )


def test_group_with_members_keeps_created_groups_flag_default(
    system: TaxBenefitSystem,
) -> None:
    household = {"parents": ["person0"], "GetsHelp": {"2026": True}}
    situation = {"persons": {"person0": {}, "person1": {}}, "household": household}
    simulation = SimulationBuilder().build_from_dict(system, situation)
    year = periods.period(2026)
    assert year is not None
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", year), [True, False])
