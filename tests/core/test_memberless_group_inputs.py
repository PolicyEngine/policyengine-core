"""One memberless group gives its inputs to the groups Core creates.

When an entity declares exactly one group and it lists no members, as country
tests do with a singular key such as ``spm_unit: {receives_snap: true}``, each
person lands in a group Core creates. Core 3.49.19 gave those groups the
declared group's numbers but left their flags at the default. These tests
check that both reach every created group, and that flags stay where they
were set in every other case, including when a builder is reused.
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


class PaysRent(Variable):
    entity = entities.Household
    definition_period = periods.YEAR
    value_type = bool
    default_value = True
    label = "Household pays rent"


class HelpAmount(Variable):
    entity = entities.Household
    definition_period = periods.YEAR
    value_type = float
    label = "Household help amount"


@pytest.fixture
def system(isolated_tax_benefit_system: TaxBenefitSystem) -> TaxBenefitSystem:
    isolated_tax_benefit_system.add_variable(GetsHelp)
    isolated_tax_benefit_system.add_variable(PaysRent)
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
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", year), [True] * groups
    )
    np.testing.assert_array_equal(
        simulation.get_array("HelpAmount", year), [500] * groups
    )


def test_default_period_text_flag_reaches_created_groups(
    system: TaxBenefitSystem,
) -> None:
    # Pell's cases give a bare value under the test's default period.
    builder = SimulationBuilder()
    builder.set_default_period("2026")
    persons = {"person0": {}, "person1": {}}
    situation = {"persons": persons, "households": {"home": {"PaysRent": "false"}}}
    simulation = builder.build_from_dict(system, situation)
    year = periods.period(2026)
    assert year is not None
    np.testing.assert_array_equal(
        simulation.get_array("PaysRent", year), [False, False, False]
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


def test_two_memberless_groups_keep_created_groups_flag_default(
    system: TaxBenefitSystem,
) -> None:
    households = {"A": {"GetsHelp": {"2026": True}}, "B": {}}
    situation = {"persons": {"person0": {}, "person1": {}}, "households": households}
    simulation = SimulationBuilder().build_from_dict(system, situation)
    year = periods.period(2026)
    assert year is not None
    np.testing.assert_array_equal(
        simulation.get_array("GetsHelp", year), [True, False, False, False]
    )


@pytest.mark.parametrize("earlier", [{}, {"2025": None}], ids=["omitted", "null"])
def test_rebuild_keeps_flags_for_periods_it_does_not_give(
    system: TaxBenefitSystem, earlier: dict
) -> None:
    builder = SimulationBuilder()
    persons = {"p": {}}
    households = {"household": {}, "p": {"parents": ["p"], "GetsHelp": {"2025": True}}}
    first = builder.build_from_dict(
        system, {"persons": persons, "households": households}
    )
    household = {"GetsHelp": {**earlier, "2026": True}}
    second = builder.build_from_dict(
        system, {"persons": persons, "household": household}, first
    )
    earlier_year, year = periods.period(2025), periods.period(2026)
    assert earlier_year is not None
    assert year is not None
    np.testing.assert_array_equal(
        second.get_array("GetsHelp", earlier_year), [False, True]
    )
    np.testing.assert_array_equal(second.get_array("GetsHelp", year), [True, True])


def test_rebuild_with_retained_axis_ids_keeps_declared_flag(
    system: TaxBenefitSystem,
) -> None:
    # The first build's axis leaves household IDs ["a0", "h0"] on the builder,
    # so the declared group "h0" sits after the group Core creates for "a0".
    builder = SimulationBuilder()
    axis = {"name": "salary", "period": "2026-01", "min": 0, "max": 0, "count": 1}
    households = {"a": {"parents": ["a"]}, "h": {}}
    builder.build_from_dict(
        system, {"persons": {"a": {}}, "households": households, "axes": [[axis]]}
    )
    situation = {
        "persons": {"a0": {}},
        "households": {"h0": {"GetsHelp": {"2026": True}}},
    }
    simulation = builder.build_from_dict(system, situation)
    year = periods.period(2026)
    assert year is not None
    np.testing.assert_array_equal(simulation.get_array("GetsHelp", year), [True, True])
