"""Groups created for people left out of the situation get their own defaults."""

import pytest
from numpy.testing import assert_array_equal

from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.enums import EnumArray
from policyengine_core.holders import set_input_divide_by_period
from policyengine_core.periods import MONTH
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable

JAN = "2017-01"


class bill(Variable):
    label = "Monthly bill"
    value_type = float
    entity = entities.Household
    definition_period = MONTH
    default_value = 7
    set_input = set_input_divide_by_period


class flag(Variable):
    label = "Household flag"
    value_type = bool
    entity = entities.Household
    definition_period = MONTH


def _build(households, people="ab", **extra):
    system = CountryTaxBenefitSystem()
    system.add_variable(bill)
    system.add_variable(flag)
    builder = SimulationBuilder()
    simulation = builder.build_from_entities(
        system,
        {"persons": {p: {} for p in people}, "households": households, **extra},
    )
    return builder, simulation


@pytest.mark.parametrize("rents", [[1000], [1000, 500]])
def test_created_household_pays_no_rent(rents):
    households = {
        p: {"parents": [p], "rent": {JAN: rent}}
        for p, rent in zip("ab", rents, strict=False)
    }
    _, simulation = _build(households, "abc"[: len(rents) + 1])
    assert_array_equal(simulation.calculate("rent", JAN), [*rents, 0])


def test_created_households_get_text_and_enum_defaults():
    _, simulation = _build(
        {
            "home": {
                "parents": ["a"],
                "postal_code": {JAN: "75001"},
                "housing_occupancy_status": {JAN: "owner"},
            }
        },
        "abc",
    )
    assert_array_equal(simulation.calculate("postal_code", JAN), [b"75001", b"", b""])
    status = simulation.calculate("housing_occupancy_status", JAN)
    assert isinstance(status, EnumArray)
    assert status.decode_to_str().tolist() == ["owner", "tenant", "tenant"]


@pytest.mark.parametrize(("when", "amount"), [(JAN, 10), ("2017", 120)])
def test_created_household_gets_monthly_default(when, amount):
    builder, simulation = _build({"home": {"parents": ["a"], "bill": {when: amount}}})
    assert_array_equal(simulation.calculate("bill", JAN), [10, 7])
    array, rows = builder.input_rows["bill"][when]
    assert array is builder.input_buffer["bill"][when]
    assert rows == {0}


def test_person_axis_repeats_all_households():
    _, simulation = _build(
        {"a": {"parents": ["a"]}, "b": {"parents": ["b"], "rent": {JAN: 50}}},
        "abc",
        axes=[[{"name": "salary", "period": JAN, "min": 0, "max": 100, "count": 2}]],
    )
    assert_array_equal(simulation.calculate("rent", JAN), [0, 50, 0, 0, 50, 0])


def test_boolean_inputs_keep_their_existing_behavior():
    _, simulation = _build({"home": {"parents": ["a"], "flag": {JAN: True}}})
    assert_array_equal(simulation.calculate("flag", JAN), [True, True])


def test_only_household_without_members_still_holds_everyone():
    _, simulation = _build({"home": {"rent": {JAN: 1000}}})
    assert_array_equal(simulation.calculate("rent", JAN), [1000])
    assert_array_equal(simulation.calculate("rent", JAN, map_to="person"), [1000, 1000])
