import os

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    entities,
)
from policyengine_core.entities import build_entity
from policyengine_core.errors import SituationParsingError
from policyengine_core.populations import GroupPopulation
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import Variable


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (
            ["persons", "Ann", "age", "2025"],
            {"persons": {"Ann": {"age": {"2025": "m"}}}},
        ),
        (["persons", "Ann", "age", 2025], {"persons": {"Ann": {"age": {"2025": "m"}}}}),
        (["persons", "3", "age"], {"persons": {"3": {"age": "m"}}}),
        (["persons", "Ann/Bo", "age"], {"persons": {"Ann/Bo": {"age": "m"}}}),
        (
            ["households", "h", "parents", "1"],
            {"households": {"h": {"parents": {"1": "m"}}}},
        ),
        (["", "age"], {"": {"age": "m"}}),
        (["persons", "", "age"], {"persons": {"": {"age": "m"}}}),
        (["persons"], {"persons": "m"}),
        ([], {"": "m"}),
    ],
)
def test_each_step_of_the_path_is_a_name(path, expected):
    error = SituationParsingError(path, "m")

    assert error.error == expected
    assert str(error) == str(expected)
    assert error.args == (str(expected),)


def test_message_goes_on_one_line():
    message = os.linesep.join(["", "first", "second", ""])
    error = SituationParsingError(["persons"], message, code=404)

    assert error.error == {"persons": "first second"}
    assert error.code == 404


def test_wrong_yearly_value_for_a_person_with_a_numeric_id():
    class YearlyAmount(Variable):
        value_type = float
        entity = entities.Person
        definition_period = periods.YEAR
        label = "Yearly amount"

    system = CountryTaxBenefitSystem()
    system.add_variable(YearlyAmount)

    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_dict(
            system,
            {
                "persons": {"7": {"YearlyAmount": {"2025": "unknown"}}},
                "households": {"home": {"parents": ["7"]}},
            },
        )

    message = "Can't deal with value: expected type number, received 'unknown'."
    assert error.value.error == {"persons": {"7": {"YearlyAmount": {"2025": message}}}}


ETERNITY_MESSAGE = (
    "Unable to set a value for variable {0} for periods.ETERNITY. "
    "{0} is only defined for months. Please adapt your input."
)


@pytest.mark.parametrize("person_id", ["Ann/Bo", "7"])
def test_wrong_period_for_a_person(person_id):
    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_dict(
            CountryTaxBenefitSystem(),
            {
                "persons": {
                    "Cy": {"salary": {"2025-01": 100, "ETERNITY": None}},
                    person_id: {"salary": {"2025-01": 100, "ETERNITY": 100}},
                },
                "households": {"home": {"parents": ["Cy", person_id]}},
            },
        )

    assert error.value.error == {
        "persons": {
            person_id: {"salary": {"ETERNITY": ETERNITY_MESSAGE.format("salary")}}
        }
    }


@pytest.mark.parametrize(
    ("default_period", "persons", "expected_period"),
    [
        # Zero counts as a value, and the period keeps the spelling it was given in.
        (None, {"Ann": {"salary": {"eternity": 0}}}, "eternity"),
        # Ann's value has no period of its own, so it uses the default one.
        (
            "ETERNITY",
            {"Ann": {"salary": 0}, "Bo": {"salary": {"eternity": 100}}},
            "ETERNITY",
        ),
        # Cy and Bo have no value for the search to find.
        (
            "ETERNITY",
            {"Cy": {}, "Bo": {"salary": None}, "Ann": {"salary": 100}},
            "ETERNITY",
        ),
    ],
)
def test_wrong_period_names_the_first_person_with_a_value(
    default_period, persons, expected_period
):
    builder = SimulationBuilder()
    builder.set_default_period(default_period)

    with pytest.raises(SituationParsingError) as error:
        builder.build_from_dict(
            CountryTaxBenefitSystem(),
            {"persons": persons, "households": {"home": {"children": list(persons)}}},
        )

    assert error.value.error == {
        "persons": {
            "Ann": {"salary": {expected_period: ETERNITY_MESSAGE.format("salary")}}
        }
    }


@pytest.mark.parametrize("default_period", [None, "ETERNITY"])
@pytest.mark.parametrize("members", [["Bo"], "Bo"])
def test_wrong_period_for_a_variable_named_like_a_role(members, default_period):
    number_of_children = {
        "value_type": int,
        "entity": entities.Household,
        "definition_period": periods.MONTH,
        "label": "Number of children",
    }
    system = CountryTaxBenefitSystem()
    system.add_variable(type("children", (Variable,), number_of_children))
    situation = {
        "persons": {"Ann": {}, "Bo": {}},
        "households": {"home": {"parents": ["Ann"], "children": members}},
        "axes": [
            [{"name": "children", "period": "ETERNITY", "min": 0, "max": 2, "count": 2}]
        ],
    }
    builder = SimulationBuilder()
    if default_period is not None:
        builder.set_default_period(default_period)

    with pytest.raises(SituationParsingError) as error:
        builder.build_from_dict(system, situation)

    # The axis holds the value. The household's "children" are its members.
    assert error.value.error == {"households": ETERNITY_MESSAGE.format("children")}


def test_boolean_variable_named_like_a_role_preserves_member_ids() -> None:
    flag = {
        "value_type": bool,
        "entity": entities.Household,
        "definition_period": periods.MONTH,
        "label": "Has children",
    }
    system = CountryTaxBenefitSystem()
    system.add_variable(type("children", (Variable,), flag))
    simulation = SimulationBuilder().build_from_dict(
        system,
        {
            "persons": {"Ann": {}, "1": {}},
            "households": {"home": {"parents": ["Ann"], "children": "1"}},
        },
    )
    household = simulation.populations["household"]
    assert isinstance(household, GroupPopulation)
    np.testing.assert_array_equal(household.members_entity_id, [0, 0])
    assert np.asarray(household.members_role)[1] is entities.Household.CHILD


def test_wrong_period_for_a_group_listed_before_another():
    household_then_family = [
        entities.Household,
        build_entity(
            key="family",
            plural="families",
            label="Family",
            roles=[{"key": "member", "plural": "members", "label": "Member"}],
        ),
        entities.Person,
    ]

    class HouseholdsAndFamilies(CountryTaxBenefitSystem):
        entities = household_then_family

    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_dict(
            HouseholdsAndFamilies(),
            {
                "persons": {"Ann": {}},
                "households": {"home": {"parents": ["Ann"], "rent": {"ETERNITY": 900}}},
                "families": {"family": {"members": ["Ann"]}},
            },
        )

    assert error.value.error == {
        "households": {"home": {"rent": {"ETERNITY": ETERNITY_MESSAGE.format("rent")}}}
    }
