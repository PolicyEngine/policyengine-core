import os

import pytest

from policyengine_core import periods
from policyengine_core.country_template import (
    CountryTaxBenefitSystem,
    entities,
)
from policyengine_core.errors import SituationParsingError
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
