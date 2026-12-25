"""Formula code that asks whether the simulation came from survey data."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


def comes_from_survey(person):
    return getattr(person.simulation, "is_over_dataset", False)


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        if comes_from_survey(person):
            return person("reported_tax", period)
        return person("taxable_income", period)
