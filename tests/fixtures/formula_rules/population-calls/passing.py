"""Formula code that asks the population for other variables."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


def calculate(wages, benefits):
    return wages + benefits


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        wages = person("wages", period)
        benefits = person.household.sum(person.household.members("benefits", period))
        return calculate(wages, benefits)
