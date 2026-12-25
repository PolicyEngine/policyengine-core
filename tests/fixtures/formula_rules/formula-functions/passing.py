"""Formula code that reads other variables, and shares a function with one."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


def tax_on(person, period, income):
    return person(income, period)


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        return person("base_tax", period) + tax_on(person, period, "savings")
