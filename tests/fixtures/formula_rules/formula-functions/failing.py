"""Formula code that runs other variables' formulas as functions."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


class base_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Tax before credits"

    def formula(person: Any, period, parameters):
        return person("taxable_income", period)

    def formula_2024_07(person: Any, period, parameters):
        return person("taxable_income", period) * 2


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        original = base_tax.formula(person, period, parameters)
        later = base_tax.formula_2024_07(person, period, parameters)
        return original + later
