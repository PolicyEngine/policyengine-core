"""Formula code that reads other variables' definitions."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        system = person.simulation.tax_benefit_system
        if system.variables["taxable_income"].is_neutralized:
            return person("wages", period)
        if system.get_variable("pension").get_formula(period) is None:
            return person("pension", period)
        return person.get_holder("savings").variable.default_value
