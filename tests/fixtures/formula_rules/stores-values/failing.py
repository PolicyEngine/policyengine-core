"""Formula code that stores and deletes values."""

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
        simulation = person.simulation
        income = person("taxable_income", period)
        simulation.set_input("taxable_income", period.last_year, income)
        person.get_holder("tax_credit").put_in_cache(income, period)
        simulation.delete_arrays("tax_credit", period.last_year)
        return income
