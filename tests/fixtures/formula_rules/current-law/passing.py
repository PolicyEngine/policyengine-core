"""Formula code that reads current law only by the calls that core provides for it."""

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
        if not person.simulation.compares_with_current_law:
            return person("taxable_income", period)
        law = parameters.current_law(period).gov.tax
        # A parameter may itself be named "baseline".
        allowance = parameters(period).gov.tax.allowance.baseline
        income = person.current_law("taxable_income", period) - allowance
        return law.rate * income
