"""Formula code that reads current law past the calls that core provides for it."""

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
        if simulation.baseline is None:
            return person("taxable_income", period)
        unreformed = parameters.baseline.gov.tax.rate(period)
        return unreformed * person("taxable_income", period)
