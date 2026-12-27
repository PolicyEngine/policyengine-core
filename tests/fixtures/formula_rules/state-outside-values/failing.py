"""Formula code that keeps state on the simulation and in its own module."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable

RATES = {}
WARNED = []


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        simulation = person.simulation
        simulation.tax_is_running = True
        simulation.tax_benefit_system.last_period = period
        RATES[period] = parameters(period).gov.tax.rate
        WARNED.append(period)
        return person("taxable_income", period) * RATES[period]
