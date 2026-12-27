"""Formula code that reads another object attached to the system."""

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
        rates = system.published_rates
        growth = getattr(system, "growth_forecast", None)
        return rates[period.start.year] * growth
