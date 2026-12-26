"""Formula code that reaches parameters through the system."""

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
        rate = system.parameters(period).gov.tax.rate
        threshold = system.get_parameters_at_instant(period.start).gov.tax.threshold
        return rate * (person("taxable_income", period) - threshold)
