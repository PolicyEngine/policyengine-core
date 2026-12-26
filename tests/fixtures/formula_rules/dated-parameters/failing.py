"""Formula code that reads parameters without a date."""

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
        tax = parameters.gov.tax
        first_rate = tax.rate.values_list[-1].value
        bands = [band(period) for band in tax.bands.children.values()]
        return person("taxable_income", period) * first_rate * tax.multiplier + bands[0]
