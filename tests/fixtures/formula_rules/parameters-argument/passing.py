"""Formula code that reads the parameters it is given."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


def tax_rate(parameters, period):
    return parameters(period).gov.tax.rate


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        return tax_rate(parameters, period) * person("taxable_income", period)
