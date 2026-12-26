"""Formula code that gives every parameter a date before it reads it."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


def surcharge(tax, period):
    return 0 if tax is None else tax(period).surcharge


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        tax = parameters.gov.tax
        rate = tax.rate(period) + surcharge(tax, period)
        p = parameters(period.last_year).gov.tax
        threshold = p.threshold if p.applies else tax.threshold(period)
        return rate * (person("taxable_income", period) - threshold)
