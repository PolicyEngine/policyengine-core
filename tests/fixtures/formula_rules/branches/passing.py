"""Formula code that calculates both cases itself, in the one simulation."""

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
        tax = person("tax_before_credits", period)
        return tax - person("tax_credit", period)
