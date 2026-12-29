"""Formula code that changes only its own local objects."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable

WEIGHTS = {"tax": 1.0}


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        rates = {}
        rates[period] = parameters(period).gov.tax.rate
        bases = [person("wages", period)]
        bases.append(person("pension", period))
        return sum(bases) * rates[period] * WEIGHTS["tax"]
