"""Formula code that divides two parameters' values at one date."""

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
        p = parameters(period).gov.tax
        share = p.threshold / p.allowance
        weekly = p.allowance / 52
        return share * person("wages", period) + weekly
