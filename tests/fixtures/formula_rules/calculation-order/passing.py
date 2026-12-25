"""A variable that reads what it depends on."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"
    requires_computation_after = None

    def formula(person: Any, period, parameters):
        return person("taxable_income", period)
