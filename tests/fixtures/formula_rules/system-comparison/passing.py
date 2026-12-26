"""Formula code that asks whether there is a reform to compare with."""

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
        if not person.simulation.compares_with_current_law:
            return 0
        return person("taxable_income", period)
