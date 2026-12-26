"""A variable that has to be calculated after another one."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"
    requires_computation_after = "taxable_income"

    def formula(person: Any, period, parameters):
        first = person.simulation.requires_computation_after
        return person(first, period)
