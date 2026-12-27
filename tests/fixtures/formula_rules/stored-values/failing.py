"""Formula code that reads what holders have stored."""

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
        holder = person.get_holder("taxable_income")
        known_periods = holder.get_known_periods()
        if period.last_year not in known_periods:
            return person.simulation.get_array("taxable_income", period)
        return holder._memory_storage.get(period.last_year)
