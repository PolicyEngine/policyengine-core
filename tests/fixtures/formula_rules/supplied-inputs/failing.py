"""Formula code that asks whether a value was supplied, itself or by a helper."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


def input_periods(person):
    return person.get_holder("reported_tax").get_input_periods()


def reported(person, period):
    return person("reported_tax", period) * (period in input_periods(person))


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        if reported(person, period).any():
            return person("reported_tax", period)
        if "wages" in person.simulation.input_variables:
            return person("wages", period)
        return person("taxable_income", period)
