"""Formula code that compares two whole tax-benefit systems."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


def same_rules(system, other_system):
    return system is other_system


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        simulation = person.simulation
        household_system = person.household.simulation.tax_benefit_system
        if same_rules(simulation.tax_benefit_system, household_system):
            return 0
        return person("taxable_income", period)
