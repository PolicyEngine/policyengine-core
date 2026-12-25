"""Formula code that asks the simulation for another variable."""

from typing import Any

from policyengine_core.country_template.entities import Person
from policyengine_core.periods import YEAR
from policyengine_core.variables import Variable


def separate_simulation(population):
    return population.simulation


def total_in_branch(person, period):
    return separate_simulation(person).calculate("total_income", period)


class income_tax(Variable):
    value_type = float
    entity = Person
    definition_period = YEAR
    label = "Income tax"

    def formula(person: Any, period, parameters):
        simulation = person.simulation
        wages = simulation.calculate("wages", period)
        benefits = simulation.calculate_add("benefits", period)
        return wages + total_in_branch(person, period) + benefits
