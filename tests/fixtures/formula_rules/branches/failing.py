"""Formula code that makes, changes and reads branches of the simulation."""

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
        simulation = person.simulation
        if simulation.branch_name == "without_credit":
            return person("tax_before_credits", period)
        branch = simulation.get_branch("without_credit", clone_system=True)
        branch.tax_benefit_system.neutralize_variable("tax_credit")
        tax = branch.populations["person"]("income_tax", period)
        del simulation.branches["without_credit"]
        return tax
