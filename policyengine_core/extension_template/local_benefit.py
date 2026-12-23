"""Variable that the extension template adds to the country template: a local benefit.

A variable is a property of an Entity such as a Person, a Household…

See https://openfisca.org/doc/key-concepts/variables.html
"""

import numpy as np

from policyengine_core.country_template.entities import Household

# Import from openfisca-core the Python objects used to code the legislation in
# OpenFisca
# Import the entities specifically defined for this tax and benefit system
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import MONTH, Period
from policyengine_core.tracers import TracingParameterNode
from policyengine_core.variables import Variable


class local_town_child_allowance(Variable):
    """Monthly local benefit of a household: a fixed amount for each child."""

    value_type = float
    entity = Household
    definition_period = MONTH
    label = "Local benefit: a fixed amount by child each month"

    def formula(
        famille, period: Period, parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Local benefit.

        Extensions can only add variables and parameters to the tax and benefit
        system: they cannot modify or neutralize existing ones.
        """
        nb_children = famille.nb_persons(role=Household.CHILD)
        amount_by_child = parameters(period).local_town.child_allowance.amount

        return nb_children * amount_by_child
