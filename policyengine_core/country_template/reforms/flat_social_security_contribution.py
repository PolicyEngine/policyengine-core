"""Reform that replaces the social security contribution with a flat 3% of salary.

A reform is a set of modifications to be applied to a reference tax and benefit system
to carry out experiments.

See https://openfisca.org/doc/key-concepts/reforms.html
"""

import numpy as np

# Import from openfisca-core the Python objects used to code the legislation in
# OpenFisca
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import Period
from policyengine_core.reforms import Reform
from policyengine_core.tracers import TracingParameterNode
from policyengine_core.variables import Variable


class social_security_contribution(Variable):
    """Social security contribution set to a flat 3% of the person's salary.

    The reform updates the existing variable with this class, so the existing
    variable's other attributes stay as they are.
    """

    # Variable metadata don't need to be redefined. By default, the reference variable
    # metadatas will be used.

    def formula(
        person, period: Period, _parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Social security contribution reform.

        Our reform replaces `social_security_contribution` (the "reference" variable) by
        the following variable.
        """
        return person("salary", period) * 0.03


class flat_social_security_contribution(Reform):
    """Reform that sets ``social_security_contribution`` to a flat 3% of salary."""

    def apply(self) -> None:
        """Apply reform.

        A reform always defines an `apply` method that builds the reformed tax and
        benefit system from the reference one.
        See https://openfisca.org/doc/coding-the-legislation/reforms.html#writing-a-reform
        """
        self.update_variable(social_security_contribution)
