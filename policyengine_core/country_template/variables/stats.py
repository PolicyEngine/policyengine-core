"""Summary variables of the country template: a household's total benefits and taxes.

A variable is a property of an Entity such as a Person, a Household…

See https://openfisca.org/doc/key-concepts/variables.html
"""

import numpy as np

# Import the Entities specifically defined for this tax and benefit system
from policyengine_core.country_template.entities import Household

# Import from openfisca-core the Python objects used to code the legislation in
# OpenFisca
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import MONTH, Period
from policyengine_core.tracers import TracingParameterNode
from policyengine_core.variables import Variable


class total_benefits(Variable):
    """Monthly sum of a household's benefits.

    It is the sum of the members' basic incomes, plus the household's housing
    allowance.
    """

    value_type = float
    entity = Household
    definition_period = MONTH
    label = "Sum of the benefits perceived by a household"
    reference = "https://stats.gov.example/benefits"

    def formula(
        household, period: Period, _parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Total benefits."""
        basic_income_i = household.members(
            "basic_income", period
        )  # Calculates the value of basic_income for each member of the household

        return +household.sum(
            basic_income_i
        ) + household(  # Sum the household members basic incomes
            "housing_allowance", period
        )


class total_taxes(Variable):
    """Monthly sum of a household's taxes.

    It is the sum of the members' income tax and social security contributions,
    plus a twelfth of the household's yearly housing tax.
    """

    value_type = float
    entity = Household
    definition_period = MONTH
    label = "Sum of the taxes paid by a household"
    reference = "https://stats.gov.example/taxes"

    def formula(
        household, period: Period, _parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Total taxes."""
        income_tax_i = household.members("income_tax", period)
        social_security_contribution_i = household.members(
            "social_security_contribution", period
        )

        return (
            +household.sum(income_tax_i)
            + household.sum(social_security_contribution_i)
            + household("housing_tax", period.this_year) / 12
        )
