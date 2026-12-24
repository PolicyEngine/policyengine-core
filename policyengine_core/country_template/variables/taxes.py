"""Tax variables of the country template: income tax, social security and housing tax.

A variable is a property of an Entity such as a Person, a Household…

See https://openfisca.org/doc/key-concepts/variables.html
"""

# Import from numpy the operations you need to apply on OpenFisca's population vectors
# Import from openfisca-core the Python objects used to code the legislation in
# OpenFisca
import numpy as np
from numpy import maximum as max_

# Import the Entities specifically defined for this tax and benefit system
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import MONTH, YEAR, Period
from policyengine_core.tracers import TracingParameterNode
from policyengine_core.variables import Variable


class income_tax(Variable):
    """Person's monthly income tax: the salary times the income tax rate."""

    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Income tax"
    reference = (
        "https://law.gov.example/income_tax"  # Always use the most official source
    )

    def formula(
        person, period: Period, parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Income tax.

        The formula to compute the income tax for a given person at a given period
        """
        return person("salary", period) * parameters(period).taxes.income_tax_rate


class social_security_contribution(Variable):
    """Person's monthly social security contribution: the salary taxed by a scale.

    The scale is the ``taxes.social_security_contribution`` parameter.
    """

    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Progressive contribution paid on salaries to finance social security"
    # Always use the most official source
    reference = "https://law.gov.example/social_security_contribution"

    def formula(
        person, period: Period, parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Social security contribution.

        The social_security_contribution is computed according to a marginal scale.
        """
        salary = person("salary", period)
        scale = parameters(period).taxes.social_security_contribution

        return scale.calc(salary)


class housing_tax(Variable):
    """Yearly tax on a household that owns or rents its main residence.

    It is the accommodation size times the rate, or the minimal amount if that is
    higher. The size and the occupancy status are read for the period's first
    month (``period.first_month``), which is January only for a calendar year.
    """

    value_type = float
    entity = Household
    definition_period = YEAR  # This housing tax is defined for a year.
    label = "Tax paid by each household proportionally to the size of its accommodation"
    reference = (
        "https://law.gov.example/housing_tax"  # Always use the most official source
    )

    def formula(
        household, period: Period, parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Housing tax.

        The housing tax is defined for a year, but depends on the `accommodation_size`
        and `housing_occupancy_status` on the first month of the year.
        Here period is a year. We can get the first month of a year with the following
        shortcut.
        To build different periods, see https://openfisca.org/doc/coding-the-legislation/35_periods.html#calculate-dependencies-for-a-specific-period
        """
        january = period.first_month
        accommodation_size = household("accommodation_size", january)

        tax_params = parameters(period).taxes.housing_tax
        tax_amount = max_(
            accommodation_size * tax_params.rate, tax_params.minimal_amount
        )

        # `housing_occupancy_status` is an Enum variable
        occupancy_status = household("housing_occupancy_status", january)
        HousingOccupancyStatus = (
            occupancy_status.possible_values
        )  # Get the enum associated with the variable
        # To access an enum element, we use the `.` notation.
        tenant = occupancy_status == HousingOccupancyStatus.tenant
        owner = occupancy_status == HousingOccupancyStatus.owner

        # The tax is applied only if the household owns or rents its main residency
        return (owner + tenant) * tax_amount
