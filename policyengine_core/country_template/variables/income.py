"""Income variables of the country template: salary and disposable income.

A variable is a property of an Entity such as a Person, a Household…

See https://openfisca.org/doc/key-concepts/variables.html
"""

import numpy as np

# Import the Entities specifically defined for this tax and benefit system
from policyengine_core.country_template.entities import Person

# Import from openfisca-core the Python objects used to code the legislation in
# OpenFisca
from policyengine_core.holders import set_input_divide_by_period
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import MONTH, Period
from policyengine_core.tracers import TracingParameterNode
from policyengine_core.variables import Variable


# This variable is a pure input: it doesn't have a formula
class salary(Variable):
    """Person's monthly salary: an input.

    A value given for a year is divided evenly over the year's months.
    """

    value_type = float
    entity = Person
    definition_period = MONTH
    # Optional attribute. Allows user to declare a salary for a year. OpenFisca will
    # spread the yearly amount over the months contained in the year.
    set_input = set_input_divide_by_period
    label = "Salary"
    reference = "https://law.gov.example/salary"  # Always use the most official source


class disposable_income(Variable):
    """Monthly amount left to the person after taxes.

    It is the salary plus the basic income, less the income tax and the social
    security contribution.
    """

    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Actual amount available to the person at the end of the month"
    # Some variables represent quantities used in economic models, and not defined by
    # law. Always give the source of your definitions.
    reference = "https://stats.gov.example/disposable_income"

    def formula(
        person, period: Period, _parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Disposable income."""
        return (
            +person("salary", period)
            + person("basic_income", period)
            - person("income_tax", period)
            - person("social_security_contribution", period)
        )
