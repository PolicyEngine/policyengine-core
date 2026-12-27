"""Benefit variables of the country template, and the household income they use.

A variable is a property of an Entity such as a Person, a Household…

See https://openfisca.org/doc/key-concepts/variables.html
"""

import numpy as np

# Import the Entities specifically defined for this tax and benefit system
from policyengine_core.country_template.entities import Household, Person

# Import from openfisca-core the Python objects used to code the legislation in
# OpenFisca
from policyengine_core.parameters import ParameterNode
from policyengine_core.periods import MONTH, Period
from policyengine_core.tracers import TracingParameterNode
from policyengine_core.variables import Variable

# The parenting allowance goes to a single parent with someone in the household
# younger than the first age, and to any parent with someone younger than the
# second.
_SINGLE_PARENT_CHILD_AGE_LIMIT = 8
_ANY_PARENT_CHILD_AGE_LIMIT = 6


class basic_income(Variable):
    """Monthly basic income paid to adults.

    From 2016-12-01, every person at or above the age of majority receives it;
    from 2015-12-01 to 2016-11-30, only such a person with no salary does.
    """

    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Basic income provided to adults"
    reference = (
        "https://law.gov.example/basic_income"  # Always use the most official source
    )

    def formula_2016_12(
        person, period: Period, parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Return the basic income for every adult, whatever their income.

        Since Dec 1st 2016, the basic income is provided to any adult, without
        considering their income.
        """
        age_condition = (
            person("age", period) >= parameters(period).general.age_of_majority
        )
        return (
            age_condition * parameters(period).benefits.basic_income
        )  # This '*' is a vectorial 'if'. See https://openfisca.org/doc/coding-the-legislation/25_vectorial_computing.html#control-structures

    def formula_2015_12(
        person, period: Period, parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Return the basic income for every adult with no salary.

        From Dec 1st 2015 to Nov 30 2016, the basic income is provided to adults who
        have no income.
        Before Dec 1st 2015, the basic income does not exist in the law, and calculating
        it returns its default value, which is 0.
        """
        age_condition = (
            person("age", period) >= parameters(period).general.age_of_majority
        )
        salary_condition = person("salary", period) == 0
        return (
            age_condition * salary_condition * parameters(period).benefits.basic_income
        )  # The '*' is also used as a vectorial 'and'. See https://openfisca.org/doc/coding-the-legislation/25_vectorial_computing.html#boolean-operations


class housing_allowance(Variable):
    """Monthly housing allowance of a household: its rent times the allowance rate.

    Its formula applies from 1980-01-01 to 2016-11-30, but the allowance rate
    parameter starts on 2010-01-01, so a month from 1980 to 2009 raises
    ``ParameterNotFoundError``.
    """

    value_type = float
    entity = Household
    definition_period = MONTH
    label = "Housing allowance"
    # Always use the most official source
    reference = "https://law.gov.example/housing_allowance"
    # This allowance was removed on the 1st of Dec 2016. Calculating it before this date
    # will always return the variable default value, 0.
    end = "2016-11-30"
    unit = "currency-EUR"
    documentation = """
    This allowance was introduced on the 1st of Jan 1980.
    It disappeared in Dec 2016.
    """

    def formula_1980(
        household, period: Period, parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Housing allowance.

        This allowance was introduced on the 1st of Jan 1980.
        Calculating it before this date will always return the variable default value,
        0.

        To compute this allowance, the 'rent' value must be provided for the same month,
        but 'housing_occupancy_status' is not necessary.
        """
        return household("rent", period) * parameters(period).benefits.housing_allowance


# By default, you can use utf-8 characters in a variable. OpenFisca web API manages
# utf-8 encoding.
class pension(Variable):
    """Pension for the elderly: 1 for a person at or above retirement age, else 0."""

    value_type = float
    entity = Person
    definition_period = MONTH
    label = "Pension for the elderly. Pension attribuée aux personnes âgées. تقاعد."
    reference = [  # noqa: RUF012  # Variable declares it as an instance attribute
        "https://fr.wikipedia.org/wiki/Retraite_(économie)",
        "https://ar.wikipedia.org/wiki/تقاعد",
    ]

    def formula(
        person, period: Period, parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Pension for the elderly.

        A person's pension depends on their birth date.
        In French: retraite selon l'âge.
        In Arabic: تقاعد.
        """
        return person("age", period) >= parameters(period).general.age_of_retirement


class parenting_allowance(Variable):
    """Monthly allowance for a low-income household with young children.

    A household whose income is at or below the threshold receives the allowance
    amount if a member is under 6, or if it has one parent and a member under 8.
    """

    value_type = float
    entity = Household
    definition_period = MONTH
    label = "Allowance for low income people with children to care for."
    documentation = "Loosely based on the Australian parenting pension."
    reference = "https://www.servicesaustralia.gov.au/individuals/services/centrelink/parenting-payment/who-can-get-it"

    def formula(
        household, period: Period, parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Parenting allowance for households.

        A person's parenting allowance depends on how many dependents they have,
        how much they, and their partner, earn
        if they are single with a child under 8
        or if they are partnered with a child under 6.
        """
        parenting_allowance = parameters(period).benefits.parenting_allowance

        household_income = household("household_income", period)
        income_threshold = parenting_allowance.income_threshold
        income_condition = household_income <= income_threshold

        is_single = household.nb_persons(Household.PARENT) == 1
        ages = household.members("age", period)
        under_8 = household.any(ages < _SINGLE_PARENT_CHILD_AGE_LIMIT)
        under_6 = household.any(ages < _ANY_PARENT_CHILD_AGE_LIMIT)

        allowance_condition = income_condition * ((is_single * under_8) + under_6)
        allowance_amount = parenting_allowance.amount

        return allowance_condition * allowance_amount


class household_income(Variable):
    """Monthly sum of the salaries of a household's members."""

    value_type = float
    entity = Household
    definition_period = MONTH
    label = "The sum of the salaries of those living in a household"

    def formula(
        household, period: Period, _parameters: ParameterNode | TracingParameterNode
    ) -> np.ndarray:
        """Return the sum of the salaries of the household's members."""
        salaries = household.members("salary", period)
        return household.sum(salaries)
