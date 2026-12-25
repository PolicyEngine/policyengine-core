import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template.entities import Person
from policyengine_core.model_api import MONTH, Variable
from policyengine_core.variables import get_annualized_variable


@pytest.fixture
def monthly_variable():
    calculation_count = 0

    class monthly_variable(Variable):
        value_type = int
        entity = Person
        definition_period = MONTH
        label = "monthly variable"

        def formula(person, period, parameters):
            variable.calculation_count += 1
            return np.asarray([100])

    variable = monthly_variable()
    variable.calculation_count = calculation_count

    return variable


class PopulationMock:
    # Simulate a population for whom a variable has already been put in cache for
    # January.

    def __init__(self, variable):
        self.variable = variable

    def __call__(self, variable_name, period):
        if period.start.month == 1:
            return np.asarray([100])
        return self.variable.get_formula(period)(self, period, None)


def test_without_annualize(monthly_variable):
    period = periods.period(2019)

    person = PopulationMock(monthly_variable)

    yearly_sum = sum(
        person("monthly_variable", month) for month in period.get_subperiods(MONTH)
    )

    assert monthly_variable.calculation_count == 11
    assert yearly_sum == 1200


def test_with_annualize(monthly_variable):
    period = periods.period(2019)
    annualized_variable = get_annualized_variable(monthly_variable)

    person = PopulationMock(annualized_variable)

    yearly_sum = sum(
        person("monthly_variable", month) for month in period.get_subperiods(MONTH)
    )

    assert monthly_variable.calculation_count == 0
    assert yearly_sum == 100 * 12


def test_with_partial_annualize(monthly_variable):
    period = periods.period("year:2018:2")
    annualized_variable = get_annualized_variable(
        monthly_variable, periods.period(2018)
    )

    person = PopulationMock(annualized_variable)

    yearly_sum = sum(
        person("monthly_variable", month) for month in period.get_subperiods(MONTH)
    )

    assert monthly_variable.calculation_count == 11
    assert yearly_sum == 100 * 12 * 2


@pytest.mark.parametrize("limit", [None, periods.period(2017)])
def test_system_annualize(limit):
    from policyengine_core.country_template import CountryTaxBenefitSystem
    from policyengine_core.errors import VariableNotFoundError
    from policyengine_core.simulations import SimulationBuilder

    class month_number(Variable):
        label = "Month number"
        value_type = int
        entity = Person
        definition_period = MONTH

        def formula(person, period):
            return person.filled_array(period.start.month)

    system = CountryTaxBenefitSystem()
    system.add_variable(month_number)
    system.annualize_variable("month_number", limit)
    simulation = SimulationBuilder().build_default_simulation(system)
    for year in (2017, 2018):
        for month in periods.period(year).get_subperiods(MONTH):
            expected = 1 if limit is None or year == 2017 else month.start.month
            np.testing.assert_array_equal(
                simulation.calculate("month_number", month), [expected]
            )
    with pytest.raises(VariableNotFoundError):
        system.annualize_variable("unknown_variable", limit)
