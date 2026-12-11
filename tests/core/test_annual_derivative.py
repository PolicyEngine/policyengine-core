import pytest

from policyengine_core import periods
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.entities import Entity
from policyengine_core.holders import (
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.parameters import ParameterNode
from policyengine_core.simulations import Microsimulation, Simulation, SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import QuantityType, Variable


PERSON = Entity("person", "persons", "Person", "")


def _divide_wrapper(holder, period, array):
    return set_input_divide_by_period(holder, period, array)


@pytest.mark.parametrize(
    "helper",
    [set_input_dispatch_by_period, set_input_divide_by_period, _divide_wrapper],
    ids=["dispatch", "divide", "divide-wrapper"],
)
@pytest.mark.parametrize("given_months", [0, 1, 12])
def test_annual_derivative_increments_every_month(helper, given_months):
    class flow(Variable):
        entity = PERSON
        label = "Monthly flow"
        definition_period = periods.MONTH
        quantity_type = QuantityType.FLOW
        value_type = float
        set_input = helper

        def formula(person, period):
            return person.filled_array(10)

    class annual_result(Variable):
        entity = PERSON
        label = "Annual result"
        value_type = float
        definition_period = periods.YEAR

        def formula(person, period):
            jan = person("flow", period.first_month)
            feb = person("flow", period.first_month.offset(1))
            return 2 * person("flow", period) + jan**2 + 3 * feb**2

    def build():
        system = TaxBenefitSystem([PERSON])
        system.parameters = ParameterNode("", data={})
        system.add_variables(flow, annual_result)
        return SimulationBuilder().build_default_simulation(system)

    months = periods.period("2024").get_subperiods(periods.MONTH)
    sim, raised = build(), build()
    for value, month in enumerate(months[:given_months], start=1):
        sim.set_input("flow", month, [value])
    base = sim.calculate("annual_result", "2024").copy()
    original_months = [sim.calculate("flow", month).item() for month in months]
    # A total increase of 12 should add exactly 1 to each month's own value.
    for month, value in zip(months, original_months):
        raised.set_input("flow", month, [value + 1])
    expected = (raised.calculate("annual_result", "2024") - base) / 12

    result = sim.derivative("annual_result", "flow", "2024", delta=12)

    assert result.tolist() == pytest.approx(expected.tolist())
    assert sim.calculate("annual_result", "2024").tolist() == base.tolist()
    assert [sim.calculate("flow", month).item() for month in months] == original_months


def test_annual_derivative_distributes_delta_across_writable_months(
    isolated_tax_benefit_system,
):
    sim = SimulationBuilder().build_default_simulation(isolated_tax_benefit_system)
    sim.set_input("rent", "2016", [0])

    assert sim.calculate("housing_allowance", "2016").tolist() == [0]
    result = sim.derivative("housing_allowance", "housing_allowance", "2016", delta=12)

    assert result.tolist() == pytest.approx([1])


@pytest.mark.parametrize("period", ["2017-01", "2017"])
def test_derivative_of_unknown_variable_raises_value_error(
    isolated_tax_benefit_system, period
):
    sim = SimulationBuilder().build_default_simulation(isolated_tax_benefit_system)

    with pytest.raises(ValueError, match="Variable missing does not exist"):
        sim.derivative("salary", "missing", period)


@pytest.mark.parametrize("read_dependency", [False, True], ids=["leaf", "dependency"])
def test_annual_derivative_reads_only_annual_microsimulation_weights(read_dependency):
    class monthly_value(Variable):
        entity = Household
        label = "Monthly source value"
        definition_period = periods.MONTH
        value_type = float
        default_value = 10.0

    class flow(Variable):
        entity = Household
        label = "Monthly flow"
        definition_period = periods.MONTH
        value_type = float
        set_input = set_input_divide_by_period

        def formula(household, period):
            if read_dependency:
                return household.simulation.calculate("monthly_value", period)
            return household.filled_array(10)

    class household_weight(Variable):
        entity = Household
        label = "July-start annual weight"
        definition_period = periods.YEAR
        value_type = float

        def formula(household, period):
            if period.start.month != 7:
                raise ValueError("Household weights require a July-start year")
            return household.filled_array(1)

    system = TaxBenefitSystem([Household, Person])
    system.parameters = ParameterNode("", data={})
    system.add_variables(monthly_value, flow, household_weight)
    sim = Microsimulation(
        tax_benefit_system=system,
        situation={
            "persons": {"p": {}},
            "households": {"h": {"parents": ["p"]}},
        },
    )

    result = sim.derivative("flow", "flow", "year:2024-07", delta=12)

    assert result.tolist() == pytest.approx([1])


def test_annual_derivative_rejects_unrepresentable_monthly_delta():
    class flow(Variable):
        entity = PERSON
        label = "Monthly flow"
        definition_period = periods.MONTH
        value_type = float
        set_input = set_input_divide_by_period

        def formula(person, period):
            return person.filled_array((-1) ** period.start.month * 2**24)

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.add_variable(flow)
    sim = SimulationBuilder().build_default_simulation(system)

    assert sim.calculate("flow", "2024").tolist() == [0]
    with pytest.raises(ValueError, match="perturbation"):
        sim.derivative("flow", "flow", "2024", delta=1)


def test_month_end_annual_derivative_uses_unit_months(monkeypatch):
    class flow(Variable):
        entity = PERSON
        label = "Monthly flow"
        definition_period = periods.MONTH
        value_type = float
        set_input = set_input_divide_by_period

        def formula(person, period):
            return person.filled_array(10)

    annual = periods.period("year:2024-01-31")
    if not hasattr(periods.Period, "_get_unit_subperiods"):
        # Model #668's distinct partition and calculation paths until it lands.
        months = [annual.first_month.offset(i) for i in range(12)]
        get_subperiods = periods.Period.get_subperiods
        calculate_add = Simulation.calculate_add

        def grouped_subperiods(period, unit):
            if period == annual and unit == periods.MONTH:
                return [annual.start.period(periods.MONTH, size=2), *months[2:]]
            return get_subperiods(period, unit)

        def unit_subperiods(period, unit):
            if period == annual and unit == periods.MONTH:
                return months
            return get_subperiods(period, unit)

        def add_unit_months(sim, name, period=None, decode_enums=False):
            if period == annual:
                return sum(
                    sim.calculate(name, month)
                    for month in period._get_unit_subperiods(periods.MONTH)
                )
            return calculate_add(sim, name, period, decode_enums)

        monkeypatch.setattr(periods.Period, "get_subperiods", grouped_subperiods)
        monkeypatch.setattr(
            periods.Period, "_get_unit_subperiods", unit_subperiods, raising=False
        )
        monkeypatch.setattr(Simulation, "calculate_add", add_unit_months)

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.add_variable(flow)
    sim = SimulationBuilder().build_default_simulation(system)

    result = sim.derivative("flow", "flow", annual, delta=12)

    assert result.tolist() == pytest.approx([1])
