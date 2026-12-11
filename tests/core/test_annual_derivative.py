import pytest

from policyengine_core import periods
from policyengine_core.entities import Entity
from policyengine_core.holders import (
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.parameters import ParameterNode
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import QuantityType, Variable


PERSON = Entity("person", "persons", "Person", "")


@pytest.mark.parametrize(
    "helper",
    [set_input_dispatch_by_period, set_input_divide_by_period],
    ids=["dispatch", "divide"],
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
