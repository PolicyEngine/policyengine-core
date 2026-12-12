import numpy as np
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


@pytest.mark.parametrize(
    ("carry_over", "input_period", "input_value", "annual", "december"),
    [
        (False, None, None, 0, 0),
        (True, None, None, 0, 0),
        (True, "2016-10", 3, 6, 3),
        (True, "2016", 24, 24, 2),
    ],
    ids=["no-carry", "carry", "older-input", "supplied-december"],
)
def test_annual_derivative_distributes_delta_across_date_eligible_months(
    isolated_tax_benefit_system,
    carry_over,
    input_period,
    input_value,
    annual,
    december,
):
    class december_allowance(Variable):
        entity = Household
        label = "December housing allowance"
        definition_period = periods.YEAR
        value_type = float

        def formula(household, period):
            return household("housing_allowance", period.first_month.offset(11))

    system = isolated_tax_benefit_system
    system.auto_carry_over_input_variables = carry_over
    system.add_variable(december_allowance)
    sim = SimulationBuilder().build_default_simulation(system)
    sim.set_input("rent", "2016", [0])
    if input_period is not None:
        sim.set_input("housing_allowance", input_period, [input_value])

    assert sim.calculate("housing_allowance", "2016").tolist() == [annual]
    assert sim.calculate("december_allowance", "2016").tolist() == [december]
    result = sim.derivative("housing_allowance", "housing_allowance", "2016", delta=12)
    december_result = sim.derivative(
        "december_allowance", "housing_allowance", "2016", delta=12
    )

    assert result.tolist() == pytest.approx([1])
    assert december_result.tolist() == [0]


@pytest.mark.parametrize(
    ("carry_over", "original_input", "child_input", "expected_gap"),
    [
        (True, None, None, 0),
        (False, None, None, 0),
        (True, 3, None, 0),
        (True, 3, 7, 4),
        (True, 3, 1, -2),
    ],
    ids=["carry-over", "no-carry-over", "named-original", "child-write", "same-value"],
)
def test_annual_derivative_keeps_december_allowance_across_branches(
    isolated_tax_benefit_system, carry_over, original_input, child_input, expected_gap
):
    class december_branch_gap(Variable):
        entity = Household
        label = "December housing allowance difference"
        definition_period = periods.YEAR
        value_type = float

        def formula(household, period):
            sim = household.simulation
            december = period.first_month.offset(11)
            with sim.temporary_branch("december") as child:
                if child_input is not None:
                    child.calculate("housing_allowance", december)
                    child.set_input(
                        "housing_allowance", december.offset(-1), [child_input]
                    )
                in_child = child.calculate("housing_allowance", december)
            direct = household("housing_allowance", december)
            return np.asanyarray(in_child) - direct

    system = isolated_tax_benefit_system
    system.auto_carry_over_input_variables = carry_over
    system.add_variable(december_branch_gap)
    sim = SimulationBuilder().build_default_simulation(system)
    annual = periods.period("2016")
    sim.set_input("rent", annual, [0])
    if original_input is not None:
        sim = sim.get_branch("original")
        sim.set_input("housing_allowance", annual.first_month.offset(9), [original_input])

    np.testing.assert_array_equal(
        sim.calculate("december_branch_gap", annual), [expected_gap]
    )
    result = sim.derivative("december_branch_gap", "housing_allowance", annual, delta=11)
    np.testing.assert_array_equal(result, [0])


def test_nested_annual_derivative_keeps_outer_december_fallback():
    class outer_flow(Variable):
        entity = PERSON
        label = "Monthly outer flow"
        definition_period = periods.MONTH
        value_type = float
        end = "2024-11-30"
        set_input = set_input_divide_by_period

    class inner_flow(Variable):
        entity = PERSON
        label = "Monthly inner flow"
        definition_period = periods.MONTH
        value_type = float
        set_input = set_input_divide_by_period

    class combined(Variable):
        entity = PERSON
        label = "Annual flow with December outer flow"
        definition_period = periods.YEAR
        value_type = float

        def formula(person, period):
            return person("inner_flow", period) + 12 * person(
                "outer_flow", period.first_month.offset(11)
            )

    class target(Variable):
        entity = PERSON
        label = "Annual derivative of combined flow"
        definition_period = periods.YEAR
        value_type = float

        def formula(person, period):
            return person.simulation.derivative(
                "combined", "inner_flow", period, delta=12
            )

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.auto_carry_over_input_variables = True
    system.add_variables(outer_flow, inner_flow, combined, target)
    sim = SimulationBuilder().build_default_simulation(system)
    annual = periods.period("2024")

    np.testing.assert_array_equal(sim.calculate("target", annual), [1])
    np.testing.assert_array_equal(
        sim.derivative("target", "outer_flow", annual, delta=11), [0]
    )


def test_annual_derivative_keeps_post_end_computed_values():
    class monthly_source(Variable):
        entity = PERSON
        label = "Monthly source"
        definition_period = periods.MONTH
        value_type = float
        default_value = 4.0

    class flow(Variable):
        entity = PERSON
        label = "Monthly flow"
        definition_period = periods.MONTH
        value_type = float
        end = "2024-11-30"
        adds = ["monthly_source"]

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.auto_carry_over_input_variables = True
    system.add_variables(monthly_source, flow)
    sim = SimulationBuilder().build_default_simulation(system)

    assert sim.calculate("flow", "2024-12").tolist() == [4]
    result = sim.derivative("flow", "flow", "2024", delta=11)
    assert result.tolist() == [1]


def test_annual_derivative_keeps_post_end_uprating_from_original_inputs():
    class flow(Variable):
        entity = PERSON
        label = "Monthly uprated flow"
        definition_period = periods.MONTH
        value_type = float
        end = "2024-11-30"
        uprating = "index"

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode(
        "", data={"index": {"values": {"2024-01-01": 1, "2024-12-01": 2}}}
    )
    system.add_variable(flow)
    sim = SimulationBuilder().build_default_simulation(system)
    sim.set_input("flow", "2024-01", [5])

    assert sim.calculate("flow", "2024").tolist() == [65]
    result = sim.derivative("flow", "flow", "2024", delta=11)
    assert result.tolist() == [1]


@pytest.mark.parametrize(
    ("core_value", "monthly_values", "delta", "expected"),
    [
        (10, [20], 12, [1]),
        (16_777_216, [16_777_216.25], 1, None),
        (16_777_216, [16_777_216.25, 20], 1, None),
    ],
    ids=["override", "storage-precision", "storage-precision-mixed-rows"],
)
def test_annual_derivative_uses_subclass_monthly_calculation(
    core_value, monthly_values, delta, expected
):
    class flow(Variable):
        entity = PERSON
        label = "Monthly flow"
        definition_period = periods.MONTH
        value_type = float
        set_input = set_input_divide_by_period

        def formula(person, period):
            return person.filled_array(core_value)

    class SimulationWithMonthlyFallback(Simulation):
        def calculate(
            self, variable_name, period=None, map_to=None, decode_enums=False
        ):
            period = periods.period(period)
            if (
                variable_name == "flow"
                and period.unit == periods.MONTH
                and period
                not in self.get_holder("flow").get_input_periods(self.branch_name)
            ):
                return np.array(monthly_values, dtype=np.float64)
            return super().calculate(variable_name, period, map_to, decode_enums)

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.add_variable(flow)
    sim = SimulationWithMonthlyFallback(
        tax_benefit_system=system, populations=system.instantiate_entities()
    )
    SimulationBuilder().build_default_simulation(
        system, count=len(monthly_values), simulation=sim
    )

    annual = periods.period("2024")
    np.testing.assert_array_equal(
        sim.calculate("flow", annual), [12 * value for value in monthly_values]
    )
    if expected is None:
        with pytest.raises(ValueError, match="storage precision"):
            sim.derivative("flow", "flow", annual, delta=delta)
    else:
        result = sim.derivative("flow", "flow", annual, delta=delta)
        np.testing.assert_array_equal(result, expected)


def test_annual_derivative_rejects_an_empty_date_eligible_partition(
    isolated_tax_benefit_system,
):
    sim = SimulationBuilder().build_default_simulation(isolated_tax_benefit_system)

    with pytest.raises(
        ValueError, match="No date-eligible months for 'housing_allowance'"
    ):
        sim.derivative("housing_allowance", "housing_allowance", "2017", delta=12)


def test_annual_derivative_keeps_neutralized_input_behavior(
    isolated_tax_benefit_system,
):
    isolated_tax_benefit_system.neutralize_variable("salary")
    sim = SimulationBuilder().build_default_simulation(isolated_tax_benefit_system)

    with pytest.warns(Warning, match="salary, as it has been neutralized"):
        result = sim.derivative("salary", "salary", "2017", delta=12)

    assert result.tolist() == [0]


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
