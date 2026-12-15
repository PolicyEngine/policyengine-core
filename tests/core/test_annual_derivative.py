from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from pandas import Series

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

if TYPE_CHECKING:
    from policyengine_core.populations import Population


PERSON = Entity("person", "persons", "Person", "")


def _divide_wrapper(holder, period, array):
    return set_input_divide_by_period(holder, period, array)


def _period(value: str | periods.Period) -> periods.Period:
    result = periods.period(value)
    assert isinstance(result, periods.Period)
    return result


def _array(value: object) -> np.ndarray:
    assert isinstance(value, np.ndarray)
    return value


@pytest.mark.parametrize(
    "helper",
    [set_input_dispatch_by_period, set_input_divide_by_period, _divide_wrapper],
    ids=["dispatch", "divide", "divide-wrapper"],
)
@pytest.mark.parametrize("given_months", [0, 1, 12])
def test_annual_derivative_increments_every_month(helper, given_months):
    def monthly_formula(person: Population, period: periods.Period):
        return person.filled_array(10)

    def annual_formula(person: Population, period: periods.Period):
        jan = _array(person("flow", period.first_month))
        feb = _array(person("flow", period.first_month.offset(1)))
        return 2 * _array(person("flow", period)) + jan**2 + 3 * feb**2

    class Flow(Variable):
        entity = PERSON
        label = "Monthly flow"
        definition_period = periods.MONTH
        quantity_type = QuantityType.FLOW
        value_type = float
        set_input = helper
        formula = monthly_formula

    class AnnualResult(Variable):
        entity = PERSON
        label = "Annual result"
        value_type = float
        definition_period = periods.YEAR
        formula = annual_formula

    Flow.__name__ = "flow"
    AnnualResult.__name__ = "annual_result"

    def build():
        system = TaxBenefitSystem([PERSON])
        system.parameters = ParameterNode("", data={})
        system.add_variables(Flow, AnnualResult)
        return SimulationBuilder().build_default_simulation(system)

    annual = _period("2024")
    months = annual.get_subperiods(periods.MONTH)
    sim, raised = build(), build()
    for value, month in enumerate(months[:given_months], start=1):
        sim.set_input("flow", month, [value])
    base = _array(sim.calculate("annual_result", annual)).copy()
    original_months = [_array(sim.calculate("flow", month)).item() for month in months]
    # A total increase of 12 should add exactly 1 to each month's own value.
    for month, value in zip(months, original_months, strict=True):
        raised.set_input("flow", month, [value + 1])
    expected = (_array(raised.calculate("annual_result", annual)) - base) / 12

    result = _array(sim.derivative("annual_result", "flow", annual, delta=12))

    assert result.tolist() == pytest.approx(expected.tolist())
    assert _array(sim.calculate("annual_result", annual)).tolist() == base.tolist()
    final_months = [_array(sim.calculate("flow", month)).item() for month in months]
    assert final_months == original_months


@pytest.mark.parametrize(
    ("carry_over", "input_period", "input_value", "expected"),
    [
        (False, None, None, (0, 0)),
        (True, None, None, (0, 0)),
        (True, "2016-10", 3, (6, 3)),
        (True, "2016", 24, (24, 2)),
    ],
    ids=["no-carry", "carry", "older-input", "supplied-december"],
)
def test_annual_derivative_distributes_delta_across_date_eligible_months(
    isolated_tax_benefit_system,
    carry_over,
    input_period,
    input_value,
    expected,
):
    def december_formula(household: Population, period: periods.Period):
        return household("housing_allowance", period.first_month.offset(11))

    class DecemberAllowance(Variable):
        entity = Household
        label = "December housing allowance"
        definition_period = periods.YEAR
        value_type = float
        formula = december_formula

    DecemberAllowance.__name__ = "december_allowance"

    system = isolated_tax_benefit_system
    system.auto_carry_over_input_variables = carry_over
    system.add_variable(DecemberAllowance)
    sim = SimulationBuilder().build_default_simulation(system)
    annual = _period("2016")
    sim.set_input("rent", annual, [0])
    if input_period is not None:
        sim.set_input("housing_allowance", _period(input_period), [input_value])

    expected_annual, expected_december = expected
    annual_values = _array(sim.calculate("housing_allowance", annual))
    december_values = _array(sim.calculate("december_allowance", annual))
    assert annual_values.tolist() == [expected_annual]
    assert december_values.tolist() == [expected_december]
    result = _array(
        sim.derivative("housing_allowance", "housing_allowance", annual, delta=12)
    )
    december_result = _array(
        sim.derivative("december_allowance", "housing_allowance", annual, delta=12)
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
    def gap_formula(household: Population, period: periods.Period):
        sim = household.simulation
        december = period.first_month.offset(11)
        with sim.temporary_branch("december") as child:
            if child_input is not None:
                child.calculate("housing_allowance", december)
                november = december.offset(-1)
                child.set_input("housing_allowance", november, [child_input])
            in_child = child.calculate("housing_allowance", december)
        direct = household("housing_allowance", december)
        return _array(in_child) - _array(direct)

    class DecemberBranchGap(Variable):
        entity = Household
        label = "December housing allowance difference"
        definition_period = periods.YEAR
        value_type = float
        formula = gap_formula

    DecemberBranchGap.__name__ = "december_branch_gap"

    system = isolated_tax_benefit_system
    system.auto_carry_over_input_variables = carry_over
    system.add_variable(DecemberBranchGap)
    sim = SimulationBuilder().build_default_simulation(system)
    annual = _period("2016")
    sim.set_input("rent", annual, [0])
    if original_input is not None:
        sim = sim.get_branch("original")
        sim.set_input(
            "housing_allowance", annual.first_month.offset(9), [original_input]
        )

    np.testing.assert_array_equal(
        sim.calculate("december_branch_gap", annual), [expected_gap]
    )
    result = sim.derivative(
        "december_branch_gap", "housing_allowance", annual, delta=11
    )
    np.testing.assert_array_equal(result, [0])


def _zero_rent_simulation(
    system: TaxBenefitSystem,
    annual: periods.Period,
    *,
    october_allowance: int | None = None,
) -> Simulation:
    system.auto_carry_over_input_variables = True
    sim = SimulationBuilder().build_default_simulation(system)
    sim.set_input("rent", annual, [0])
    if october_allowance is not None:
        october = annual.first_month.offset(9)
        sim.set_input("housing_allowance", october, [october_allowance])
    return sim


def test_annual_derivative_direct_clone_honors_same_value_rewrite(
    isolated_tax_benefit_system,
):
    def december_formula(household: Population, period: periods.Period):
        sim = household.simulation
        november = period.first_month.offset(10)
        december = november.offset(1)
        warm, fresh = sim.clone(), sim.clone()
        warmed_result = warm.calculate("housing_allowance", december)
        np.testing.assert_array_equal(warmed_result, [3])
        for clone in (warm, fresh):
            value = _array(clone.calculate("housing_allowance", november))
            if value.item() == 1:
                clone.set_input("housing_allowance", november, [1])
        warm_result = warm.calculate("housing_allowance", december)
        fresh_result = fresh.calculate("housing_allowance", december)
        np.testing.assert_array_equal(warm_result, fresh_result)
        np.testing.assert_array_equal(household("housing_allowance", december), [3])
        return warm_result

    class DecemberAfterRewrite(Variable):
        entity = Household
        label = "December allowance after a November rewrite"
        definition_period = periods.YEAR
        value_type = float
        formula = december_formula

    DecemberAfterRewrite.__name__ = "december_after_rewrite"
    system = isolated_tax_benefit_system
    system.add_variable(DecemberAfterRewrite)
    annual = _period("2016")
    sim = _zero_rent_simulation(system, annual, october_allowance=3)
    december = annual.first_month.offset(11)

    np.testing.assert_array_equal(sim.calculate("december_after_rewrite", annual), [3])
    result = sim.derivative(
        "december_after_rewrite", "housing_allowance", annual, delta=11
    )
    np.testing.assert_allclose(result, [-2 / 11])
    np.testing.assert_array_equal(sim.calculate("housing_allowance", december), [3])


def test_annual_derivative_child_respects_deleted_allowance_history(
    isolated_tax_benefit_system,
):
    def december_formula(household: Population, period: periods.Period):
        sim = household.simulation
        november = period.first_month.offset(10)
        december = november.offset(1)
        with (
            sim.temporary_branch("repeat-december") as child,
            sim.temporary_branch("first-december") as fresh,
        ):
            value = _array(child.calculate("housing_allowance", november))
            if value.item() == 1:
                child.delete_arrays("housing_allowance", period)
                fresh.delete_arrays("housing_allowance", period)
                expected = [0]
            else:
                expected = [3]
            first_result = child.calculate("housing_allowance", december)
            np.testing.assert_array_equal(first_result, expected)
            warm_result = child.calculate("housing_allowance", december)
            fresh_result = fresh.calculate("housing_allowance", december)
            np.testing.assert_array_equal(warm_result, fresh_result)
        np.testing.assert_array_equal(household("housing_allowance", december), [3])
        return warm_result

    class DecemberAfterDeletion(Variable):
        entity = Household
        label = "December allowance after deleting the year's allowances"
        definition_period = periods.YEAR
        value_type = float
        formula = december_formula

    DecemberAfterDeletion.__name__ = "december_after_deletion"
    system = isolated_tax_benefit_system
    system.add_variable(DecemberAfterDeletion)
    annual = _period("2016")
    sim = _zero_rent_simulation(system, annual, october_allowance=3)
    october = annual.first_month.offset(9)

    original = sim.calculate("december_after_deletion", annual)
    np.testing.assert_array_equal(original, [3])
    result = sim.derivative(
        "december_after_deletion", "housing_allowance", annual, delta=11
    )
    np.testing.assert_allclose(result, [-3 / 11])
    np.testing.assert_array_equal(sim.calculate("housing_allowance", october), [3])


class InnerComparisonError(Exception):
    """Stop the inner comparison after its November input has changed."""


class RetainedChildrenError(Exception):
    def __init__(self, warm: Simulation, fresh: Simulation):
        super().__init__()
        self.warm = warm
        self.fresh = fresh


def test_annual_derivative_clears_retained_child_fallback_on_error(
    isolated_tax_benefit_system,
):
    def inner_formula(household: Population, period: periods.Period):
        november = period.first_month.offset(10)
        if _array(household("housing_allowance", november)).item() == 2:
            raise InnerComparisonError
        return household.filled_array(0)

    def outer_formula(household: Population, period: periods.Period):
        sim = household.simulation
        november = period.first_month.offset(10)
        december = november.offset(1)
        if _array(household("housing_allowance", november)).item() == 0:
            return household.filled_array(0)
        with pytest.raises(InnerComparisonError):
            sim.derivative(
                "inner_allowance_failure", "housing_allowance", period, delta=11
            )
        with (
            sim.temporary_branch("warm-december") as warm,
            sim.temporary_branch("fresh-december") as fresh,
        ):
            # The inner comparison reset its context but the outer one is active.
            np.testing.assert_array_equal(
                warm.calculate("housing_allowance", december), [0]
            )
            raise RetainedChildrenError(warm, fresh)

    class InnerAllowanceFailure(Variable):
        entity = Household
        label = "Inner comparison that raises after perturbing November"
        definition_period = periods.YEAR
        value_type = float
        formula = inner_formula

    class OuterAllowanceFailure(Variable):
        entity = Household
        label = "Outer comparison that retains its temporary children"
        definition_period = periods.YEAR
        value_type = float
        formula = outer_formula

    InnerAllowanceFailure.__name__ = "inner_allowance_failure"
    OuterAllowanceFailure.__name__ = "outer_allowance_failure"
    system = isolated_tax_benefit_system
    system.add_variables(InnerAllowanceFailure, OuterAllowanceFailure)
    annual = _period("2016")
    sim = _zero_rent_simulation(system, annual)
    december = annual.first_month.offset(11)

    with pytest.raises(RetainedChildrenError) as error:
        sim.derivative("outer_allowance_failure", "housing_allowance", annual, delta=11)

    warm, fresh = error.value.warm, error.value.fresh
    assert warm.parent_branch is fresh.parent_branch
    parent = warm.parent_branch
    assert parent is not None
    assert warm.branch_name not in parent.branches
    assert fresh.branch_name not in parent.branches
    warm_result = warm.calculate("housing_allowance", december)
    fresh_result = fresh.calculate("housing_allowance", december)
    np.testing.assert_array_equal(warm_result, fresh_result)
    np.testing.assert_array_equal(fresh_result, [1])
    np.testing.assert_array_equal(sim.calculate("housing_allowance", december), [0])


def test_nested_annual_derivative_keeps_outer_december_fallback():
    def combined_formula(person: Population, period: periods.Period):
        return _array(person("inner_flow", period)) + 12 * _array(
            person("outer_flow", period.first_month.offset(11))
        )

    def target_formula(person: Population, period: periods.Period):
        return person.simulation.derivative("combined", "inner_flow", period, delta=12)

    outer_flow = type(
        "outer_flow",
        (Variable,),
        {
            "entity": PERSON,
            "label": "Monthly outer flow",
            "definition_period": periods.MONTH,
            "value_type": float,
            "end": "2024-11-30",
            "set_input": set_input_divide_by_period,
        },
    )

    class InnerFlow(Variable):
        entity = PERSON
        label = "Monthly inner flow"
        definition_period = periods.MONTH
        value_type = float
        set_input = set_input_divide_by_period

    class Combined(Variable):
        entity = PERSON
        label = "Annual flow with December outer flow"
        definition_period = periods.YEAR
        value_type = float
        formula = combined_formula

    class Target(Variable):
        entity = PERSON
        label = "Annual derivative of combined flow"
        definition_period = periods.YEAR
        value_type = float
        formula = target_formula

    InnerFlow.__name__ = "inner_flow"
    Combined.__name__ = "combined"
    Target.__name__ = "target"

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.auto_carry_over_input_variables = True
    system.add_variables(outer_flow, InnerFlow, Combined, Target)
    sim = SimulationBuilder().build_default_simulation(system)
    annual = _period("2024")

    np.testing.assert_array_equal(sim.calculate("target", annual), [1])
    np.testing.assert_array_equal(
        sim.derivative("target", "outer_flow", annual, delta=11), [0]
    )


def test_annual_derivative_keeps_post_end_computed_values():
    class MonthlySource(Variable):
        entity = PERSON
        label = "Monthly source"
        definition_period = periods.MONTH
        value_type = float
        default_value = 4.0

    MonthlySource.__name__ = "monthly_source"
    flow = type(
        "flow",
        (Variable,),
        {
            "entity": PERSON,
            "label": "Monthly flow",
            "definition_period": periods.MONTH,
            "value_type": float,
            "end": "2024-11-30",
            "adds": ["monthly_source"],
        },
    )

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.auto_carry_over_input_variables = True
    system.add_variables(MonthlySource, flow)
    sim = SimulationBuilder().build_default_simulation(system)

    assert _array(sim.calculate("flow", _period("2024-12"))).tolist() == [4]
    result = _array(sim.derivative("flow", "flow", _period("2024"), delta=11))
    assert result.tolist() == [1]


def test_annual_derivative_keeps_post_end_uprating_from_original_inputs():
    flow = type(
        "flow",
        (Variable,),
        {
            "entity": PERSON,
            "label": "Monthly uprated flow",
            "definition_period": periods.MONTH,
            "value_type": float,
            "end": "2024-11-30",
            "uprating": "index",
        },
    )

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode(
        "", data={"index": {"values": {"2024-01-01": 1, "2024-12-01": 2}}}
    )
    system.add_variable(flow)
    sim = SimulationBuilder().build_default_simulation(system)
    sim.set_input("flow", _period("2024-01"), [5])

    annual = _period("2024")
    assert _array(sim.calculate("flow", annual)).tolist() == [65]
    result = _array(sim.derivative("flow", "flow", annual, delta=11))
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
    def monthly_formula(person: Population, period: periods.Period):
        return person.filled_array(core_value)

    class Flow(Variable):
        entity = PERSON
        label = "Monthly flow"
        definition_period = periods.MONTH
        value_type = float
        set_input = set_input_divide_by_period
        formula = monthly_formula

    Flow.__name__ = "flow"

    class SimulationWithMonthlyFallback(Simulation):
        def calculate(self, variable_name, period=None, map_to=None, decode_enums=None):
            assert period is not None
            period = _period(period)
            if (
                variable_name == "flow"
                and period.unit == periods.MONTH
                and period
                not in self.get_holder("flow").get_input_periods(self.branch_name)
            ):
                return np.array(monthly_values, dtype=np.float64)
            return super().calculate(
                variable_name, period, map_to, decode_enums=bool(decode_enums)
            )

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.add_variable(Flow)
    sim = SimulationWithMonthlyFallback(
        tax_benefit_system=system, populations=system.instantiate_entities()
    )
    SimulationBuilder().build_default_simulation(
        system, count=len(monthly_values), simulation=sim
    )

    annual = _period("2024")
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
        sim.derivative(
            "housing_allowance", "housing_allowance", _period("2017"), delta=12
        )


def test_annual_derivative_keeps_neutralized_input_behavior(
    isolated_tax_benefit_system,
):
    isolated_tax_benefit_system.neutralize_variable("salary")
    sim = SimulationBuilder().build_default_simulation(isolated_tax_benefit_system)

    with pytest.warns(Warning, match="salary, as it has been neutralized"):
        result = _array(sim.derivative("salary", "salary", _period("2017"), delta=12))

    assert result.tolist() == [0]


@pytest.mark.parametrize("period", ["2017-01", "2017"])
def test_derivative_of_unknown_variable_raises_value_error(
    isolated_tax_benefit_system, period
):
    sim = SimulationBuilder().build_default_simulation(isolated_tax_benefit_system)

    with pytest.raises(ValueError, match="Variable missing does not exist"):
        sim.derivative("salary", "missing", _period(period))


@pytest.mark.parametrize("read_dependency", [False, True], ids=["leaf", "dependency"])
def test_annual_derivative_reads_only_annual_microsimulation_weights(read_dependency):
    def flow_formula(household: Population, period: periods.Period):
        if read_dependency:
            return household.simulation.calculate("monthly_value", period)
        return household.filled_array(10)

    def weight_formula(household: Population, period: periods.Period):
        if period.start.month != 7:
            message = "Household weights require a July-start year"
            raise ValueError(message)
        return household.filled_array(1)

    class MonthlyValue(Variable):
        entity = Household
        label = "Monthly source value"
        definition_period = periods.MONTH
        value_type = float
        default_value = 10.0

    class Flow(Variable):
        entity = Household
        label = "Monthly flow"
        definition_period = periods.MONTH
        value_type = float
        set_input = set_input_divide_by_period
        formula = flow_formula

    class HouseholdWeight(Variable):
        entity = Household
        label = "July-start annual weight"
        definition_period = periods.YEAR
        value_type = float
        formula = weight_formula

    MonthlyValue.__name__ = "monthly_value"
    Flow.__name__ = "flow"
    HouseholdWeight.__name__ = "household_weight"

    system = TaxBenefitSystem([Household, Person])
    system.parameters = ParameterNode("", data={})
    system.add_variables(MonthlyValue, Flow, HouseholdWeight)
    sim = Microsimulation(
        tax_benefit_system=system,
        situation={
            "persons": {"p": {}},
            "households": {"h": {"parents": ["p"]}},
        },
    )

    result = sim.derivative("flow", "flow", _period("year:2024-07"), delta=12)

    assert isinstance(result, (np.ndarray, Series))
    assert result.tolist() == pytest.approx([1])


def test_annual_derivative_rejects_unrepresentable_monthly_delta():
    def monthly_formula(person: Population, period: periods.Period):
        return person.filled_array((-1) ** period.start.month * 2**24)

    class Flow(Variable):
        entity = PERSON
        label = "Monthly flow"
        definition_period = periods.MONTH
        value_type = float
        set_input = set_input_divide_by_period
        formula = monthly_formula

    Flow.__name__ = "flow"

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.add_variable(Flow)
    sim = SimulationBuilder().build_default_simulation(system)

    annual = _period("2024")
    assert _array(sim.calculate("flow", annual)).tolist() == [0]
    with pytest.raises(ValueError, match="perturbation"):
        sim.derivative("flow", "flow", annual, delta=1)


def test_month_end_annual_derivative_uses_unit_months(monkeypatch):
    def monthly_formula(person: Population, period: periods.Period):
        return person.filled_array(10)

    class Flow(Variable):
        entity = PERSON
        label = "Monthly flow"
        definition_period = periods.MONTH
        value_type = float
        set_input = set_input_divide_by_period
        formula = monthly_formula

    Flow.__name__ = "flow"

    annual = _period("year:2024-01-31")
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

        def add_unit_months(sim, name, period: periods.Period, *, decode_enums=False):
            if period == annual:
                return sum(
                    _array(sim.calculate(name, month))
                    for month in unit_subperiods(annual, periods.MONTH)
                )
            return calculate_add(sim, name, period, decode_enums=decode_enums)

        monkeypatch.setattr(periods.Period, "get_subperiods", grouped_subperiods)
        monkeypatch.setattr(
            periods.Period, "_get_unit_subperiods", unit_subperiods, raising=False
        )
        monkeypatch.setattr(Simulation, "calculate_add", add_unit_months)

    system = TaxBenefitSystem([PERSON])
    system.parameters = ParameterNode("", data={})
    system.add_variable(Flow)
    sim = SimulationBuilder().build_default_simulation(system)

    result = _array(sim.derivative("flow", "flow", annual, delta=12))

    assert result.tolist() == pytest.approx([1])
