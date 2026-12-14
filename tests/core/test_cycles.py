import contextvars
from collections.abc import Callable

import numpy as np
import pytest

from policyengine_core import periods, tools
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.errors import CycleError
from policyengine_core.populations import Population
from policyengine_core.simulations import Simulation, SimulationBuilder
from policyengine_core.variables import Variable
from tests.fixtures.branch_input_invalidation import _yearly, synthetic_simulation


@pytest.fixture
def reference_period():
    return periods.period("2013-01")


@pytest.fixture
def simulation(tax_benefit_system):
    return SimulationBuilder().build_default_simulation(tax_benefit_system)


# 1 <--> 2 with same period
class variable1(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "variable 1"

    def formula(person, period):
        return person("variable2", period)


class variable2(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "variable 2"

    def formula(person, period):
        return person("variable1", period)


# 3 <--> 4 with a period offset
class variable3(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "variable 3"

    def formula(person, period):
        return person("variable4", period.last_month)


class variable4(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "variable 4"

    def formula(person, period):
        return person("variable3", period)


# 5 -f-> 6 with a period offset
#   <---
class variable5(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "variable 5"

    def formula(person, period):
        variable6 = person("variable6", period.last_month)
        return 5 + variable6


class variable6(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "variable 6"

    def formula(person, period):
        variable5 = person("variable5", period)
        return 6 + variable5


class variable7(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "variable 7"

    def formula(person, period):
        variable5 = person("variable5", period)
        return 7 + variable5


# december cotisation depending on november value
class cotisation(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "cotisation"

    def formula(person, period):
        if period.start.month == 12:
            return 2 * person("cotisation", period.last_month)
        return person.empty_array() + 1


@pytest.fixture(scope="module", autouse=True)
def add_variables_to_tax_benefit_system(tax_benefit_system):
    tax_benefit_system.add_variables(
        variable1,
        variable2,
        variable3,
        variable4,
        variable5,
        variable6,
        variable7,
        cotisation,
    )


def test_pure_cycle(simulation, reference_period):
    with pytest.raises(CycleError):
        simulation.calculate("variable1", period=reference_period)


def test_spirals_result_in_default_value(simulation, reference_period):
    variable3 = simulation.calculate("variable3", period=reference_period)
    tools.assert_near(variable3, [0])


def test_spiral_heuristic(simulation: Simulation, reference_period):
    simulation.max_spiral_loops = 1
    variable5 = simulation.calculate("variable5", period=reference_period)
    variable6 = simulation.calculate("variable6", period=reference_period)
    variable6_last_month = simulation.calculate(
        "variable6", reference_period.last_month
    )
    tools.assert_near(variable5, [11])
    tools.assert_near(variable6, [11])
    tools.assert_near(variable6_last_month, [11])


def test_spiral_cache(simulation, reference_period):
    simulation.calculate("variable7", period=reference_period)
    cached_variable7 = simulation.get_holder("variable7").get_array(reference_period)
    assert cached_variable7 is not None


def test_cotisation_1_level(simulation, reference_period):
    month = reference_period.last_month
    simulation.max_spiral_loops = 1
    cotisation = simulation.calculate("cotisation", period=month)
    tools.assert_near(cotisation, [0])


@pytest.mark.parametrize("traced", [False, True])
def test_long_lookback_agrees_with_calculating_an_intermediate_year(
    *, traced: bool
) -> None:
    start = periods.Instant((2024, 1, 1)).period(periods.YEAR)
    inputs = {("p_spiral", start): (50_000, 10, 0)}
    cold = synthetic_simulation(inputs).clone(trace=traced)
    warm = synthetic_simulation(inputs)
    warm.calculate("p_spiral", start.offset(6))

    target = start.offset(11)
    expected = warm.calculate("p_spiral", target)
    np.testing.assert_array_equal(expected, [50_011, 21, 11])
    np.testing.assert_array_equal(cold.calculate("p_spiral", target), expected)


def test_read_only_lookback_stores_calculations_from_the_latest_input() -> None:
    start = periods.Instant((2024, 1, 1)).period(periods.YEAR)
    simulation = synthetic_simulation(
        {("p_spiral", start): (10,) * 3, ("p_spiral", start.offset(-3)): (50,) * 3}
    )
    simulation.make_read_only()
    target = start.offset(100)
    result = np.asarray(simulation.calculate("p_spiral", target))
    np.testing.assert_array_equal(result, [110] * 3)
    assert not result.flags.writeable
    holder = simulation.get_holder("p_spiral")
    assert holder.get_array(start.last_year) is None
    assert holder.is_derived(start.offset(1))
    assert set(holder.get_input_periods()) == {start, start.offset(-3)}


@pytest.mark.parametrize("traced", [False, True])
def test_two_variable_lookback_finishes_inside_a_temporary_branch(
    simulation: Simulation, reference_period: periods.Period, *, traced: bool
) -> None:
    calls: list[periods.Period] = []

    def in_branch(person: Population, year: periods.Period) -> np.ndarray:
        calls.append(year)
        assert len(calls) == 1
        with person.simulation.temporary_branch("lookback") as branch:
            result = branch.calculate("variable5", year.first_month)
            middle = reference_period.offset(5)
            branch.delete_arrays("variable5", middle)
            assert branch.get_array("variable5", middle) is None
            tools.assert_near(branch.calculate("variable5", middle), [20 + 5 * 11])
            return np.asarray(result)

    simulation = simulation.clone(trace=traced)
    simulation.tax_benefit_system.add_variable(_yearly("in_branch", in_branch))
    simulation.max_spiral_loops = 1
    simulation.set_input("variable5", reference_period, [20])
    target = reference_period.this_year.offset(1)
    # Each month adds 5 from variable5 and 6 from variable6.
    tools.assert_near(simulation.calculate("in_branch", target), [20 + 12 * 11])
    assert "lookback" not in simulation.branches
    assert simulation.get_array("variable5", target.first_month) is None


@pytest.mark.parametrize("years", [3, 6], ids=["during-retry", "during-fill"])
def test_skipping_the_input_retries_once_then_uses_the_original_limit(
    isolated_tax_benefit_system: CountryTaxBenefitSystem, years: int
) -> None:
    start = periods.Instant((2024, 1, 1)).period(periods.YEAR)
    target = start.offset(years)
    calls: list[periods.Period] = []

    def skip_input(person: Population, year: periods.Period) -> np.ndarray:
        calls.append(year)
        previous = year.last_year
        if previous == start:
            previous = previous.last_year
        return np.asarray(person("skip_input", previous)) + 1

    isolated_tax_benefit_system.add_variable(_yearly("skip_input", skip_input))
    simulation = SimulationBuilder().build_default_simulation(
        isolated_tax_benefit_system
    )
    simulation.max_spiral_loops = 2
    simulation.set_input("skip_input", start, [20])
    tools.assert_near(simulation.calculate("skip_input", target), [2])
    assert calls == [target, target.last_year, start.offset(1), start.last_year]
    simulation.delete_arrays("skip_input", start)
    calls.clear()
    tools.assert_near(simulation.calculate("skip_input", target), [2])
    assert calls == [target, target.last_year]
    simulation.set_input("skip_input", start.offset(1), [21])
    tools.assert_near(simulation.calculate("skip_input", target), [20 + years])


@pytest.fixture(params=[False, True], ids=["untraced", "traced"])
def recurrence(simulation: Simulation, request: pytest.FixtureRequest) -> Simulation:
    return simulation.clone(trace=request.param)


def _year(number: int) -> periods.Period:
    return periods.Instant((number, 1, 1)).period(periods.YEAR)


def _previous_year_plus_one(
    variable: str,
) -> Callable[[Population, periods.Period], np.ndarray]:
    def formula(person: Population, year: periods.Period) -> np.ndarray:
        return np.asarray(person(variable, year.last_year)) + 1

    return formula


def test_branch_lookback_preserves_parent_input_and_later_branch_result(
    recurrence: Simulation,
) -> None:
    parent = recurrence

    def x(person: Population, year: periods.Period) -> np.ndarray:
        if year.start.year <= 2010:
            return np.asarray(person("x", year.last_year)) + 1
        branch = person.simulation.get_branch("recurrence")
        return np.asarray(branch.calculate("a", year))

    def a(person: Population, year: periods.Period) -> np.ndarray:
        b = np.asarray(person("b", year))
        if year.start.year == 2010:
            return b + np.asarray(parent.calculate("x", year))
        return b + 1

    parent.tax_benefit_system.add_variables(
        _yearly("x", x), _yearly("a", a), _yearly("b", _previous_year_plus_one("a"))
    )
    branch = parent.get_branch("recurrence")
    parent.set_input("x", _year(2000), [0])
    branch.set_input("b", _year(2010), [40])
    parent.set_input("a", _year(2010), [999])
    assert branch.get_array("a", _year(2010)) is None

    parent.calculate("x", _year(2024))

    np.testing.assert_array_equal(parent.get_array("a", _year(2010)), [999])
    assert _year(2010) in parent.get_holder("a").get_input_periods()
    np.testing.assert_array_equal(branch.calculate("a", _year(2010)), [50])


def test_newer_b_input_does_not_displace_the_a_input(recurrence: Simulation) -> None:
    def a(person: Population, year: periods.Period) -> np.ndarray:
        if year.start.year <= 2010:
            return np.asarray(person("a", year.last_year)) + 1
        return np.asarray(person("b", year)) + 1

    recurrence.tax_benefit_system.add_variables(
        _yearly("a", a), _yearly("b", _previous_year_plus_one("a"))
    )
    recurrence.set_input("a", _year(1999), [40])
    recurrence.set_input("b", _year(2010), [100])
    np.testing.assert_array_equal(recurrence.calculate("a", _year(2024)), [79])


def test_credit_override_keeps_the_earlier_total(recurrence: Simulation) -> None:
    def total(person: Population, year: periods.Period) -> np.ndarray:
        return np.asarray(person("credit", year)) + np.asarray(
            person("total", year.last_year)
        )

    def credit(person: Population, year: periods.Period) -> np.ndarray:
        return np.minimum(person("total", year.last_year), 5)

    recurrence.tax_benefit_system.add_variables(
        _yearly("total", total), _yearly("credit", credit)
    )
    recurrence.set_input("total", _year(2000), [40])
    recurrence.set_input("credit", _year(2012), [10])
    np.testing.assert_array_equal(recurrence.calculate("total", _year(2025)), [170])


def test_independent_index_uses_its_own_input(recurrence: Simulation) -> None:
    def amount(person: Population, year: periods.Period) -> np.ndarray:
        return np.asarray(person("basis", year)) + np.asarray(person("index", year))

    recurrence.tax_benefit_system.add_variables(
        _yearly("amount", amount),
        _yearly("basis", _previous_year_plus_one("amount")),
        _yearly("index", _previous_year_plus_one("index")),
    )
    recurrence.set_input("amount", _year(1999), [5])
    recurrence.set_input("basis", _year(2010), [40])
    recurrence.set_input("index", _year(1990), [0])
    np.testing.assert_array_equal(recurrence.calculate("amount", _year(2024)), [459])


def test_copied_context_keeps_normal_lookback_and_fallback(
    recurrence: Simulation, simulation: Simulation
) -> None:
    saved: list[contextvars.Context] = []

    def a(person: Population, year: periods.Period) -> np.ndarray:
        if year.start.year == 2010:
            saved.append(contextvars.copy_context())
        return np.asarray(person("b", year)) + 1

    recurrence.tax_benefit_system.add_variables(
        _yearly("a", a), _yearly("b", _previous_year_plus_one("a"))
    )
    recurrence.set_input("b", _year(2010), [40])
    recurrence.calculate("a", _year(2024))
    recurrence.calculate("a", _year(2010))
    context = saved[0]

    fresh = simulation.clone(trace=recurrence.trace)
    fresh.tax_benefit_system.add_variable(_yearly("r", _previous_year_plus_one("r")))
    fresh.set_input("r", _year(2010), [40])
    np.testing.assert_array_equal(context.run(fresh.calculate, "r", _year(2024)), [54])
    np.testing.assert_array_equal(
        context.run(recurrence.calculate, "a", _year(2009)), [20]
    )
