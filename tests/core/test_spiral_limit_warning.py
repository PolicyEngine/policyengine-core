"""Warnings for earlier inputs beyond the spiral limit."""

import warnings

import pytest

from policyengine_core import periods, tools
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.errors import SpiralLimitWarning
from policyengine_core.simulations import Simulation, SimulationBuilder
from tests.core.test_cycles import Deposit, variable5, variable6


@pytest.fixture
def simulation() -> Simulation:
    system = CountryTaxBenefitSystem()
    system.add_variables(Deposit, variable5, variable6)
    return SimulationBuilder().build_default_simulation(system)


def _assert_silent(simulation: Simulation, year: int, expected: int) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SpiralLimitWarning)
        tools.assert_near(simulation.calculate("Deposit", year), [expected])
    assert not any(w.category is SpiralLimitWarning for w in caught)


@pytest.mark.parametrize("trace", [False, True])
def test_deposit_limit(simulation: Simulation, *, trace: bool) -> None:
    simulation.trace = trace
    simulation.macro_cache_read = False
    simulation.set_input("Deposit", periods.period(2024), [50_000])
    simulation.set_input("Deposit", periods.period(2020), [1])
    with pytest.warns(SpiralLimitWarning) as caught:
        tools.assert_near(simulation.calculate("Deposit", 2035), [10])
    assert len(caught) == 1
    message = str(caught[0].message)
    for part in (
        "Deposit",
        "2025",
        "10",
        "default",
        "2024",
        "wrong",
        "simulation.max_spiral_loops",
    ):
        assert part in message
    _assert_silent(simulation, 2036, 10)
    simulation.max_spiral_loops = 20
    _assert_silent(simulation, 2035, 50_011)


def test_no_input(simulation: Simulation) -> None:
    _assert_silent(simulation, 2035, 10)


def test_later_input_only(simulation: Simulation) -> None:
    simulation.set_input("Deposit", periods.period(2040), [50_000])
    _assert_silent(simulation, 2035, 10)


def test_mutual_reads(simulation: Simulation) -> None:
    # Each pair adds 5 + 6. Only the variable cut off warns on each request.
    simulation.max_spiral_loops = 1
    for name in ("variable5", "variable6"):
        simulation.set_input(name, periods.period("2024-01"), [100])
    for name in ("variable5", "variable6"):
        with pytest.warns(SpiralLimitWarning, match=name) as caught:
            tools.assert_near(simulation.calculate(name, "2025-01"), [11])
        assert len(caught) == 1


def test_branch_and_clone_warn_independently(simulation: Simulation) -> None:
    simulation.set_input("Deposit", periods.period(2020), [1])
    with pytest.warns(SpiralLimitWarning, match="2020"):
        simulation.calculate("Deposit", 2035)
    branch = simulation.get_branch("alternative")
    branch.set_input("Deposit", periods.period(2024), [50_000])
    with pytest.warns(SpiralLimitWarning, match="2024"):
        branch.calculate("Deposit", 2035)
    _assert_silent(branch, 2046, 10)
    with pytest.warns(SpiralLimitWarning, match="2020"):
        simulation.clone().calculate("Deposit", 2035)


def test_higher_limit_reaches_input_without_warning(simulation: Simulation) -> None:
    simulation.max_spiral_loops = 20
    simulation.set_input("Deposit", periods.period(2024), [50_000])
    _assert_silent(simulation, 2035, 50_011)
