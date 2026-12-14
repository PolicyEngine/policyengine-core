from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from policyengine_core import periods, tools
from policyengine_core.country_template import CountryTaxBenefitSystem, entities
from policyengine_core.country_template import Simulation as TemplateSimulation
from policyengine_core.data import Dataset
from policyengine_core.errors import CycleError
from policyengine_core.simulations import Simulation, SimulationBuilder
from policyengine_core.variables import Variable

if TYPE_CHECKING:
    from pathlib import Path

    from policyengine_core.populations import Population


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


def _annual_deposit(person: Population, period: periods.Period) -> np.ndarray:
    return np.asarray(person("Deposit", period.last_year)) + 1


class Deposit(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.YEAR
    label = "Deposit"
    formula = _annual_deposit


def _macro_simulation(folder: Path, opening_balance: int | None = None) -> Simulation:
    class Savings(Dataset):
        name = "savings"
        label = "Savings"
        file_path = folder / "savings.h5"
        data_format = Dataset.TIME_PERIOD_ARRAYS

        def generate(self) -> None:
            data = {
                "person_id": {periods.ETERNITY: [0]},
                "household_id": {periods.ETERNITY: [0]},
                "person_household_id": {periods.ETERNITY: [0]},
            }
            if opening_balance is not None:
                data["Deposit"] = {"2014": [opening_balance]}
            self.save_dataset(data)

    system = CountryTaxBenefitSystem()
    system.add_variable(Deposit).exhaustive_parameter_dependencies = []
    system.add_variable(cotisation).exhaustive_parameter_dependencies = []
    simulation = TemplateSimulation(tax_benefit_system=system, dataset=Savings)
    simulation.macro_cache_read = True
    simulation.max_spiral_loops = 3
    return simulation


def test_macro_cache_spiral_matches_cold_calculation(tmp_path: Path) -> None:
    year = periods.period("2021")
    assert year is not None
    cold = _macro_simulation(tmp_path / "cold").calculate("Deposit", year)
    tools.assert_near(cold, [3])

    simulation = _macro_simulation(tmp_path)
    tools.assert_near(simulation.calculate("Deposit", year.last_year), [3])
    assert simulation.get_holder("Deposit").get_array(year.last_year) is None
    assert ("Deposit", year.last_year) not in simulation._fast_cache
    same = simulation.calculate("Deposit", year)
    fresh = _macro_simulation(tmp_path).calculate("Deposit", year)
    tools.assert_near([same, fresh], [cold, cold])


def test_macro_cache_excludes_spiral_default(tmp_path: Path) -> None:
    start = periods.period("2015")
    assert start is not None
    simulation = _macro_simulation(tmp_path, 1_000)
    tools.assert_near(simulation.calculate("Deposit", start.offset(3)), [3])

    fresh = _macro_simulation(tmp_path, 1_000)
    tools.assert_near(fresh.calculate("Deposit", start), [1_001])


def test_macro_cache_keeps_only_unaffected_values(tmp_path: Path) -> None:
    simulation = _macro_simulation(tmp_path)
    november = periods.period("2020-11")
    assert november is not None
    simulation.calculate("Deposit", november.this_year)
    tools.assert_near(simulation.calculate("cotisation", november), [1])
    assert simulation.get_holder("cotisation").get_array(november) is not None
    assert ("cotisation", november) in simulation._fast_cache

    cache = tmp_path / "savings_variable_cache"
    assert [p.name for p in cache.glob("*.h5")] == ["cotisation_2020-11_default.h5"]
    fresh = _macro_simulation(tmp_path)
    tools.assert_near(fresh.calculate("cotisation", november), [1])
    # A macro-cache hit returns before running the formula or storing its result.
    assert fresh.get_holder("cotisation").get_array(november) is None
