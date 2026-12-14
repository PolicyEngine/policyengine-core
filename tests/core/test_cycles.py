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
from policyengine_core.variables import QuantityType, Variable
from tests.core.test_branch_input_fixed_point import (
    _simulation as _fixed_point_simulation,
)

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


def _monthly(person: Population, period: periods.Period) -> np.ndarray:
    if str(period) == "2014-12":
        return person.empty_array() + 1_000
    return np.asarray(person("Monthly", period.last_year)) + 1


class Monthly(Variable):
    value_type = int
    entity = entities.Person
    definition_period = periods.MONTH
    label = "Monthly"
    formula = _monthly


def _january(person: Population, period: periods.Period) -> np.ndarray:
    if str(period) == "2014":
        return person.empty_array() + 1_000
    return np.asarray(person("January", period.last_year.first_month)) + 1


class January(Variable):
    value_type = float
    entity = entities.Person
    definition_period = periods.YEAR
    quantity_type = QuantityType.STOCK
    label = "January"
    formula = _january


def _two_months(person: Population, period: periods.Period) -> np.ndarray:
    first = person("January", period.first_month)
    second = person("January", period.offset(-2).first_month.offset(1))
    return np.asarray(first) + np.asarray(second)


class TwoMonths(Variable):
    value_type = float
    entity = entities.Person
    definition_period = periods.YEAR
    label = "Two months"
    formula = _two_months


def _savings_dataset(folder: Path, opening_balance: int | None = None) -> type[Dataset]:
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

    return Savings


def _macro_simulation(folder: Path, opening_balance: int | None = None) -> Simulation:
    system = CountryTaxBenefitSystem()
    system.add_variable(TwoMonths)
    for variable in (Deposit, cotisation, Monthly, January):
        system.add_variable(variable).exhaustive_parameter_dependencies = []
    simulation = TemplateSimulation(
        tax_benefit_system=system, dataset=_savings_dataset(folder, opening_balance)
    )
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


@pytest.mark.parametrize(
    ("name", "requested", "later", "expected"),
    [
        ("Monthly", "2018-12", "2015-12", 1_001),
        ("Deposit", "2018-01", "2019", 3),
        ("January", "2018-01", "2015", 1_001),
    ],
)
def test_macro_cache_excludes_converted_spiral_sources(
    tmp_path: Path, name: str, requested: str, later: str, expected: int
) -> None:
    first = periods.period(requested)
    follow_up = periods.period(later)
    assert first is not None
    assert follow_up is not None
    simulation = _macro_simulation(tmp_path, 1_000)
    tools.assert_near(simulation.calculate(name, first), [3])
    files = list((tmp_path / "savings_variable_cache").glob("*.h5"))

    cold = _macro_simulation(tmp_path / "cold", 1_000).calculate(name, follow_up)
    tools.assert_near(cold, [expected])
    fresh = _macro_simulation(tmp_path, 1_000)
    tools.assert_near(fresh.calculate(name, follow_up), cold)
    assert not files


@pytest.mark.parametrize("separate_calls", [False, True])
def test_macro_cache_excludes_reused_stock_source(
    tmp_path: Path, *, separate_calls: bool
) -> None:
    year = periods.period("2018")
    february = periods.period("2016-02")
    assert year is not None
    assert february is not None
    simulation = _macro_simulation(tmp_path)
    # January 2018 hits the cutoff. February 2016 then reuses the temporary
    # annual value in the holder without hitting another cutoff.
    if separate_calls:
        tools.assert_near(simulation.calculate("January", year.first_month), [3])
        tools.assert_near(simulation.calculate("January", february), [1])
    else:
        tools.assert_near(simulation.calculate("TwoMonths", year), [4])
    cache = tmp_path / "savings_variable_cache"
    assert not list(cache.glob("*.h5"))
    fresh = _macro_simulation(tmp_path)
    tools.assert_near(fresh.calculate("January", february), [1_002])
    simulation.delete_arrays("January")
    march = february.offset(1)
    tools.assert_near(simulation.calculate("January", march), [1_002])
    assert (cache / "January_2016-03_default.h5").exists()


@pytest.mark.parametrize(
    ("name", "requested"), [("Monthly", "2018"), ("January", "2018-01")]
)
def test_macro_cache_excludes_flow_from_invalid_source(
    tmp_path: Path, name: str, requested: str
) -> None:
    simulation = _macro_simulation(tmp_path)
    simulation.tax_benefit_system.get_variable(name).quantity_type = QuantityType.FLOW
    # Both the conversion and its source count towards the limit. The walk
    # stops at the source before reaching the outermost conversion.
    simulation.max_spiral_loops = 2
    period = periods.period(requested)
    assert period is not None
    simulation.calculate(name, period)
    cache = tmp_path / "savings_variable_cache"
    assert not list(cache.glob("*.h5"))


@pytest.mark.parametrize("state", ["missing", "none"])
def test_macro_cache_without_invalidations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    simulation = _macro_simulation(tmp_path)
    # A subclass can build the dataset without initializing either cache.
    del simulation._fast_cache
    if state == "missing":
        del simulation.invalidated_caches
    else:
        monkeypatch.setattr(simulation, "invalidated_caches", None)
    november = periods.period("2020-11")
    assert november is not None
    tools.assert_near(simulation.calculate("cotisation", november), [1])
    fresh = _macro_simulation(tmp_path)
    tools.assert_near(fresh.calculate("cotisation", november), [1])
    assert fresh.get_array("cotisation", november) is None


@pytest.mark.parametrize("key", ["2015", "2015-01"], ids=["ordinary", "converted"])
def test_macro_cache_respects_pending_string_period(tmp_path: Path, key: str) -> None:
    simulation = _macro_simulation(tmp_path, 1_000)
    period = periods.period(key)
    assert period is not None
    # invalidate_cache_entry keeps the caller's raw string in the set.
    simulation.invalidated_caches.add(("Deposit", key))
    path = tmp_path / "savings_variable_cache" / f"Deposit_{key}_default.h5"
    tools.assert_near(simulation.calculate("Deposit", period), [1_001])
    assert not path.exists()
    tools.assert_near(simulation.calculate("Deposit", period), [1_001])
    assert path.exists()


def test_macro_cache_respects_pending_fixed_point(tmp_path: Path) -> None:
    simulation, calls = _fixed_point_simulation([40.0])
    simulation.dataset = _savings_dataset(tmp_path)(require=True)
    simulation.is_over_dataset = True
    simulation.macro_cache_read = True
    outer = simulation.tax_benefit_system.get_variable("fp_outer")
    outer.exhaustive_parameter_dependencies = []
    year = periods.period("2020")
    assert year is not None
    simulation.invalidated_caches.add(("fp_outer", "2020"))
    path = tmp_path / "savings_variable_cache" / "fp_outer_2020_default.h5"
    tools.assert_near(simulation.calculate("fp_outer", year), [25])
    assert len(calls) >= 2
    assert not path.exists()
    tools.assert_near(simulation.calculate("fp_outer", year), [25])
    assert path.exists()
