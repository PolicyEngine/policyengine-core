from __future__ import annotations

import copy
import pickle
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import h5py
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
from tests.core.test_branch_input_fixed_point import _variable
from tests.fixtures.simulation_copy import load_pickle

if TYPE_CHECKING:
    from collections.abc import Callable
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


def _macro_simulation(
    folder: Path,
    opening_balance: int | None = None,
    *variables: type[Variable],
    simulation_type: type[TemplateSimulation] = TemplateSimulation,
) -> Simulation:
    system = CountryTaxBenefitSystem()
    system.add_variable(TwoMonths)
    for variable in (Deposit, cotisation, Monthly, January, *variables):
        system.add_variable(variable).exhaustive_parameter_dependencies = []
    simulation = simulation_type(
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


def test_macro_cache_writes_only_until_cutoff(tmp_path: Path) -> None:
    simulation = _macro_simulation(tmp_path, 1_000)
    january = periods.period("2015-01")
    november = periods.period("2020-11")
    assert january is not None
    assert november is not None
    tools.assert_near(simulation.calculate("Deposit", january), [1_001])
    tools.assert_near(simulation.calculate("cotisation", november), [1])
    cache = tmp_path / "savings_variable_cache"
    expected = {
        "Deposit_2015_default.h5": 1_001,
        "Deposit_2015-01_default.h5": 1_001,
        "cotisation_2020-11_default.h5": 1,
    }
    assert {p.name for p in cache.glob("*.h5")} == expected.keys()
    for name, value in expected.items():
        with h5py.File(cache / name, "r") as file:
            np.testing.assert_array_equal(np.asarray(file["values"]), [value])

    tools.assert_near(simulation.calculate("Deposit", november.this_year), [3])
    october = november.last_month
    tools.assert_near(simulation.calculate("cotisation", october), [1])
    assert simulation.get_array("cotisation", october) is not None
    assert ("cotisation", october) in simulation._fast_cache
    assert {p.name for p in cache.glob("*.h5")} == expected.keys()
    fresh = _macro_simulation(tmp_path, 1_000)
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
    assert not (cache / "January_2016-03_default.h5").exists()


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


@pytest.mark.parametrize(
    "key", ["2015", "2015-01", "year:2015", "month:2015-01", "2015-1"]
)
def test_macro_cache_respects_pending_string_period(tmp_path: Path, key: Any) -> None:
    simulation = _macro_simulation(tmp_path, 1_000)
    period = periods.period(key)
    assert period is not None
    # The set holds periods, but callers that aren't type-checked can add text,
    # which is why ``key`` is ``Any``.
    simulation.invalidated_caches.add(("Deposit", key))
    path = tmp_path / "savings_variable_cache" / f"Deposit_{period}_default.h5"
    tools.assert_near(simulation.calculate("Deposit", period), [1_001])
    assert not path.exists()
    tools.assert_near(simulation.calculate("Deposit", period), [1_001])
    assert path.exists()


def test_pending_invalidation_blocks_only_its_variable(tmp_path: Path) -> None:
    simulation = _macro_simulation(tmp_path, 1_000)
    november = periods.period("2020-11")
    assert november is not None
    simulation.invalidate_cache_entry("cotisation", november.last_month)
    tools.assert_near(simulation.calculate("cotisation", november), [1])
    cache = tmp_path / "savings_variable_cache"
    assert not list(cache.glob("*.h5"))
    simulation.invalidate_cache_entry("Deposit", november.this_year)
    tools.assert_near(simulation.calculate("cotisation", november.offset(1)), [2])
    assert (cache / "cotisation_2020-12_default.h5").exists()


def test_pending_rolling_year_blocks_twelve_month_alias(tmp_path: Path) -> None:
    def anchor(person: Population, period: periods.Period) -> np.ndarray:
        return person.empty_array() + period.start.month

    def build() -> Simulation:
        simulation = _macro_simulation(
            tmp_path, None, _variable("Anchor", periods.YEAR, anchor)
        )
        simulation.tax_benefit_system.get_variable(
            "Anchor"
        ).quantity_type = QuantityType.STOCK
        return simulation

    simulation = build()
    key: Any = "year:2015-02"
    alias = periods.period("month:2015-02:12")
    assert alias is not None
    simulation.invalidate_cache_entry("Anchor", key)
    tools.assert_near(simulation.calculate("Anchor", alias), [1])
    assert not list((tmp_path / "savings_variable_cache").glob("*.h5"))
    tools.assert_near(build().calculate("Anchor", key), [2])


@pytest.mark.parametrize(
    ("name", "key", "requested", "expected"),
    [
        ("Initial", "nonsense", "2015", 42),
        ("Deposit", None, "2015", 1_001),
        ("Deposit", None, "2015-01", 1_001),
    ],
)
def test_macro_cache_does_not_parse_pending_period(
    tmp_path: Path, name: str, key: Any, requested: str, expected: int
) -> None:
    def initial(person: Population, period: periods.Period) -> np.ndarray:
        return person.empty_array() + 42

    simulation = _macro_simulation(
        tmp_path, 1_000, _variable("Initial", periods.ETERNITY, initial)
    )
    period = periods.period(requested)
    assert period is not None
    simulation.invalidate_cache_entry(name, key)
    tools.assert_near(simulation.calculate(name, period), [expected])
    assert not list((tmp_path / "savings_variable_cache").glob("*.h5"))


def _macro_fixed_point(folder: Path) -> tuple[Simulation, list[str]]:
    simulation, calls = _fixed_point_simulation([40.0])
    simulation.dataset = _savings_dataset(folder)(require=True)
    simulation.is_over_dataset = True
    simulation.macro_cache_read = True
    outer = simulation.tax_benefit_system.get_variable("fp_outer")
    outer.exhaustive_parameter_dependencies = []
    return simulation, calls


@pytest.mark.parametrize("key", ["2020", "year:2020", None])
def test_macro_cache_respects_pending_fixed_point(tmp_path: Path, key: Any) -> None:
    simulation, calls = _macro_fixed_point(tmp_path)
    year = periods.period("2020")
    assert year is not None
    simulation.invalidated_caches.add(("fp_outer", key))
    path = tmp_path / "savings_variable_cache" / "fp_outer_2020_default.h5"
    tools.assert_near(simulation.calculate("fp_outer", year), [25])
    assert len(calls) >= 2
    assert not path.exists()
    tools.assert_near(simulation.calculate("fp_outer", year), [25])
    assert path.exists()


def _assert_fresh_matches_cold(
    folder: Path,
    build: Callable[[Path], Simulation],
    name: str,
    period: periods.Period,
    expected: float,
) -> None:
    # Record files before the fresh calculation can write its own result.
    files = list((folder / "savings_variable_cache").glob("*.h5"))
    cold = build(folder / "cold").calculate(name, period)
    tools.assert_near(cold, [expected])
    tools.assert_near(build(folder).calculate(name, period), cold)
    assert not files


@pytest.mark.parametrize("source", ["get_array", "ordinary", "branch", "eternity"])
@pytest.mark.parametrize("trace", [False, True])
def test_macro_cache_excludes_sibling_after_cutoff(
    tmp_path: Path, source: str, *, trace: bool
) -> None:
    year = periods.period("2018")
    assert year is not None
    earlier = year.offset(-2)

    def initial(person: Population, period: periods.Period) -> np.ndarray:
        return np.asarray(person("Deposit", earlier))

    def later(person: Population, period: periods.Period) -> np.ndarray:
        if source == "branch":
            branch = person.simulation.get_branch("aux")
            return np.asarray(branch.calculate("January", period.first_month)) + 10
        if source == "get_array":
            stored = person.simulation.get_array("Deposit", period)
            if stored is not None:
                return np.asarray(stored) + 10
        name = "Initial" if source == "eternity" else "Deposit"
        return np.asarray(person(name, period)) + 10

    def total(person: Population, period: periods.Period) -> np.ndarray:
        if source == "branch":
            branch = person.simulation.get_branch("aux")
            first = branch.calculate("January", period.first_month)
        else:
            first = person("Deposit", period)
        if source == "eternity":
            person("Initial", period)
        second = person("Later", earlier)
        fee = person("cotisation", period.first_month)
        return np.asarray(first) + np.asarray(second) + np.asarray(fee)

    def build(folder: Path) -> Simulation:
        simulation = _macro_simulation(
            folder,
            1_000,
            _variable("Initial", periods.ETERNITY, initial),
            _variable("Later", periods.YEAR, later),
            _variable("Total", periods.YEAR, total),
        )
        simulation.trace = trace
        return simulation

    simulation = build(tmp_path)
    tools.assert_near(simulation.calculate("Total", year), [15])
    tools.assert_near(simulation.get_array("Later", earlier), [11])
    tools.assert_near(simulation._fast_cache["Later", earlier], [11])
    _assert_fresh_matches_cold(tmp_path, build, "Later", earlier, 1_012)


def test_macro_cache_excludes_retained_branch_value(tmp_path: Path) -> None:
    def build(folder: Path) -> Simulation:
        return _macro_simulation(folder, 1_000).get_branch("x")

    year = periods.period("2018")
    february = periods.period("2016-02")
    assert year is not None
    assert february is not None
    branch = build(tmp_path)
    tools.assert_near(branch.calculate("Deposit", year), [3])
    tools.assert_near(branch.get_array("Deposit", february.this_year), [1])
    tools.assert_near(branch.calculate("Deposit", february), [1])
    _assert_fresh_matches_cold(tmp_path, build, "Deposit", february, 1_002)


def test_macro_cache_excludes_all_false_mask_after_cutoff(tmp_path: Path) -> None:
    def cap(person: Population, period: periods.Period) -> np.ndarray:
        return np.asarray(person("Deposit", period)) > 1_000

    def allowed(person: Population, period: periods.Period) -> np.ndarray:
        return person.empty_array() + 42

    def total(person: Population, period: periods.Period) -> np.ndarray:
        first = person("Deposit", period)
        second = person("Allowed", period.offset(-2).first_month)
        return np.asarray(first) + np.asarray(second)

    def build(folder: Path) -> Simulation:
        simulation = _macro_simulation(
            folder,
            1_000,
            _variable("Cap", periods.YEAR, cap),
            _variable("Allowed", periods.YEAR, allowed),
            _variable("Total", periods.YEAR, total),
        )
        variable = simulation.tax_benefit_system.get_variable("Allowed")
        variable.defined_for = "Cap"
        variable.quantity_type = QuantityType.STOCK
        return simulation

    year = periods.period("2018")
    february = periods.period("2016-02")
    assert year is not None
    assert february is not None
    simulation = build(tmp_path)
    tools.assert_near(simulation.calculate("Total", year), [3])
    tools.assert_near(simulation.get_array("Allowed", february.this_year), [0])
    tools.assert_near(simulation.calculate("Allowed", february), [0])
    _assert_fresh_matches_cold(tmp_path, build, "Allowed", february, 42)


@pytest.mark.parametrize(
    ("unit", "converted", "expected"),
    [(periods.MONTH, 12, 12_034), (periods.YEAR, 1 / 12, 93.5)],
)
def test_macro_cache_excludes_direct_flow_conversion(
    tmp_path: Path, unit: str, converted: float, expected: float
) -> None:
    def parts(person: Population, period: periods.Period) -> np.ndarray:
        return np.asarray(person("January", period.this_year))

    def view(person: Population, period: periods.Period) -> np.ndarray:
        requested = period if unit == periods.MONTH else period.first_month
        return np.asarray(person("Parts", requested)) + 10

    def build(folder: Path) -> Simulation:
        return _macro_simulation(
            folder,
            1_000,
            _variable("Parts", unit, parts),
            _variable("View", periods.YEAR, view),
        )

    simulation = build(tmp_path)
    year = periods.period("2016")
    assert year is not None
    tools.assert_near(simulation.calculate("January", year.offset(2).first_month), [3])
    if unit == periods.MONTH:
        simulation.calculate_add("Parts", year)
        requested = year
    else:
        simulation.calculate_divide("Parts", year.first_month)
        requested = year.first_month
    stored = simulation.get_array("Parts", requested)
    tools.assert_near(stored, [converted], absolute_error_margin=1e-6)
    tools.assert_near(
        simulation.calculate("View", year), [converted + 10], absolute_error_margin=1e-6
    )
    _assert_fresh_matches_cold(tmp_path, build, "View", year, expected)


def test_macro_cache_enabled_after_cutoff(tmp_path: Path) -> None:
    january = periods.period("2018-01")
    february = periods.period("2016-02")
    assert january is not None
    assert february is not None
    simulation = _macro_simulation(tmp_path)
    simulation.macro_cache_read = False
    tools.assert_near(simulation.calculate("January", january), [3])
    simulation.macro_cache_read = True
    tools.assert_near(simulation.calculate("January", february), [1])
    _assert_fresh_matches_cold(tmp_path, _macro_simulation, "January", february, 1_002)


@pytest.mark.parametrize("in_branch", [False, True])
def test_macro_cache_cutoff_stops_tree_and_unrelated_simulation(
    tmp_path: Path, *, in_branch: bool
) -> None:
    root = _macro_simulation(tmp_path)
    child = root.get_branch("x").get_branch("y")
    source, other = (child, root) if in_branch else (root, child)
    month = periods.period("2018-01")
    assert month is not None
    tools.assert_near(source.calculate("Deposit", month.this_year), [3])
    tools.assert_near(other.calculate("cotisation", month), [1])
    sibling = root.get_branch("new")
    tools.assert_near(sibling.calculate("cotisation", month.offset(1)), [1])
    unrelated = _macro_simulation(tmp_path)
    tools.assert_near(unrelated.calculate("cotisation", month.offset(2)), [1])
    assert not list((tmp_path / "savings_variable_cache").glob("*.h5"))


@pytest.mark.parametrize("in_clone", [False, True])
def test_macro_cache_cutoff_stops_existing_and_future_clones(
    tmp_path: Path, *, in_clone: bool
) -> None:
    root = _macro_simulation(tmp_path)
    root.baseline = root.get_branch("baseline")
    clone = root.clone()
    source, other = (clone, root) if in_clone else (root, clone)
    baseline = source.baseline
    assert baseline is not None
    month = periods.period("2018-01")
    assert month is not None
    tools.assert_near(baseline.calculate("Deposit", month.this_year), [3])
    late_clone = source.clone()
    tools.assert_near(source.calculate("cotisation", month), [1])
    tools.assert_near(late_clone.calculate("cotisation", month.offset(1)), [1])
    tools.assert_near(other.calculate("cotisation", month.offset(2)), [1])
    assert not list((tmp_path / "savings_variable_cache").glob("*.h5"))


@pytest.mark.parametrize("in_child", [False, True])
def test_macro_cache_nested_current_law_clone(
    tmp_path: Path, *, in_child: bool
) -> None:
    root = _macro_simulation(tmp_path)
    baseline = root.get_branch("baseline")
    root.baseline = baseline
    baseline.baseline = baseline.get_branch("deep")
    clone = root.clone()
    cloned_baseline = clone.baseline
    assert cloned_baseline is not None
    deep = cloned_baseline.baseline
    assert deep is not None
    source, other = (deep, clone) if in_child else (clone, deep)
    month = periods.period("2018-01")
    assert month is not None
    tools.assert_near(source.calculate("Deposit", month.this_year), [3])
    tools.assert_near(other.calculate("cotisation", month), [1])
    assert not list((tmp_path / "savings_variable_cache").glob("*.h5"))


def test_macro_cache_cutoff_during_branch_creation(tmp_path: Path) -> None:
    class PrecomputingSimulation(TemplateSimulation):
        def clone(self, *args: Any, **kwargs: Any) -> Simulation:
            branch = super().clone(*args, **kwargs)
            january = periods.period("2018-01")
            assert january is not None
            tools.assert_near(branch.calculate("January", january), [3])
            return branch

    def build(folder: Path) -> Simulation:
        return _macro_simulation(folder).get_branch("x")

    root = _macro_simulation(tmp_path, simulation_type=PrecomputingSimulation)
    branch = root.get_branch("x")
    february = periods.period("2016-02")
    assert february is not None
    tools.assert_near(branch.calculate("January", february), [1])
    _assert_fresh_matches_cold(tmp_path, build, "January", february, 1_002)


def test_macro_cache_assigned_current_law(tmp_path: Path) -> None:
    def later(person: Population, period: periods.Period) -> np.ndarray:
        baseline = person.simulation.current_law_simulation()
        return np.asarray(baseline.calculate("January", period.first_month)) + 10

    def build(folder: Path) -> Simulation:
        root = _macro_simulation(folder, None, _variable("Later", periods.YEAR, later))
        root.baseline = _macro_simulation(folder)
        return root

    root = build(tmp_path)
    year = periods.period("2016")
    assert year is not None
    baseline = root.current_law_simulation()
    tools.assert_near(baseline.calculate("January", year.offset(2).first_month), [3])
    tools.assert_near(root.calculate("Later", year), [11])
    _assert_fresh_matches_cold(tmp_path, build, "Later", year, 1_012)


def test_macro_cache_branch_in_legacy_pickle(tmp_path: Path) -> None:
    system = CountryTaxBenefitSystem()
    system.add_variable(January)
    system.add_variable(cotisation).exhaustive_parameter_dependencies = []
    root = SimulationBuilder().build_default_simulation(system)
    branch = root.get_branch("aux")
    # Master had no per-tree write flag. Attach the local dataset after loading.
    for simulation in (root, branch):
        simulation.__dict__.pop("_macro_writes", None)
    restored = load_pickle(pickle.dumps(root))
    restored.dataset = _savings_dataset(tmp_path)(require=True)
    restored.is_over_dataset = restored.macro_cache_read = True
    aux = restored.get_branch("aux")
    assert aux.parent_branch is restored
    aux.max_spiral_loops = 3
    month = periods.period("2018-01")
    assert month is not None
    tools.assert_near(aux.calculate("January", month), [3])
    tools.assert_near(restored.calculate("cotisation", month), [1])
    assert not list((tmp_path / "savings_variable_cache").glob("*.h5"))


class MinimalSimulation(Simulation):
    def __init__(self) -> None:
        self.values = [42]


def test_macro_cache_pickle_and_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    simulation = MinimalSimulation()
    assert simulation.__getstate__() == {"values": [42]}
    clean = pickle.dumps(simulation)
    assert load_pickle(clean).__dict__ == simulation.__dict__
    assert not Simulation._macro_writes_stopped

    year = periods.period("2018")
    assert year is not None
    tools.assert_near(_macro_simulation(tmp_path).calculate("Deposit", year), [3])
    stopped = pickle.dumps(simulation)
    assert copy.copy(simulation).values is simulation.values
    deep = copy.deepcopy(simulation)
    assert deep.values == simulation.values
    assert deep.values is not simulation.values
    assert deep.__dict__ == simulation.__dict__ == {"values": [42]}
    monkeypatch.setattr(Simulation, "_macro_writes_stopped", False)
    assert load_pickle(stopped).__dict__ == simulation.__dict__
    assert Simulation._macro_writes_stopped
    load_pickle(clean)
    assert Simulation._macro_writes_stopped


class SlottedSimulation(MinimalSimulation):
    __slots__ = ("values",)


def test_macro_cache_pickle_stops_another_process(tmp_path: Path) -> None:
    simulation = SlottedSimulation()
    assert load_pickle(pickle.dumps(simulation)).values == [42]
    year = periods.period("2018")
    assert year is not None
    tools.assert_near(_macro_simulation(tmp_path).calculate("Deposit", year), [3])
    # Template variable modules have process-specific names. Send a minimal
    # simulation so the new interpreter can import everything in the pickle.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import pickle
import sys
from policyengine_core.simulations import Simulation

assert not Simulation._macro_writes_stopped
simulation = pickle.load(sys.stdin.buffer)
assert simulation.values == [42]
assert Simulation._macro_writes_stopped
""",
        ],
        input=pickle.dumps(simulation),
        check=True,
    )


def test_macro_cache_cutoff_survives_drop(tmp_path: Path) -> None:
    simulation = _macro_simulation(tmp_path, 1_000)
    year = periods.period("2018")
    assert year is not None
    tools.assert_near(simulation.calculate("Deposit", year), [3])
    assert not simulation.invalidated_caches
    simulation.drop_computed_arrays()
    simulation.macro_cache_read = True
    tools.assert_near(simulation.calculate("Deposit", year.offset(-3)), [1_001])
    assert not list((tmp_path / "savings_variable_cache").glob("*.h5"))


def test_macro_cache_cutoff_stops_fixed_point_write(tmp_path: Path) -> None:
    simulation, calls = _macro_fixed_point(tmp_path)
    # Deposit itself has no exhaustive dependencies in this system.
    simulation.tax_benefit_system.add_variable(Deposit)
    simulation.max_spiral_loops = 3
    simulation.macro_cache_write = True
    year = periods.period("2020")
    assert year is not None
    tools.assert_near(simulation.calculate("Deposit", year), [3])
    tools.assert_near(simulation.calculate("fp_outer", year), [25])
    assert len(calls) >= 2
    assert not list((tmp_path / "savings_variable_cache").glob("*.h5"))
