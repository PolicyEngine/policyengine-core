"""Exercise decimal cutoffs through period conversion, storage and aggregation."""

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.holders import helpers, set_input_divide_by_period
from policyengine_core.populations import ADD, DIVIDE, population
from policyengine_core.simulations import SimulationBuilder, simulation
from policyengine_core.tools.simulation_dumper import (
    dump_simulation,
    restore_simulation,
)
from policyengine_core.variables import Variable

YEAR_2026 = periods.Instant((2026, 1, 1)).period(periods.YEAR)


class AnnualFunds(Variable):
    label = "Annual funds"
    value_type = float
    unit = "currency-USD"
    definition_period = periods.YEAR
    entity = Person


class SplitFunds(Variable):
    label = "Monthly funds from a larger period input"
    value_type = float
    unit = "currency-USD"
    definition_period = periods.MONTH
    set_input = set_input_divide_by_period
    entity = Person


def monthly_funds(person, period):
    return person("AnnualFunds", period, options=[DIVIDE])


class MonthlyFunds(Variable):
    label = "Monthly funds from the annual flow"
    value_type = float
    unit = "currency-USD"
    definition_period = periods.MONTH
    entity = Person
    formula = monthly_funds


def monthly_limit(person, period):
    return person("MonthlyFunds", period) * 1.38


class MonthlyLimit(Variable):
    label = "Monthly limit at 138 percent"
    value_type = float
    unit = "currency-USD"
    definition_period = periods.MONTH
    entity = Person
    formula = monthly_limit


def combined_funds(household, period):
    return household.sum(household.members("AnnualFunds", period))


class CombinedFunds(Variable):
    label = "Household members' funds"
    value_type = float
    unit = "currency-USD"
    definition_period = periods.YEAR
    entity = Household
    formula = combined_funds


@pytest.fixture
def fraction_system(isolated_tax_benefit_system, monkeypatch):
    for module in (population, simulation):
        monkeypatch.setattr(module, "PRECISION", "fraction")
    monkeypatch.setattr(helpers, "PRECISION", "fraction")
    system = isolated_tax_benefit_system
    variables = (AnnualFunds, SplitFunds, MonthlyFunds, MonthlyLimit, CombinedFunds)
    for variable in variables:
        system.add_variable(variable)
        system.variables[variable.__name__].dtype = np.float64
    return system


def assert_cutoff(amounts, limit):
    np.testing.assert_array_equal(amounts < limit, [True, False, False])
    np.testing.assert_array_equal(amounts <= limit, [True, True, False])


@pytest.mark.parametrize("source", ["MonthlyFunds", "SplitFunds"])
def test_monthly_cutoff_after_division(fraction_system, source):
    sim = SimulationBuilder().build_default_simulation(fraction_system, count=3)
    name = "AnnualFunds" if source == "MonthlyFunds" else "SplitFunds"
    # The three exact monthly amounts are 2,000.01, 2,000.02 and 2,000.03.
    sim.set_input(name, YEAR_2026, [24_000.12, 24_000.24, 24_000.36])
    assert_cutoff(sim.calculate(source, YEAR_2026.first_month), 2_000.02)


@pytest.mark.parametrize(
    "annual", [(15_649.99, 15_650, 15_650.01), (27_319.99, 27_320, 27_320.01)]
)
def test_add_recovers_annual_cutoff_from_repeating_months(fraction_system, annual):
    # Summing twelve binary twelfths can miss the total on either side.
    sim = SimulationBuilder().build_default_simulation(fraction_system, count=3)
    sim.set_input("SplitFunds", YEAR_2026, annual)
    total = sim.persons("SplitFunds", YEAR_2026, options=[ADD])
    assert_cutoff(total, annual[1])
    np.testing.assert_array_equal(sim.calculate("SplitFunds", YEAR_2026), annual)


def test_monthly_limit_from_cached_repeating_twelfth(fraction_system, make_simulation):
    sim = make_simulation(fraction_system, {"AnnualFunds": [27_320]}, "2026")
    # Compute and store the repeating monthly amount before applying the rate.
    monthly = sim.calculate("MonthlyFunds", YEAR_2026.first_month)
    assert type(monthly) is np.ndarray
    assert sim.calculate("MonthlyFunds", YEAR_2026.first_month) is monthly
    # $27,320 * 138 / 1,200 = $3,141.80 exactly.
    limit = sim.calculate("MonthlyLimit", YEAR_2026.first_month)
    assert_cutoff(np.array([3_141.79, 3_141.80, 3_141.81]), limit)


@pytest.mark.parametrize(
    ("first", "second", "limit"),
    [
        (0.10, (0.19, 0.20, 0.21), 0.30),
        (9_000.03, (5_909.96, 5_909.97, 5_909.98), 14_910),
    ],
)
def test_household_cutoff_after_summing_members(fraction_system, first, second, limit):
    persons, households = {}, {}
    for index, amount in enumerate(second):
        a, b = f"a{index}", f"b{index}"
        persons[a] = {"AnnualFunds": {"2026": first}}
        persons[b] = {"AnnualFunds": {"2026": amount}}
        households[f"h{index}"] = {"parents": [a, b]}
    sim = SimulationBuilder().build_from_entities(
        fraction_system, {"persons": persons, "households": households}
    )
    assert_cutoff(sim.calculate("CombinedFunds", YEAR_2026), limit)


def test_role_filtered_sums_apply_precision_per_household(fraction_system):
    # The first family needs the integer calculation. A sub-cent amount in
    # another family must keep its own value without disabling the first.
    amounts = [0.1, 0.2, 2.0, 0.00001, 3.0, 4.0]
    persons = {
        str(i): {"AnnualFunds": {"2026": value}} for i, value in enumerate(amounts)
    }
    households = {
        "a": {"parents": ["0", "1"], "children": ["2"]},
        "b": {"parents": ["3", "4"]},
        "c": {"children": ["5"]},
    }
    sim = SimulationBuilder().build_from_entities(
        fraction_system, {"persons": persons, "households": households}
    )
    household = sim.populations["household"]
    members = sim.persons("AnnualFunds", YEAR_2026)
    np.testing.assert_array_equal(
        household.sum(members, role=Household.PARENT), [0.3, 3.00001, 0]
    )
    np.testing.assert_array_equal(
        household.sum(members, role=Household.CHILD), [2, 0, 4]
    )


def test_large_cent_values_survive_storage_and_restoration(fraction_system, tmp_path):
    annual = [272_879.99, 272_880.00, 272_880.01]
    sim = SimulationBuilder().build_default_simulation(fraction_system, count=3)
    sim.set_input("AnnualFunds", YEAR_2026, annual)
    dump_simulation(sim, str(tmp_path))
    restored = restore_simulation(str(tmp_path), fraction_system)
    values = restored.calculate("AnnualFunds", YEAR_2026)
    assert type(values) is np.ndarray
    assert values.dtype == np.float64
    assert_cutoff(values, 272_880)


def test_known_month_and_eleven_equal_shares_recover_original_year(fraction_system):
    sim = SimulationBuilder().build_default_simulation(fraction_system, count=3)
    annual = np.array([15_649.99, 15_650, 15_650.01])
    sim.set_input("SplitFunds", YEAR_2026.first_month, [100, 100, 100])
    sim.set_input("SplitFunds", YEAR_2026, annual)
    total = sim.persons("SplitFunds", YEAR_2026, options=[ADD])
    np.testing.assert_array_equal(total, annual)
    # With all months supplied, this should pass the consistency check.
    sim.set_input("SplitFunds", YEAR_2026, annual)
