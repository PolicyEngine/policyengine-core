"""Calculations over a year or month that doesn't start on its first day."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations.individual_sim import IndividualSim
from policyengine_core.variables import Variable
from tests.fixtures.option_caches import FLOW, MONTH, PROBE, STOCK, YEAR, make_probe


def _system(*variables: type[Variable]) -> CountryTaxBenefitSystem:
    system = CountryTaxBenefitSystem()
    for variable in variables:
        system.replace_variable(variable)
    return system


def _build(*variables: type[Variable]) -> Any:
    return SimulationBuilder().build_default_simulation(_system(*variables), count=2)


@pytest.mark.parametrize(
    ("unit", "requested", "first", "second"),
    [
        (MONTH, "month:1900-01-31:2", "1900-01", "1900-02"),
        (YEAR, "year:2012-02-29:2", "2012", "2013"),
    ],
)
def test_add_reads_calendar_inputs_across_missing_anniversaries(
    unit: str, requested: str, first: str, second: str
) -> None:
    sim = _build(make_probe(unit, FLOW))
    sim.set_input(PROBE, first, [7, 11])
    sim.set_input(PROBE, second, [13, 17])

    assert np.asarray(sim.calculate_add(PROBE, requested)).tolist() == [20, 28]


def test_add_counts_every_day_of_a_rolling_month() -> None:
    sim = _build(make_probe(periods.DAY, FLOW))
    sim.set_input(PROBE, "2023-02-28", [5, 9])

    # The month from 29 January runs to 28 February.
    requested = periods.period("month:2023-01-29")
    assert np.asarray(sim.calculate_add(PROBE, requested)).tolist() == [5, 9]


def test_monthly_stock_reads_the_twelfth_calendar_month() -> None:
    sim = _build(make_probe(MONTH, STOCK))
    sim.set_input(PROBE, "2025-06", [19, 23])

    assert np.asarray(sim.calculate(PROBE, "year:2024-07-31")).tolist() == [19, 23]


class rolling_annual_total(Variable):
    value_type = float
    entity = Person
    label = "100 a month, plus the months somebody entered"
    definition_period = YEAR

    def formula(person: Any, period: periods.Period, parameters: Any) -> Any:
        months = period.get_subperiods(MONTH)
        inputs = person.get_holder(PROBE).get_input_periods()
        return person.filled_array(100 * len(months)) + sum(
            person(PROBE, month) for month in months if month in inputs
        )


@pytest.mark.parametrize("requested", ["year:2024-01-02", "year:2024-01-31"])
def test_formula_finds_a_february_input_in_a_rolling_year(requested: str) -> None:
    sim = _build(make_probe(MONTH, FLOW), rolling_annual_total)
    # Core stores no calculated value for a period that starts mid-month.
    sim.opt_out_cache = True
    sim.tax_benefit_system.cache_blacklist = {"rolling_annual_total"}
    sim.set_input(PROBE, "2024-02", [600, 0])

    # policyengine-us looks for monthly premiums this way.
    assert np.asarray(sim.calculate("rolling_annual_total", requested)).tolist() == [
        1800,
        1200,
    ]


def test_individual_sim_repeats_monthly_inputs() -> None:
    individual: Any = IndividualSim(tax_benefit_system=_system(make_probe(MONTH, FLOW)))
    for value in (42, 17):
        individual.add_person(input_period="month:1900-01-31:2", probe=value)
    sim = SimulationBuilder().build_from_dict(
        individual.system, individual.situation_data
    )

    for month in ("1900-01", "1900-02"):
        assert np.asarray(sim.calculate(PROBE, month)).tolist() == [42, 17]


class household_weight(Variable):
    value_type = float
    entity = Household
    label = "Monthly household weight"
    definition_period = MONTH
    quantity_type = STOCK


@pytest.mark.parametrize("requested", ["year:2024-07-02:0", "year:2024-07-02:-1"])
def test_subsample_uses_dataset_weights_for_an_empty_period(requested: str) -> None:
    sim = _build(household_weight)
    sim.dataset = SimpleNamespace(time_period="2024-01")
    sim.tax_benefit_system.auto_carry_over_input_variables = False
    sim.set_input("household_weight", "2024-01", [5, 15])

    with patch("numpy.random.choice", wraps=np.random.choice) as choose:
        sim.subsample(n=1, seed=668, time_period=requested)

    assert choose.call_args.kwargs["p"].tolist() == [0.25, 0.75]
