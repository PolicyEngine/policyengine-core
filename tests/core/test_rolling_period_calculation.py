from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.country_template.entities import Household, Person
from policyengine_core.parameters import Parameter
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.simulations.individual_sim import IndividualSim
from policyengine_core.variables import Variable
from tests.fixtures.option_caches import FLOW, MONTH, PROBE, STOCK, YEAR, make_probe


def make_system(*variables):
    system = CountryTaxBenefitSystem()
    for variable in variables:
        system.replace_variable(variable)
    return system


def build(*variables):
    return SimulationBuilder().build_default_simulation(
        make_system(*variables), count=2
    )


@pytest.mark.parametrize(
    "unit, requested, first, second",
    [
        (MONTH, "month:1900-01-31:2", "1900-01", "1900-02"),
        (YEAR, "year:2012-02-29:2", "2012", "2013"),
    ],
)
def test_add_across_missing_anniversaries(unit, requested, first, second):
    sim = build(make_probe(unit, FLOW))
    sim.set_input(PROBE, first, [7, 11])
    sim.set_input(PROBE, second, [13, 17])

    # The two calendar inputs sum to the same values as on master.
    assert sim.calculate_add(PROBE, requested).tolist() == [20, 28]


def test_add_reads_inputs_at_rolling_year_anniversaries():
    sim = build(make_probe(YEAR, FLOW))
    sim.set_input(PROBE, "2024", [1, 2])
    sim.set_input(PROBE, "year:2024-07", [7, 11])
    sim.set_input(PROBE, "year:2025-07", [13, 17])

    # July anniversaries are valid year starts for both input values.
    assert sim.calculate_add(PROBE, "year:2024-07:2").tolist() == [20, 28]


def test_monthly_stock_at_rolling_year_end():
    sim = build(make_probe(MONTH, STOCK))
    sim.set_input(PROBE, "2025-06", [19, 23])

    # June is the twelfth calendar month from July, as on master.
    assert sim.calculate(PROBE, "year:2024-07-31").tolist() == [19, 23]


class probe_start_day(Variable):
    value_type = int
    entity = Person
    label = "Start day of the requested month"
    definition_period = MONTH

    def formula(person, period):
        return person.filled_array(period.start.day)


@pytest.mark.parametrize(
    "requested, final_day",
    [("year:2024-07-02", 2), ("year:2024-01-31", 31)],
)
def test_monthly_stock_keeps_valid_final_anniversary(requested, final_day):
    sim = build(probe_start_day)
    sim.opt_out_cache = True
    sim.tax_benefit_system.cache_blacklist = {"probe_start_day"}

    assert sim.calculate("probe_start_day", requested).tolist() == [final_day] * 2


@pytest.mark.parametrize("read_calendar_first", [False, True])
def test_midmonth_add_is_independent_of_cache(read_calendar_first):
    sim = build(probe_start_day)
    variable = "probe_start_day"
    if read_calendar_first:
        assert sim.calculate(variable, "2024-01").tolist() == [1, 1]

    # The requested rolling month starts on January 2.
    assert sim.calculate_add(variable, "month:2024-01-02").tolist() == [2, 2]
    assert sim.calculate(variable, "2024-01").tolist() == [1, 1]
    sim.set_input(variable, "2024-01", [7, 11])
    assert sim.calculate_add(variable, "month:2024-01-02").tolist() == [7, 11]


def test_individual_sim_repeats_monthly_inputs():
    individual = IndividualSim(tax_benefit_system=make_system(make_probe(MONTH, FLOW)))
    for value in (42, 17):
        individual.add_person(input_period="month:1900-01-31:2", probe=value)
    sim = SimulationBuilder().build_from_dict(
        individual.system, individual.situation_data
    )

    # Master writes the supplied values in both calendar months.
    for month in ("1900-01", "1900-02"):
        assert sim.calculate(PROBE, month).tolist() == [42, 17]


class household_weight(Variable):
    value_type = float
    entity = Household
    label = "Monthly household weight"
    definition_period = MONTH
    quantity_type = STOCK


def test_subsample_selects_rolling_year_weights():
    sim = build(household_weight)
    sim.dataset = SimpleNamespace(time_period="2024-01")
    sim.set_input("household_weight", "2024-01", [5, 15])
    sim.set_input("household_weight", "2025-06", [20, 10])
    requested = periods.period("year:2024-07-02")

    # Master selects the requested year and reads its twelfth calendar month.
    selected = sim._subsample_weight_period(requested)
    assert selected == requested
    assert sim.calculate("household_weight", selected).tolist() == [20, 10]
    with patch("numpy.random.choice", wraps=np.random.choice) as choose:
        sim.subsample(n=1, seed=668, time_period=requested)

    assert choose.call_args.kwargs["p"].tolist() == pytest.approx([2 / 3, 1 / 3])


def test_subsample_uses_dataset_weights_without_final_month_input():
    sim = build(household_weight)
    sim.dataset = SimpleNamespace(time_period="2024-01")
    sim.tax_benefit_system.auto_carry_over_input_variables = False
    sim.set_input("household_weight", "2024-01", [5, 15])
    sim.set_input("household_weight", "2024-07", [50, 60])

    with patch("numpy.random.choice", wraps=np.random.choice) as choose:
        sim.subsample(n=1, seed=668, time_period="year:2024-07-02")

    assert choose.call_args.kwargs["p"].tolist() == [0.25, 0.75]


class annual_eligibility(Variable):
    value_type = bool
    entity = Person
    label = "Eligibility based on an annual input"
    definition_period = YEAR

    def formula(person, period):
        return person(PROBE, period.get_subperiods(YEAR)[0])


def test_annual_formula_keeps_eligibility_anniversary():
    sim = build(make_probe(YEAR, STOCK, value_type=bool), annual_eligibility)
    sim.opt_out_cache = True
    sim.tax_benefit_system.cache_blacklist = {"annual_eligibility"}
    sim.set_input(PROBE, "year:2024-04", [True, False])
    sim.set_input(PROBE, "2024", [False, True])

    assert sim.calculate("annual_eligibility", "year:2024-04-06").tolist() == [
        True,
        False,
    ]


class annual_contribution(Variable):
    value_type = float
    entity = Person
    label = "Annual contribution at the rate on each monthly anniversary"
    definition_period = YEAR

    def formula(person, period, parameters):
        rate = (
            sum(
                parameters(month).contribution_rate
                for month in period.get_subperiods(MONTH)
            )
            / 12
        )
        return person(PROBE, period) * rate


def test_annual_formula_reads_rate_at_valid_monthly_anniversary():
    sim = build(make_probe(YEAR, FLOW), annual_contribution)
    sim.opt_out_cache = True
    sim.tax_benefit_system.cache_blacklist = {"annual_contribution"}
    sim.tax_benefit_system.parameters.add_child(
        "contribution_rate",
        Parameter(
            "contribution_rate", data={"values": {"2024-01-01": 0, "2024-01-02": 0.01}}
        ),
    )
    sim.set_input(PROBE, "2024", [12000, 12000])

    assert sim.calculate(
        "annual_contribution", "year:2024-01-02"
    ).tolist() == pytest.approx([120, 120])


class eternal_probe(Variable):
    value_type = int
    entity = Person
    label = "A value with no time variation"
    definition_period = periods.ETERNITY

    def formula(person, period):
        return person.filled_array(7)


def test_eternal_formula_keeps_canonical_cache_key_on_rolling_request():
    sim = build(eternal_probe)
    name = "eternal_probe"

    assert sim.calculate(name, "month:2024-01-02").tolist() == [7, 7]
    assert sim.get_holder(name).get_known_periods() == [
        periods.period(periods.ETERNITY)
    ]


class rolling_annual_total(Variable):
    value_type = float
    entity = Person
    label = "Annual total with a charge per month and supplied monthly amounts"
    definition_period = YEAR

    def formula(person, period):
        months = period.get_subperiods(MONTH)
        inputs = person.get_holder(PROBE).get_input_periods()
        return person.filled_array(100 * len(months)) + sum(
            person(PROBE, month) for month in months if month in inputs
        )


def test_rolling_formula_visits_twelve_months_and_finds_february_input():
    sim = build(make_probe(MONTH, FLOW), rolling_annual_total)
    sim.set_input(PROBE, "2024-02", [600, 0])

    # Each calendar month contributes 100, and February supplies 600 for person one.
    result = sim.calculate("rolling_annual_total", "year:2024-01-31")
    assert result.tolist() == [1800, 1200]


def test_subperiods_skip_nonleap_century_anniversary():
    pieces = periods.period("year:2096-02-29:9").get_subperiods(YEAR)

    # 2100 is a common year. The next February 29 falls in 2104.
    assert [(str(p.start), str(p.stop), p.size) for p in pieces] == [
        ("2096-02-29", "2104-02-28", 8),
        ("2104-02-29", "2105-02-28", 1),
    ]


@pytest.mark.parametrize("unit", [YEAR, MONTH, periods.DAY])
@pytest.mark.parametrize("size", [0, -1])
def test_nonpositive_period_sizes(unit, size):
    # Zero or negative units contain no subperiods.
    parent = periods.Period((unit, periods.Instant((2024, 1, 1)), size))
    assert parent.get_subperiods(unit) == []
