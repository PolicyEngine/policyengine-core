"""An input set over a longer period does not depend on what was calculated first.

``set_input_divide_by_period`` and ``set_input_dispatch_by_period`` spread an
input given for a longer period over a variable's own periods, leaving the
sub-periods that already have an input as they are. They used to treat any
stored value as such an input, including one the simulation had calculated
(a default, a formula result), so the same input gave different values
depending on what had been calculated before it was set.

``test_set_input_helper_order_property.py`` checks the same rule over random
sequences.
"""

from __future__ import annotations

import tempfile
from typing import NamedTuple

import numpy as np
import pytest

from policyengine_core import periods
from policyengine_core.country_template import entities
from policyengine_core.entities import build_entity
from policyengine_core.errors import SituationParsingError
from policyengine_core.holders import (
    Holder,
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.tools.simulation_dumper import (
    dump_simulation,
    restore_simulation,
)
from policyengine_core.variables import Variable
from tests.fixtures.set_input_helper_order import (
    BRANCH_NAME,
    MONTHS,
    FormulaReturns999,
    Status,
    build_simulation,
    build_system,
    read,
)

MONTHS_2013 = MONTHS[:12]
YEARLY_INPUT = np.array([1200.0, 2400.0], dtype=np.float32)
MONTHLY_SHARE = np.array([100.0, 200.0], dtype=np.float32)
STATUS_INDEX = {status.name: status.index for status in Status}


def assert_reads(simulation, name, expected_by_period):
    for period, expected in expected_by_period.items():
        np.testing.assert_array_equal(
            read(simulation, name, period), expected, err_msg=f"{name} {period}"
        )


def assert_matches_fresh_inputs_before_and_after_replay(simulation, fresh, name):
    """Compare helper outputs and exported inputs before and after a cache wipe."""
    for replay in (False, True):
        if replay:
            simulation._invalidate_all_caches()
        assert simulation._user_input_keys == fresh._user_input_keys
        assert_reads(
            simulation,
            name,
            {period: read(fresh, name, period) for period in [*MONTHS_2013, "2013"]},
        )
        assert simulation.to_input_dataframe().equals(fresh.to_input_dataframe())


# Divided inputs


def _period(text: str) -> periods.Period:
    result = periods.period(text)
    assert isinstance(result, periods.Period)
    return result


def _divided_system(name: str):
    system = build_system()
    system.variables[name].set_input = set_input_divide_by_period
    return system


@pytest.mark.parametrize(
    ("name", "amount", "expected"),
    [
        ("flow_m", 120.0, 10.0),
        ("count_m", 120, 10),
        ("dispatched_flow_m", 120.0, 120.0),
    ],
)
def test_mask_survives_disk_storage_policy(name: str, amount, expected):
    system = build_system() if name == "dispatched_flow_m" else _divided_system(name)
    sim = build_simulation(system, on_disk=True)
    total = np.ma.array([amount, 1], mask=[False, True])
    sim.set_input(name, _period("2013"), total)
    for month in MONTHS_2013:
        value = sim.get_array(name, _period(month))
        assert isinstance(value, np.ma.MaskedArray)
        np.testing.assert_array_equal(value.mask, total.mask)
        np.testing.assert_array_equal(value.compressed(), [expected])


def test_division_rounds_only_the_final_share():
    sim = build_simulation()
    for month, amount in zip(MONTHS_2013[:2], [2**26, -(2**26)], strict=True):
        sim.set_input("flow_m", _period(month), [amount, 0])
    total = np.ma.array([1, 23], mask=[False, True])
    sim.set_input("flow_m", _period("2013"), total)
    for month in MONTHS_2013[2:]:
        share = sim.get_array("flow_m", _period(month))
        assert isinstance(share, np.ma.MaskedArray)
        np.testing.assert_array_equal(share.mask, total.mask)
        np.testing.assert_array_equal(share.compressed(), np.array([0.1], np.float32))


def test_float64_total_is_not_rounded_before_division():
    sim = SimulationBuilder().build_from_entities(
        build_system(), {"persons": {"a": {"flow_m": {"2013": 0.01}}}}
    )
    np.testing.assert_array_equal(
        read(sim, "flow_m", "2013-01"), np.array([0.01 / 12], dtype=np.float32)
    )
    sim.set_input("flow_m", _period("2013"), [0.01])


def test_stored_float_total_allows_only_storage_rounding():
    sim = build_simulation()
    year = _period("2013")
    # The float32 step below 1 is half the step above it.
    for month in MONTHS_2013:
        sim.set_input("flow_m", _period(month), [0, 100])
    sim.set_input("flow_m", year.first_month, [1, 100])
    feb = year.first_month.offset(1)
    sim.set_input("flow_m", feb, [2**-25, 100])
    sim.set_input("flow_m", year, [1, 1200])
    with pytest.raises(ValueError, match="Inconsistent input"):
        sim.set_input("flow_m", year, [1, 1200.01])
    sim.set_input("flow_m", feb, [2**-24, 100])
    with pytest.raises(ValueError, match="Inconsistent input"):
        sim.set_input("flow_m", year, [1, 1200])


def test_rounding_and_nonfinite_results():
    sim = build_simulation()
    year = _period("2013")
    maximum = float(np.finfo(np.float32).max)
    for month in MONTHS_2013[:-1]:
        sim.set_input("flow_m", _period(month), [0, 0])
    sim.set_input("flow_m", year.first_month, [-maximum, np.inf])
    with np.errstate(over="ignore", invalid="ignore"):
        sim.set_input("flow_m", year, np.ma.array([2.0**103, 1]))
        result = sim.get_array("flow_m", _period("2013-12"))
        np.testing.assert_array_equal(
            np.ma.getmaskarray(np.ma.asanyarray(result)), [True, True]
        )
        sim.set_input("flow_m", _period("2013-12"), [0, 0])
        with pytest.raises(ValueError, match="Inconsistent input"):
            sim.set_input("flow_m", year, [-maximum, np.inf])
    sim.set_input("flow_m", year.first_month, [0.99, 0])
    sim.set_input("flow_m", _period("2013-12"), [0.01, 0])
    sim.set_input("flow_m", year, [1, 0])


def test_division_can_recover_from_intermediate_overflow_and_underflow():
    sim = build_simulation()
    maximum = float(np.finfo(np.float32).max)
    tiny = 2.0**-149
    sim.set_input("flow_m", _period("2013-01"), [-maximum, 0])
    quarter = _period("day:2013-01-01:90")
    with np.errstate(over="ignore"):
        sim.set_input("flow_m", quarter, [maximum, -tiny])
    share = read(sim, "flow_m", "2013-02")
    np.testing.assert_array_equal(share, [maximum, 0])
    assert np.signbit(share[1])
    sim.set_input("flow_m", quarter, [maximum, -tiny])


def test_division_validates_integer_totals_before_narrowing():
    system = _divided_system("count_m")
    sim = build_simulation(system)
    year = _period("2013")
    before = sim.start_instant, sim._inputs_set
    for amount in (100, -1, 120.5, 4294967416):
        with pytest.raises(ValueError, match=rf"count_m.*2013.*{amount}"):
            sim.set_input("count_m", year, np.array([120, amount]))
        assert not sim.get_known_periods("count_m")
        assert before == (sim.start_instant, sim._inputs_set)
    total = np.ma.array([2147483652, 1], mask=[False, True])
    sim.set_input("count_m", year, total)
    sim.set_input("count_m", year, total)
    for month in MONTHS_2013:
        share = sim.get_array("count_m", _period(month))
        assert isinstance(share, np.ma.MaskedArray)
        np.testing.assert_array_equal(share.mask, total.mask)
        np.testing.assert_array_equal(share.compressed(), [178956971])
    built = SimulationBuilder().build_from_entities(
        system, {"persons": {"a": {"count_m": {"2013": 2147483652}}}}
    )
    np.testing.assert_array_equal(read(built, "count_m", "2013-01"), [178956971])


def test_wide_integer_remainder_must_fit_after_division():
    sim = build_simulation(_divided_system("count_m"))
    year = _period("2013")
    sim.set_input("count_m", year.first_month, [0, -(2**31)])
    for month in MONTHS_2013[1:-1]:
        sim.set_input("count_m", _period(month), [0, 0])
    with pytest.raises(ValueError, match=r"count_m.*2013.*2147483647"):
        sim.set_input("count_m", year, [1, 2147483647])
    assert sim.get_array("count_m", _period("2013-12")) is None
    sim.set_input("count_m", year, [1, -1])
    assert_reads(sim, "count_m", {"2013-12": [1, 2147483647]})


def test_boolean_division_counts_normalized_true_values():
    system = _divided_system("flag_m")
    sim = build_simulation(system)
    year = _period("2013")
    masked = np.ma.array([False, True], mask=[False, True])
    with pytest.raises(ValueError, match=r"flag_m.*NaN"):
        sim.set_input("flag_m", _period("2014"), masked)
    assert sim.get_array("flag_m", _period("2014-01")) is None
    with pytest.raises(ValueError, match="flag_m"):
        sim.set_input("flag_m", year, [False, True])
    assert sim.get_array("flag_m", year.first_month) is None
    sim.set_input("flag_m", year.first_month, [True, False])
    sim.set_input("flag_m", year, [2, 0])
    sim.set_input("flag_m", year, [True, False])
    assert_reads(sim, "flag_m", dict.fromkeys(MONTHS_2013[1:], (False, False)))
    restored = SimulationBuilder().build_from_variables(system, sim.to_input_dict())
    assert_reads(restored, "flag_m", {"2013-01": [True, False]})
    sim.set_input("flag_m", _period("2013-02"), [True, False])
    with pytest.raises(ValueError, match="flag_m"):
        sim.set_input("flag_m", year, [True, False])


def test_divided_compound_flag_round_trips_without_changing_units():
    system = _divided_system("flag_m")
    sim = build_simulation(system)
    rolling = _period("month:2013-03:12")
    sim.set_input("flag_m", rolling, [True, False])
    exported = sim.to_input_dict()
    assert "month:2013-03:12" in exported["flag_m"]
    restored = SimulationBuilder().build_from_variables(system, exported)
    np.testing.assert_array_equal(restored.get_array("flag_m", rolling), [True, False])


@pytest.mark.parametrize("name", ["flow_y", "count_y"])
@pytest.mark.parametrize("selector", ["month:2026-01:2", "2026-01-01"])
def test_short_selector_invalidates_the_whole_year(name: str, selector: str) -> None:
    sim = build_simulation()
    july = _period("2026-07")
    previous = sim.calculate(name, july)
    if name == "count_y":
        # Exercise a value held only in the fast cache.
        sim._fast_cache[name, july] = previous
    sim.set_input(name, _period(selector), [12_000, 24_000])

    expected = [1_000, 2_000] if name == "flow_y" else [12_000, 24_000]
    np.testing.assert_array_equal(sim.calculate(name, july), expected)


@pytest.mark.parametrize("name", ["flow_y", "count_y"])
def test_several_months_select_one_year(name: str) -> None:
    simulation = SimulationBuilder().build_from_entities(
        build_system(), {"persons": {"a": {name: {"month:2026-01:2": 12_000}}}}
    )
    np.testing.assert_array_equal(simulation.get_array(name, _period("2026")), [12_000])
    if name == "flow_y":
        np.testing.assert_array_equal(read(simulation, name, "2026-07"), [1_000])


@pytest.mark.parametrize("name", ["flow_y", "count_y"])
def test_rolling_years_and_month_selectors(name: str) -> None:
    sim = build_simulation()
    for span in ("month:2024-03:13", "day:2024-03-01:31"):
        with pytest.raises(ValueError, match="2024-03-01"):
            sim.set_input(name, _period(span), [120, 240])
    sim.set_input(name, _period("month:2024-03:24"), [120, 240])
    expected = [60, 120] if name == "flow_y" else [120, 240]
    for year in ("year:2024-03", "year:2025-03"):
        np.testing.assert_array_equal(sim.get_array(name, _period(year)), expected)
    sim.set_input(name, _period("2026-03"), [7, 9])
    np.testing.assert_array_equal(sim.get_array(name, _period("year:2026-03")), [7, 9])


@pytest.mark.parametrize("name", ["flow_y", "count_y", "flow_m", "count_m"])
@pytest.mark.parametrize("in_situation", [True, False])
def test_a_date_selects_the_period_that_starts_on_it(
    name: str, *, in_situation: bool
) -> None:
    unit = periods.YEAR if name.endswith("_y") else periods.MONTH
    dates = ["2024-01-01", "2025-01-01"]
    if in_situation:
        values = {date: 12 * (place + 1) for place, date in enumerate(dates)}
        sim = SimulationBuilder().build_from_entities(
            build_system(), {"persons": {"a": {name: values}, "b": {name: values}}}
        )
    else:
        sim = build_simulation()
        for place, date in enumerate(dates):
            sim.set_input(name, _period(date), [12 * (place + 1)] * 2)
    for place, date in enumerate(dates):
        stored = sim.get_array(name, _period(date).start.period(unit))
        np.testing.assert_array_equal(stored, [12 * (place + 1)] * 2)
    assert sim.get_array(name, _period("2024-02")) is None


def test_a_country_can_replace_how_holders_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core_set = Holder._set
    stored = []

    def country_set(
        holder: Holder,
        period: periods.Period,
        value: np.ndarray,
        branch_name: str = "default",
        *,
        validate_nan: bool = False,
    ) -> None:
        stored.append(holder.variable.name)
        core_set(holder, period, value, branch_name, validate_nan)

    monkeypatch.setattr(Holder, "_set", country_set)
    sim = build_simulation()
    sim.set_input("flow_m", _period("2024-03"), [1, 2])
    sim.set_input("flow_y", _period("2024"), [3, 4])
    assert stored == ["flow_m", "flow_y"]
    np.testing.assert_array_equal(sim.get_array("flow_m", _period("2024-03")), [1, 2])


@pytest.mark.parametrize("malformed", ["total", "stored"])
def test_division_rejects_column_vectors_before_broadcasting(malformed: str) -> None:
    sim = build_simulation()
    year = _period("2024")
    sim.set_input("flow_m", year.first_month, MONTHLY_SHARE)
    total = YEARLY_INPUT
    if malformed == "total":
        total = total[:, None]
    else:
        sim.get_holder("flow_m")._memory_storage.put(
            MONTHLY_SHARE[:, None], year.first_month
        )
    with pytest.raises(ValueError, match="flow_m"):
        sim.set_input("flow_m", year, total)
    assert sim.get_array("flow_m", _period("2024-02")) is None


def test_a_calculated_value_can_have_several_columns() -> None:
    sim = build_simulation()
    march = _period("2024-03")
    pairs = np.array([[1, 2], [3, 4]], dtype=np.float32)
    sim.get_holder("formula_flow_m").put_in_cache(pairs, march)
    np.testing.assert_array_equal(sim.get_array("formula_flow_m", march), pairs)


@pytest.mark.parametrize("values", [[1], [1, "invalid"]])
def test_refused_monthly_value_keeps_branch_caches(values: list[int | str]) -> None:
    sim = build_simulation().get_branch(BRANCH_NAME)
    name = "formula_flow_m"
    march = _period("2024-03")
    read(sim, name, "2024-03")
    sim.macro_cache_read = True
    before = sim.start_instant, sim._inputs_set, sim._input_epoch
    cache = sim._fast_cache.copy()
    with pytest.raises(ValueError, match=name):
        sim.set_input(name, march, values)
    assert before == (sim.start_instant, sim._inputs_set, sim._input_epoch)
    assert sim.macro_cache_read
    assert sim._fast_cache == cache
    np.testing.assert_array_equal(sim.get_array(name, march), [13, 13])


@pytest.mark.parametrize(
    "handler", [set_input_divide_by_period, set_input_dispatch_by_period]
)
def test_partial_month_leaves_branch_untouched(handler):
    system = build_system()
    system.variables["formula_flow_m"].set_input = handler
    sim = build_simulation(system).get_branch(BRANCH_NAME)
    name = "formula_flow_m"
    sim.set_input(name, _period("2024-04"), [4, 5])
    march = _period("2024-03")
    read(sim, name, "2024-03")
    sim.macro_cache_read = True
    before = sim.start_instant, sim._inputs_set, sim._input_epoch
    keys = sim._user_input_keys.copy()
    cache = sim._fast_cache.copy()
    for span in (
        "day:2024-02-01:28",
        "day:2024-03-01:32",
        "day:2024-03-01:2",
        "2024-03-02",
        "year:2024-03-15",
        "month:2024-03-15",
        "day:2024-03-01:0",
    ):
        period = _period(span)
        with pytest.raises(ValueError, match=str(period.start)):
            sim.set_input(name, period, [10, 20])
        assert before == (sim.start_instant, sim._inputs_set, sim._input_epoch)
        assert sim.macro_cache_read
        assert sim._user_input_keys == keys
        assert sim._fast_cache == cache
        np.testing.assert_array_equal(sim.get_array(name, march), [13, 13])
    sim.set_input(name, _period("day:2024-02-01:29"), [10, 20])
    assert_reads(sim, name, {"2024-02": [10, 20]})


@pytest.mark.parametrize(
    ("name", "span", "value"),
    [
        ("flow_m", "day:2024-03-01:10", 1),
        ("flow_m", "year:2024-03-15", 1),
        ("count_m", "2013", 100),
        ("flag_m", "2013", True),
    ],
)
def test_situation_reports_refused_input_path(name: str, span: str, value):
    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_entities(
            _divided_system(name), {"persons": {"p": {name: {span: value}}}}
        )
    details = error.value.error["persons"]["p"][name]
    assert details[span]


def test_situation_rejects_a_period_with_a_partial_start() -> None:
    span = _period("year:2024-03-15")
    with pytest.raises(SituationParsingError, match="2024-03-15"):
        SimulationBuilder().build_from_entities(
            build_system(), {"persons": {"p": {"salary": {span: 1200}}}}
        )


def test_default_period_rejects_a_partial_start() -> None:
    with pytest.raises(ValueError, match="2024-03-15"):
        SimulationBuilder().set_default_period("year:2024-03-15")


def test_situation_keeps_each_person_when_spellings_of_a_period_differ():
    simulation = SimulationBuilder().build_from_entities(
        _divided_system("flow_m"),
        {
            "persons": {
                "p": {"flow_m": {"2013": 1200}},
                "q": {"flow_m": {"year:2013:1": 2400}},
            }
        },
    )
    np.testing.assert_array_equal(read(simulation, "flow_m", "2013-05"), [100, 200])


def test_twelve_month_situation_key_divides_as_a_year() -> None:
    sim = SimulationBuilder().build_from_entities(
        build_system(), {"persons": {"a": {"flow_m": {"month:2026-01:12": 1200}}}}
    )
    for month in _period("2026").get_subperiods(periods.MONTH):
        np.testing.assert_array_equal(sim.get_array("flow_m", month), [100])


@pytest.mark.parametrize("grid", [False, True])
def test_axis_keeps_another_persons_equivalent_year(*, grid: bool) -> None:
    axis = {
        "name": "flow_m",
        "period": "year:2024",
        "index": 1,
        "count": 2,
        "min": 0,
        "max": 2400,
    }
    axes = [[axis]]
    if grid:
        axes.append(
            [{"name": "count_m", "period": "2024-01", "count": 1, "min": 0, "max": 0}]
        )
    sim = SimulationBuilder().build_from_entities(
        build_system(),
        {"persons": {"a": {"flow_m": {"2024": 1200}}, "b": {}}, "axes": axes},
    )
    np.testing.assert_array_equal(read(sim, "flow_m", "2024-01"), [100, 0, 100, 200])


@pytest.mark.parametrize("grid", [False, True])
def test_axis_checks_fractional_integer_total_before_casting(*, grid: bool) -> None:
    axes = [
        [{"name": "count_m", "period": "2024", "count": 2, "min": 120, "max": 120.5}]
    ]
    if grid:
        axes.append(
            [{"name": "flow_m", "period": "2024-01", "count": 1, "min": 0, "max": 0}]
        )
    with pytest.raises(SituationParsingError, match=r"count_m.*120\.5"):
        SimulationBuilder().build_from_entities(
            _divided_system("count_m"), {"persons": {"a": {}}, "axes": axes}
        )


@pytest.mark.parametrize("all_months", [False, True])
def test_refused_total_names_the_household_and_original_key(
    *, all_months: bool
) -> None:
    class HouseholdCount(Variable):
        value_type = int
        entity = entities.Household
        definition_period = periods.MONTH
        label = "Monthly household count"
        set_input = set_input_divide_by_period

    family = build_entity("family", "families", "Family", roles=[{"key": "member"}])
    system = TaxBenefitSystem([entities.Person, entities.Household, family])
    system.add_variable(HouseholdCount)
    months = dict.fromkeys(MONTHS_2013, 10) if all_months else {}
    situation = {
        "persons": {"a": {}, "b": {}},
        "households": {
            "A": {"parents": ["a"], "HouseholdCount": {**months, "2013": 120}},
            "B": {"parents": ["b"], "HouseholdCount": {**months, "year:2013": 100}},
        },
        "families": {"both": {"member": ["a", "b"]}},
    }
    with pytest.raises(SituationParsingError) as error:
        SimulationBuilder().build_from_entities(system, situation)
    assert error.value.error["households"]["B"]["HouseholdCount"]["year:2013"]


@pytest.mark.parametrize(
    ("span", "amount", "expected"), [("2013-01", 3, 3), ("2013", 120, 10)]
)
def test_situation_accepts_a_check_set_value_override_without_a_dtype(
    monkeypatch: pytest.MonkeyPatch, span: str, amount: int, expected: int
) -> None:
    system = _divided_system("count_m")
    variable = system.get_variable("count_m")
    original = variable.check_set_value
    calls: list[int] = []

    def without_a_dtype(value: int) -> object:
        calls.append(value)
        return original(value)

    monkeypatch.setattr(variable, "check_set_value", without_a_dtype)
    simulation = SimulationBuilder().build_from_entities(
        system, {"persons": {"p": {"count_m": {span: amount}}}}
    )
    assert calls == [amount]
    for month in MONTHS_2013 if span == "2013" else [span]:
        np.testing.assert_array_equal(read(simulation, "count_m", month), [expected])


def test_divided_input_replaces_a_month_calculated_before_it():
    simulation = build_simulation()
    assert_reads(simulation, "flow_m", {"2013-01": [0, 0]})

    simulation.set_input("flow_m", "2013", YEARLY_INPUT)

    assert_reads(
        simulation,
        "flow_m",
        {**dict.fromkeys(MONTHS_2013, MONTHLY_SHARE), "2013": YEARLY_INPUT},
    )


def test_divided_input_is_accepted_after_the_year_was_calculated():
    simulation = build_simulation()
    assert_reads(simulation, "flow_m", {"2013": [0, 0]})

    # Every month now holds a calculated default, and the year their sum.
    simulation.set_input("flow_m", "2013", YEARLY_INPUT)

    assert_reads(
        simulation,
        "flow_m",
        {"2013-05": MONTHLY_SHARE, "2013-12": MONTHLY_SHARE, "2013": YEARLY_INPUT},
    )


def test_divided_input_keeps_month_inputs():
    simulation = build_simulation()
    simulation.set_input("flow_m", "2013-01", np.array([300.0, 600.0]))

    simulation.set_input("flow_m", "2013", YEARLY_INPUT)

    rest = (np.array([900.0, 1800.0], dtype=np.float32) / 11).astype(np.float32)
    assert_reads(
        simulation,
        "flow_m",
        {"2013-01": [300, 600], **dict.fromkeys(MONTHS_2013[1:], rest)},
    )


def test_divided_input_keeps_month_inputs_and_replaces_calculated_months():
    simulation = build_simulation()
    simulation.set_input("flow_m", "2013-01", np.array([300.0, 600.0]))
    assert_reads(simulation, "flow_m", {"2013-02": [0, 0], "2013-01": [300, 600]})

    simulation.set_input("flow_m", "2013", YEARLY_INPUT)

    rest = (np.array([900.0, 1800.0], dtype=np.float32) / 11).astype(np.float32)
    assert_reads(
        simulation,
        "flow_m",
        {"2013-01": [300, 600], **dict.fromkeys(MONTHS_2013[1:], rest)},
    )


def test_divided_input_is_set_from_a_situation_with_a_month_and_its_year():
    simulation = SimulationBuilder().build_from_entities(
        build_system(),
        {"persons": {"a": {"flow_m": {"2013": 1200, "2013-01": 300}}}},
    )

    rest = (np.array([900.0], dtype=np.float32) / 11).astype(np.float32)
    assert_reads(simulation, "flow_m", {"2013-01": [300], "2013-07": rest})


def test_divided_input_that_contradicts_the_inputs_is_refused():
    simulation = build_simulation()
    simulation.set_input("flow_m", "2013", YEARLY_INPUT)
    # Reading the months does not turn them into calculated values.
    assert_reads(simulation, "flow_m", dict.fromkeys(MONTHS_2013, MONTHLY_SHARE))

    with pytest.raises(ValueError, match="Inconsistent input"):
        simulation.set_input("flow_m", "2013", YEARLY_INPUT + 100)

    simulation.set_input("flow_m", "2013", YEARLY_INPUT)
    assert_reads(simulation, "flow_m", {"2013-06": MONTHLY_SHARE, "2013": YEARLY_INPUT})


def test_divided_input_replaces_formula_results():
    simulation = build_simulation()
    assert_reads(
        simulation, "formula_flow_m", {"2013-01": [11, 11], "2013": [198, 198]}
    )

    simulation.set_input("formula_flow_m", "2013", YEARLY_INPUT)

    assert_reads(
        simulation,
        "formula_flow_m",
        {"2013-01": MONTHLY_SHARE, "2013": YEARLY_INPUT, "2014-01": [11, 11]},
    )


def test_divided_input_to_a_yearly_variable_replaces_a_calculated_year():
    simulation = build_simulation()
    assert_reads(simulation, "flow_y", {"2013": [0, 0]})

    simulation.set_input("flow_y", "month:2013-01:24", YEARLY_INPUT * 2)

    assert_reads(simulation, "flow_y", {"2013": YEARLY_INPUT, "2014": YEARLY_INPUT})


def test_divided_input_to_a_yearly_variable_drops_the_twelfth_calculated_before():
    simulation = build_simulation()
    # A month of a yearly flow is a twelfth of the year, cached at the month.
    assert_reads(simulation, "flow_y", {"2013-05": [0, 0]})

    simulation.set_input("flow_y", "month:2013-01:12", YEARLY_INPUT)

    assert_reads(simulation, "flow_y", {"2013": YEARLY_INPUT, "2013-05": MONTHLY_SHARE})


# Dispatched inputs


@pytest.mark.parametrize("calculated_first", ["2013-01", "2013-05", "2013-12", "2013"])
def test_dispatched_input_replaces_months_calculated_before_it(calculated_first):
    simulation = build_simulation()
    assert_reads(simulation, "count_m", {calculated_first: [0, 0]})

    simulation.set_input("count_m", "2013", np.array([7, 9]))

    assert_reads(
        simulation,
        "count_m",
        {**{month: [7, 9] for month in MONTHS_2013}, "2013": [7, 9]},
    )


def test_dispatched_input_applies_an_earlier_month_input_to_the_months_after_it():
    simulation = build_simulation()
    simulation.set_input("count_m", "2013-03", np.array([3, 4]))

    simulation.set_input("count_m", "2013", np.array([7, 9]))

    assert_reads(
        simulation,
        "count_m",
        {
            "2013-01": [7, 9],
            "2013-02": [7, 9],
            **{month: [3, 4] for month in MONTHS_2013[2:]},
        },
    )


def test_dispatched_input_keeps_month_inputs_and_replaces_calculated_months():
    simulation = build_simulation()
    simulation.set_input("count_m", "2013-03", np.array([3, 4]))
    assert_reads(simulation, "count_m", {"2013-02": [0, 0], "2013-06": [0, 0]})

    simulation.set_input("count_m", "2013", np.array([7, 9]))

    assert_reads(
        simulation,
        "count_m",
        {
            "2013-01": [7, 9],
            "2013-02": [7, 9],
            **{month: [3, 4] for month in MONTHS_2013[2:]},
        },
    )


def test_dispatched_input_changes_nothing_when_every_month_has_an_input():
    simulation = build_simulation()
    simulation.set_input("count_m", "2013", np.array([7, 9]))
    assert_reads(simulation, "count_m", {month: [7, 9] for month in MONTHS_2013})

    simulation.set_input("count_m", "2013", np.array([1, 2]))

    assert_reads(simulation, "count_m", {month: [7, 9] for month in MONTHS_2013})


def test_dispatched_flow_input_drops_the_sum_calculated_before_it():
    simulation = build_simulation()
    assert_reads(simulation, "dispatched_flow_m", {"2013": [0, 0]})

    simulation.set_input("dispatched_flow_m", "2013", np.array([5.0, 6.0]))

    assert_reads(simulation, "dispatched_flow_m", {"2013-04": [5, 6], "2013": [60, 72]})


def test_dispatched_input_replaces_calculated_booleans_and_enums():
    simulation = build_simulation()
    assert_reads(simulation, "flag_m", {"2013-01": [False, False]})
    assert_reads(simulation, "status_m", {"2013-01": [STATUS_INDEX["none"]] * 2})

    simulation.set_input("flag_m", "2013", np.array([True, False]))
    simulation.set_input("status_m", "2013", np.array(["all", "some"]))

    assert_reads(
        simulation, "flag_m", {"2013-01": [True, False], "2013-08": [True, False]}
    )
    assert_reads(
        simulation,
        "status_m",
        {
            month: [STATUS_INDEX["all"], STATUS_INDEX["some"]]
            for month in ("2013-01", "2013-08")
        },
    )


def test_dispatched_input_to_a_yearly_variable_replaces_a_calculated_year():
    simulation = build_simulation()
    assert_reads(simulation, "count_y", {"2013": [0, 0], "2014-06": [0, 0]})

    simulation.set_input("count_y", "month:2013-01:24", np.array([7, 9]))

    assert_reads(
        simulation, "count_y", {"2013": [7, 9], "2014": [7, 9], "2014-06": [7, 9]}
    )


# What the helpers leave alone


def test_values_calculated_outside_the_input_period_are_kept():
    simulation = build_simulation()
    assert_reads(simulation, "flow_m", {"2014-03": [0, 0], "2014": [0, 0]})
    assert_reads(simulation, "flow_m", {"2012-12": [0, 0], "2012": [0, 0]})
    holder = simulation.get_holder("flow_m")

    simulation.set_input("flow_m", "2013", YEARLY_INPUT)

    for period in ("2012-12", "2012", "2014-03", "2014"):
        assert holder.get_array(period) is not None, period


def test_a_sum_calculated_over_a_period_that_overlaps_the_input_is_dropped():
    simulation = build_simulation()
    assert_reads(simulation, "flow_m", {"year:2013:2": [0, 0]})

    simulation.set_input("flow_m", "2014", YEARLY_INPUT)

    assert_reads(
        simulation, "flow_m", {"year:2013:2": YEARLY_INPUT, "2014": YEARLY_INPUT}
    )


def test_an_input_stored_at_a_longer_period_is_kept():
    simulation = build_simulation()
    # Twelve months from January have the unit of a monthly variable, so the
    # input is stored as given, under the year.
    simulation.set_input("flow_m", "month:2013-01:12", np.array([50.0, 60.0]))

    simulation.set_input("flow_m", "year:2013:2", YEARLY_INPUT * 2)

    holder = simulation.get_holder("flow_m")
    np.testing.assert_array_equal(holder.get_array("2013"), [50, 60])
    assert_reads(
        simulation, "flow_m", {"2013-01": MONTHLY_SHARE, "2014-12": MONTHLY_SHARE}
    )


def test_an_input_stored_for_twelve_months_from_another_month_is_kept():
    simulation = build_simulation()
    # Storage keys twelve months from March as the year starting in March.
    simulation.set_input("flow_m", "month:2013-03:12", np.array([50.0, 60.0]))

    simulation.set_input("flow_m", "year:2013:2", YEARLY_INPUT * 2)

    holder = simulation.get_holder("flow_m")
    np.testing.assert_array_equal(holder.get_array("year:2013-03"), [50, 60])
    assert_reads(simulation, "flow_m", {"2013-05": MONTHLY_SHARE})


# The record of inputs, and calculate's fast cache


def test_a_replaced_value_is_recorded_as_an_input():
    simulation = build_simulation()
    assert_reads(simulation, "flow_m", {"2013-01": [0, 0]})

    simulation.set_input("flow_m", "2013", YEARLY_INPUT)

    january = periods.period("2013-01")
    assert ("flow_m", "default", january) in simulation._user_input_keys
    # Inputs survive the cache wipe that follows a reform; calculated values do not.
    simulation._invalidate_all_caches()
    np.testing.assert_array_equal(
        simulation.get_holder("flow_m").get_array(january), MONTHLY_SHARE
    )


def test_calculate_returns_the_input_after_a_repeated_read():
    simulation = build_simulation()
    # The second read is answered from calculate's fast cache.
    assert_reads(simulation, "flow_m", {"2013-01": [0, 0]})
    assert_reads(simulation, "flow_m", {"2013-01": [0, 0]})
    assert_reads(simulation, "count_m", {"2013-01": [0, 0]})
    assert_reads(simulation, "count_m", {"2013-01": [0, 0]})

    simulation.set_input("flow_m", "2013", YEARLY_INPUT)
    simulation.set_input("count_m", "2013", np.array([7, 9]))

    assert_reads(simulation, "flow_m", {"2013-01": MONTHLY_SHARE})
    assert_reads(simulation, "count_m", {"2013-01": [7, 9]})


def test_a_dropped_sum_leaves_calculates_fast_cache():
    simulation = build_simulation()
    assert_reads(simulation, "flow_m", {"year:2013:2": [0, 0]})
    # ``calculate`` does not put a sum in its fast cache today; a value held
    # there for a period whose stored value is dropped goes with it.
    two_years = periods.period("year:2013:2")
    simulation._fast_cache[("flow_m", two_years)] = np.zeros(2, dtype=np.float32)

    simulation.set_input("flow_m", "2014", YEARLY_INPUT)

    assert ("flow_m", two_years) not in simulation._fast_cache
    assert_reads(simulation, "flow_m", {"year:2013:2": YEARLY_INPUT})


def test_an_input_under_a_branch_the_simulation_does_not_read_keeps_its_fast_cache():
    simulation = build_simulation()
    assert_reads(simulation, "flow_m", {"2013-01": [0, 0]})
    cached = simulation._fast_cache[("flow_m", periods.period("2013-01"))]

    simulation.get_holder("flow_m").set_input(
        periods.period("2013"), YEARLY_INPUT, "elsewhere"
    )

    # The simulation reads only ``default``, so what it returned is unchanged.
    assert simulation._fast_cache[("flow_m", periods.period("2013-01"))] is cached
    assert_reads(simulation, "flow_m", {"2013-01": [0, 0]})


@pytest.mark.parametrize("on_disk", [False, True])
def test_a_helper_called_directly_stores_inputs(on_disk):
    simulation = build_simulation(on_disk=on_disk)
    assert_reads(simulation, "flow_m", {"2013-01": [0, 0]})
    assert_reads(simulation, "count_m", {"2013-01": [0, 0]})
    year = periods.period("2013")

    set_input_divide_by_period(simulation.get_holder("flow_m"), year, YEARLY_INPUT)
    set_input_dispatch_by_period(
        simulation.get_holder("count_m"), year, np.array([7, 9])
    )

    january = periods.period("2013-01")
    assert ("flow_m", "default", january) in simulation._user_input_keys
    assert ("count_m", "default", january) in simulation._user_input_keys
    location = "disk" if on_disk else "memory"
    for name in ("flow_m", "count_m"):
        holder = simulation.get_holder(name)
        for month in MONTHS_2013:
            month_period = periods.period(month)
            assert holder._user_input_storage[("default", month)] == (
                month_period,
                frozenset({location}),
            )
            assert holder._stores_user_input(month_period, "default")
    assert_reads(simulation, "flow_m", {"2013-01": MONTHLY_SHARE})
    assert_reads(simulation, "count_m", {"2013-01": [7, 9]})
    # A second call finds those inputs, as it would after ``set_input``.
    with pytest.raises(ValueError, match="Inconsistent input"):
        set_input_divide_by_period(
            simulation.get_holder("flow_m"), year, YEARLY_INPUT + 100
        )
    if on_disk:
        simulation.memory_config.max_memory_occupation_pc = 101
        for name in ("flow_m", "count_m"):
            simulation.get_holder(name).put_in_cache(
                np.array([700, 900]), january, derived=False
            )
    set_input_divide_by_period(simulation.get_holder("flow_m"), year, YEARLY_INPUT)
    set_input_dispatch_by_period(
        simulation.get_holder("count_m"), year, np.array([1, 2])
    )
    assert_reads(simulation, "count_m", {"2013-01": [7, 9]})
    simulation._invalidate_all_caches()
    assert_reads(simulation, "flow_m", {"2013-01": MONTHLY_SHARE, "2013": YEARLY_INPUT})
    assert_reads(simulation, "count_m", {"2013-01": [7, 9], "2013": [7, 9]})
    assert simulation.to_input_dataframe()["flow_m__2013-01"].tolist() == [100, 200]
    assert simulation.to_input_dataframe()["count_m__2013-01"].tolist() == [7, 9]


@pytest.mark.parametrize(
    ("name", "month_value", "year_value"),
    [
        ("flow_m", [300.0, 600.0], YEARLY_INPUT),
        ("count_m", [3, 4], [7, 9]),
    ],
)
@pytest.mark.parametrize("on_disk", [False, True])
def test_helper_ignores_unregistered_carry_over_cache(
    name, month_value, year_value, on_disk
):
    simulation = build_simulation(on_disk=on_disk)
    holder = simulation.get_holder(name)
    march = periods.period("2013-03")
    holder.put_in_cache(np.array(month_value), march, derived=False)
    # Carry-over provenance does not make a cache write a supplied input.
    assert not holder.is_derived(march)
    assert (name, "default", march) not in simulation._user_input_keys
    read(simulation, name, "2013")
    fresh = build_simulation()

    simulation.set_input(name, "2013", np.array(year_value))
    fresh.set_input(name, "2013", np.array(year_value))

    assert_matches_fresh_inputs_before_and_after_replay(simulation, fresh, name)


@pytest.mark.parametrize(
    ("name", "month_value", "year_value"),
    [
        ("flow_m", [300.0, 600.0], YEARLY_INPUT),
        ("count_m", [3, 4], [7, 9]),
    ],
)
@pytest.mark.parametrize("registered", [False, True])
def test_helper_ignores_a_record_after_cache_replaced_the_only_input(
    name, month_value, year_value, registered
):
    simulation = build_simulation()
    holder = simulation.get_holder(name)
    march = periods.period("2013-03")
    if registered:
        holder._memory_storage.put(
            np.array(month_value, dtype=holder.variable.dtype), march
        )
        simulation._user_input_keys.add((name, "default", march))
        assert not hasattr(holder, "_user_input_storage")
    else:
        simulation.set_input(name, march, np.array(month_value))
    holder.put_in_cache(np.array([700, 900]), march, derived=False)
    assert (name, "default", march) in simulation._user_input_keys
    assert not holder._stores_user_input(march, "default")
    read(simulation, name, "2013")
    # The replaced input no longer survives in either tier.
    fresh = build_simulation()

    simulation.set_input(name, "2013", np.array(year_value))
    fresh.set_input(name, "2013", np.array(year_value))

    assert_matches_fresh_inputs_before_and_after_replay(simulation, fresh, name)


@pytest.mark.parametrize(
    ("name", "month_value", "year_value"),
    [
        ("flow_m", [300.0, 600.0], YEARLY_INPUT),
        ("count_m", [3, 4], [7, 9]),
    ],
)
@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("derived", [False, True])
def test_helper_keeps_disk_input_hidden_by_memory_cache(
    name, month_value, year_value, registered, derived
):
    simulation = build_simulation(on_disk=True)
    holder = simulation.get_holder(name)
    march = periods.period("2013-03")
    if registered:
        holder._disk_storage.put(
            np.array(month_value, dtype=holder.variable.dtype), march
        )
        simulation._user_input_keys.add((name, "default", march))
        assert not hasattr(holder, "_user_input_storage")
    else:
        simulation.set_input(name, march, np.array(month_value))
    simulation.memory_config.max_memory_occupation_pc = 101
    if derived:
        # Model a derived shadow already stored above the supplied disk input.
        holder._memory_storage.put(
            np.array([700, 900], dtype=holder.variable.dtype), march, derived=True
        )
    else:
        holder.put_in_cache(np.array([700, 900]), march, derived=False)
    assert holder._stores_user_input(march, "default")
    np.testing.assert_array_equal(holder.get_array(march), [700, 900])
    read(simulation, name, "2013")
    fresh = build_simulation()
    fresh.set_input(name, march, np.array(month_value))

    simulation.set_input(name, "2013", np.array(year_value))
    fresh.set_input(name, "2013", np.array(year_value))

    np.testing.assert_array_equal(holder._disk_storage.get(march), month_value)
    assert holder._memory_storage.get(march) is None
    assert_matches_fresh_inputs_before_and_after_replay(simulation, fresh, name)


@pytest.mark.parametrize(
    ("name", "year_value"),
    [("flow_m", YEARLY_INPUT), ("count_m", [7, 9])],
)
def test_repeated_helper_clears_cache_shadow_when_every_month_has_a_disk_input(
    name, year_value
):
    simulation = build_simulation(on_disk=True)
    fresh = build_simulation()
    for candidate in (simulation, fresh):
        candidate.set_input(name, "2013", np.array(year_value))
    holder = simulation.get_holder(name)
    january = periods.period("2013-01")
    simulation.memory_config.max_memory_occupation_pc = 101
    holder.put_in_cache(np.array([700, 900]), january, derived=False)
    read(simulation, name, "2013")

    # The repeated helper writes no new months, but the cache shadow still
    # must be removed so reads agree with the supplied disk inputs.
    simulation.set_input(name, "2013", np.array(year_value))

    assert holder._memory_storage.get(january) is None
    assert_matches_fresh_inputs_before_and_after_replay(simulation, fresh, name)


@pytest.mark.parametrize("on_disk", [False, True])
def test_helper_rejects_early_year_input_and_cache_without_recording(on_disk):
    simulation = build_simulation(on_disk=on_disk)
    holder = simulation.get_holder("flow_m")
    year = periods.period("0025")
    input_keys = simulation._user_input_keys.copy()

    with pytest.raises(ValueError, match="string form cannot be parsed"):
        holder.put_in_cache(np.array([5.0, 6.0]), year, derived=True)
    with pytest.raises(ValueError, match="string form cannot be parsed"):
        set_input_divide_by_period(holder, year, YEARLY_INPUT)

    assert holder.get_known_periods() == []
    storage = holder._disk_storage if on_disk else holder._memory_storage
    assert not storage._sequence_numbers
    assert ("flow_m", year) not in simulation._fast_cache
    assert simulation._user_input_keys == input_keys
    assert not hasattr(holder, "_user_input_storage")
    assert not getattr(simulation, "_user_input_contexts", [])


def test_every_stored_value_counts_as_an_input_without_a_record():
    simulation = build_simulation()
    holder = simulation.get_holder("flow_m")
    holder.put_in_cache(np.array([300.0, 600.0]), periods.period("2013-01"))
    # A simulation with no record of its inputs cannot tell them apart from
    # what it calculated.
    del simulation._user_input_keys

    set_input_divide_by_period(holder, periods.period("2013"), YEARLY_INPUT)

    rest = (np.array([900.0, 1800.0], dtype=np.float32) / 11).astype(np.float32)
    np.testing.assert_array_equal(holder.get_array("2013-01"), [300, 600])
    np.testing.assert_array_equal(holder.get_array("2013-02"), rest)


# Branches


def test_input_on_a_branch_drops_the_sum_its_parent_calculated():
    simulation = build_simulation()
    assert_reads(simulation, "flow_m", {"2013": [0, 0]})
    branch = simulation.get_branch(BRANCH_NAME)

    branch.set_input("flow_m", "2013", YEARLY_INPUT)

    assert_reads(branch, "flow_m", {"2013-01": MONTHLY_SHARE, "2013": YEARLY_INPUT})
    # The simulation the branch came from keeps what it calculated.
    assert simulation.get_holder("flow_m").get_array("2013") is not None
    assert_reads(simulation, "flow_m", {"2013-01": [0, 0], "2013": [0, 0]})


def test_input_on_a_branch_replaces_what_the_branch_calculated():
    simulation = build_simulation()
    branch = simulation.get_branch(BRANCH_NAME)
    assert_reads(branch, "flow_m", {"2013-01": [0, 0], "2013": [0, 0]})
    assert_reads(branch, "count_m", {"2013-06": [0, 0]})

    branch.set_input("flow_m", "2013", YEARLY_INPUT)
    branch.set_input("count_m", "2013", np.array([7, 9]))

    assert_reads(branch, "flow_m", {"2013-01": MONTHLY_SHARE, "2013": YEARLY_INPUT})
    assert_reads(branch, "count_m", {"2013-06": [7, 9], "2013-12": [7, 9]})
    assert_reads(simulation, "flow_m", {"2013-01": [0, 0]})
    assert_reads(simulation, "count_m", {"2013-06": [0, 0]})


def test_input_stored_under_default_replaces_what_the_branch_calculated():
    simulation = build_simulation()
    branch = simulation.get_branch(BRANCH_NAME)
    # The branch stores what it calculates under its own name, which it
    # reads before ``default``.
    assert_reads(branch, "flow_m", {"2013-01": [0, 0], "2013": [0, 0]})

    # ``Holder.set_input`` stores under ``default`` unless given a branch.
    branch.get_holder("flow_m").set_input(periods.period("2013"), YEARLY_INPUT)

    assert_reads(branch, "flow_m", {"2013-01": MONTHLY_SHARE, "2013": YEARLY_INPUT})


def test_input_on_a_nested_branch_drops_the_sum_its_parent_branch_calculated():
    simulation = build_simulation()
    parent = simulation.get_branch(BRANCH_NAME)
    # The parent branch stores the sum under its own name, which the nested
    # branch reads before ``default``.
    assert_reads(parent, "flow_m", {"2013": [0, 0]})
    nested = parent.get_branch("nested")

    nested.set_input("flow_m", "2013", YEARLY_INPUT)

    assert_reads(nested, "flow_m", {"2013-01": MONTHLY_SHARE, "2013": YEARLY_INPUT})
    assert_reads(parent, "flow_m", {"2013": [0, 0]})


# Restored simulations


class _RestoredMonthCase(NamedTuple):
    """A month input, the year input set after a restore, and a later month.

    Without ``later_value``, the later month reads an eleventh of the rest
    of the year's value.
    """

    name: str
    month: str
    month_value: list[float]
    year_value: list[float] | np.ndarray
    later: str
    later_value: list[float] | None


@pytest.mark.parametrize(
    "restored_month_case",
    [
        _RestoredMonthCase(
            "flow_m", "2013-01", [300.0, 600.0], YEARLY_INPUT, "2013-02", None
        ),
        _RestoredMonthCase("count_m", "2013-03", [3, 4], [7, 9], "2013-04", [3, 4]),
    ],
    # The test IDs the six separate arguments had.
    ids=[
        "flow_m-2013-01-month_value0-year_value0-2013-02-None",
        "count_m-2013-03-month_value1-year_value1-2013-04-later_value1",
    ],
)
def test_a_restored_month_keeps_its_value_under_a_yearly_input(restored_month_case):
    name = restored_month_case.name
    month = restored_month_case.month
    month_value = restored_month_case.month_value
    year_value = restored_month_case.year_value
    simulation = build_simulation()
    simulation.set_input(name, month, np.array(month_value))
    with tempfile.TemporaryDirectory(prefix="core-set-input-helpers-") as directory:
        dump_simulation(simulation, directory)
        restored = restore_simulation(directory, simulation.tax_benefit_system)

    # The dump restores the month as an input, so the yearly helper keeps it.
    restored.set_input(name, "2013", np.array(year_value))

    later_value = restored_month_case.later_value
    if later_value is None:
        rest = np.array(year_value, dtype=np.float32) - np.array(
            month_value, dtype=np.float32
        )
        later_value = (rest / 11).astype(np.float32)
    assert_reads(
        restored, name, {month: month_value, restored_month_case.later: later_value}
    )


def test_a_restored_calculated_value_is_recalculated_after_a_reform():
    simulation = build_simulation()
    assert_reads(simulation, "formula_flow_m", {"2013-01": [11, 11]})
    with tempfile.TemporaryDirectory(prefix="core-set-input-helpers-") as directory:
        dump_simulation(simulation, directory)
        restored = restore_simulation(directory, simulation.tax_benefit_system)

    # The dump records which values were inputs, so a calculated one is
    # restored as calculated and a reform recalculates it.
    restored.apply_reform(FormulaReturns999)

    assert_reads(restored, "formula_flow_m", {"2013-01": [999, 999]})


# Values stored on disk


def test_divided_input_replaces_values_calculated_and_stored_on_disk():
    simulation = build_simulation(on_disk=True)
    assert_reads(simulation, "flow_m", {"2013-01": [0, 0], "2013": [0, 0]})
    holder = simulation.get_holder("flow_m")
    assert holder._disk_storage.get(periods.period("2013")) is not None

    simulation.set_input("flow_m", "2013", YEARLY_INPUT)

    assert_reads(simulation, "flow_m", {"2013-01": MONTHLY_SHARE, "2013": YEARLY_INPUT})


def test_dispatched_input_replaces_values_calculated_and_stored_on_disk():
    simulation = build_simulation(on_disk=True)
    assert_reads(simulation, "count_m", {"2013-05": [0, 0]})
    assert_reads(simulation, "dispatched_flow_m", {"2013": [0, 0]})

    simulation.set_input("count_m", "2013", np.array([7, 9]))
    simulation.set_input("dispatched_flow_m", "2013", np.array([5.0, 6.0]))

    assert_reads(simulation, "count_m", {"2013-05": [7, 9], "2013-09": [7, 9]})
    assert_reads(simulation, "dispatched_flow_m", {"2013-04": [5, 6], "2013": [60, 72]})


def test_input_on_a_branch_drops_a_sum_stored_on_disk_under_its_name():
    simulation = build_simulation(on_disk=True)
    # The branch name contains the separator of disk storage keys. (Disk
    # storage cannot list the periods stored under such a name, so the sum
    # is stored directly instead of being calculated on the branch.)
    assert "_" in BRANCH_NAME
    branch = simulation.get_branch(BRANCH_NAME)
    holder = branch.get_holder("flow_m")
    year = periods.period("2013")
    holder._disk_storage.put(
        np.array([5.0, 5.0], dtype=np.float32), year, BRANCH_NAME, derived=True
    )

    branch.set_input("flow_m", "2013", YEARLY_INPUT)

    assert holder._disk_storage.get(year, BRANCH_NAME) is None
    np.testing.assert_array_equal(
        holder._disk_storage.get(periods.period("2013-01"), BRANCH_NAME),
        MONTHLY_SHARE,
    )
