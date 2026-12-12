"""ADD and DIVIDE results are cached only where a plain read returns them.

``calculate_add`` and ``calculate_divide`` used to store their result at the
requested period, where every later plain ``calculate`` of the variable at
that period found it. That is right for a FLOW variable, whose plain value
over a period of another unit is exactly that sum or twelfth, and wrong
elsewhere: a STOCK variable's plain value over a year is its last month's,
and over a month the year's. A plain read then returned 120 or 1 instead of
10 or 12, depending only on whether the option had run first.
"""

from fractions import Fraction

import numpy as np
import pytest
from numpy.typing import ArrayLike

from policyengine_core import periods
from policyengine_core.country_template import CountryTaxBenefitSystem
from policyengine_core.populations import config
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.tools.simulation_dumper import (
    dump_simulation,
    restore_simulation,
)
from tests.fixtures.option_caches import (
    DAY,
    FLOW,
    MONTH,
    PROBE,
    STOCK,
    YEAR,
    build,
    make_probe,
    run,
)


def fresh_and_after(probe, inputs, target, prior, carry_over=False):
    """``target`` in a new simulation, and after running ``prior`` first."""
    fresh = build(probe, inputs, carry_over)
    used = build(probe, inputs, carry_over)
    prior_result = run(used, *prior)
    return run(fresh, *target), run(used, *target), prior_result


def test_add_over_a_monthly_stock_leaves_its_annual_value_alone():
    probe = make_probe(MONTH, STOCK)
    fresh, after, prior = fresh_and_after(
        probe,
        {"2012-01": 10},
        ("calculate", "2012"),
        ("add", "2012"),
        carry_over=True,
    )
    assert prior == [120.0]
    assert fresh == after == [10.0]


def test_divide_over_a_yearly_stock_leaves_its_monthly_value_alone():
    probe = make_probe(YEAR, STOCK, value_type=int)
    fresh, after, prior = fresh_and_after(
        probe,
        {"2012": 12},
        ("calculate", "2012-06"),
        ("divide", "2012-06"),
    )
    assert prior == [1.0]
    assert fresh == after == [12.0]


def test_stock_with_a_formula_keeps_its_last_month_value():
    probe = make_probe(MONTH, STOCK, with_formula=True)
    fresh, after, prior = fresh_and_after(
        probe, {}, ("calculate", "2012"), ("add", "2012")
    )
    assert prior == [sum(1200.0 + month for month in range(1, 13))]
    assert fresh == after == [1212.0]


def test_flow_add_is_still_cached_as_the_plain_annual_value():
    probe = make_probe(MONTH, FLOW, with_formula=True)
    simulation = build(probe)
    total = simulation.calculate_add(PROBE, "2012")
    holder = simulation.get_holder(PROBE)
    assert holder.get_array("2012").tolist() == total.tolist()
    assert holder.is_derived(periods.period("2012"))
    assert periods.period("2012") not in holder.get_input_periods()
    assert simulation.calculate(PROBE, "2012").tolist() == total.tolist()


def _parse_period(value: str) -> periods.Period:
    period = periods.period(value)
    assert isinstance(period, periods.Period)
    return period


def _require_array(value: ArrayLike | None) -> np.ndarray:
    assert isinstance(value, np.ndarray)
    return value


@pytest.mark.parametrize("route", ["calculate_add", "calculate"])
@pytest.mark.parametrize(
    ("native_prefix", "custom_values", "expected"),
    [
        ([], [2**24 + 1, 1], [2**24 + 1, 1]),
        ([[2**24, 1], [1, 0]], [-(2**24), 0], [0, 1]),
    ],
    ids=["custom-first", "custom-after-rounded-prefix"],
)
def test_add_preserves_custom_monthly_results(
    monkeypatch, route, native_prefix, custom_values, expected
):
    class CustomArray(np.ndarray):
        @property
        def __array_priority__(self) -> int:
            return 1

    simulation = SimulationBuilder().build_default_simulation(
        CountryTaxBenefitSystem(), count=2
    )
    span = _parse_period("2024")
    months = span.get_subperiods(MONTH)
    for month, values in zip(months, native_prefix, strict=False):
        simulation.set_input("salary", month, values)

    custom_months = months[len(native_prefix) :]
    custom = np.array(custom_values, dtype=np.float64).view(CustomArray)
    zero = np.zeros(2, dtype=np.float64).view(CustomArray)
    calculate = simulation.calculate

    def calculate_with_custom_months(variable_name, period):
        if variable_name == "salary" and period in custom_months:
            return custom if period == custom_months[0] else zero
        return calculate(variable_name, period)

    monkeypatch.setattr(simulation, "calculate", calculate_with_custom_months)
    result = getattr(simulation, route)("salary", span)

    assert isinstance(result, CustomArray)
    np.testing.assert_array_equal(
        result, np.array(expected, dtype=np.float64), strict=True
    )
    assert simulation.get_holder("salary").get_array(span) is None
    assert ("salary", span) not in simulation._fast_cache


@pytest.mark.parametrize("route", ["calculate_add", "calculate"])
@pytest.mark.parametrize("overflow", ["raise", "warn", "ignore", "call"])
def test_add_honors_native_prefix_overflow_before_custom_months(
    monkeypatch, recwarn, route, overflow
):
    calculated_months: list[periods.Period] = []
    reflected_operands: list[np.ndarray] = []
    overflow_calls: list[tuple[str, int]] = []

    class CustomArray(np.ndarray):
        def __radd__(self, left: object, /) -> "CustomArray":
            assert isinstance(left, np.ndarray)
            assert len(overflow_calls) == int(overflow == "call")
            assert len(recwarn) == int(overflow == "warn")
            reflected_operands.append(left)
            return np.add(left, self.view(np.ndarray)).view(type(self))

    simulation = SimulationBuilder().build_default_simulation(
        CountryTaxBenefitSystem(), count=2
    )
    span = _parse_period("2024")
    months = span.get_subperiods(MONTH)
    maximum = np.finfo(np.float32).max
    simulation.set_input("salary", months[0], [maximum, 1])
    simulation.set_input("salary", months[1], [maximum, 0])
    custom = np.array([-maximum, 0], dtype=np.float64).view(CustomArray)
    zero = np.zeros(2, dtype=np.float64).view(CustomArray)
    calculate = simulation.calculate

    def record_overflow(message: str, flags: int) -> None:
        overflow_calls.append((message, flags))

    with np.errstate(over=overflow, call=record_overflow):
        settings = np.geterr()

        def calculate_with_custom_months(variable_name, period):
            if variable_name == "salary" and period in months:
                assert np.geterr() == settings
                assert np.geterrcall() is record_overflow
                calculated_months.append(period)
                if period == months[2]:
                    assert not overflow_calls
                    assert len(recwarn) == 0
                    return custom
                if period in months[3:]:
                    return zero
            return calculate(variable_name, period)

        monkeypatch.setattr(simulation, "calculate", calculate_with_custom_months)
        recwarn.clear()
        method = getattr(simulation, route)
        if overflow == "raise":
            with pytest.raises(FloatingPointError, match="overflow encountered in add"):
                method("salary", span)
            assert calculated_months == months[:3]
            assert reflected_operands == []
        else:
            result = method("salary", span)
            assert isinstance(result, CustomArray)
            assert calculated_months == months
            (prefix,) = reflected_operands
            np.testing.assert_array_equal(
                prefix, np.array([np.inf, 1], dtype=np.float32), strict=True
            )
            np.testing.assert_array_equal(
                result, np.array([np.inf, 1], dtype=np.float64), strict=True
            )

        assert np.geterr() == settings
        assert np.geterrcall() is record_overflow

    if overflow == "warn":
        warning = recwarn.pop(RuntimeWarning)
        assert "overflow encountered in add" in str(warning.message)
    assert len(recwarn) == 0
    assert overflow_calls == ([("overflow", 2)] if overflow == "call" else [])
    assert simulation._calculations_in_flight == 0
    assert not simulation.tracer.stack
    assert simulation.get_holder("salary").get_array(span) is None
    assert ("salary", span) not in simulation._fast_cache


@pytest.mark.parametrize("span", ["2024", "year:2024-04"])
@pytest.mark.parametrize(
    ("amounts", "expected"),
    [
        ([1e6, 0.015625, -1e6], 0.015625),
        ([504.93, 260.22, 515.44, 339.41], 1620.0),
        ([2**54, 1, -(2**54), -(2**25), -1, 2**25], 0),
        ([2**54, 1, -(2**54)], 1),
    ],
    ids=[
        "cancellation",
        "positive-amounts",
        "two-scale-cancellation",
        "wide-exponents",
    ],
)
@pytest.mark.parametrize("route", ["add", "calculate", "person-add"])
def test_add_preserves_exactly_representable_monthly_totals(
    span, amounts, expected, route
):
    period = _parse_period(span)
    months = period.get_subperiods(MONTH)
    padded_amounts = amounts + [0] * (len(months) - len(amounts))
    inputs = dict(zip(map(str, months), padded_amounts, strict=True))
    simulation = build(make_probe(MONTH, FLOW), inputs)
    holder = simulation.get_holder(PROBE)
    exact = sum(
        Fraction(_require_array(holder.get_array(month)).item()) for month in months
    )
    assert exact == expected

    def get():
        if route == "add":
            return simulation.calculate_add(PROBE, period)
        if route == "calculate":
            return simulation.calculate(PROBE, period)
        return simulation.persons(PROBE, period, options=[config.ADD])

    result = _require_array(get())
    assert result.item() == exact
    assert result.dtype == np.float32
    np.testing.assert_array_equal(holder.get_array(period), result, strict=True)
    assert holder.is_derived(period)
    assert period not in holder.get_input_periods()
    assert _require_array(get()).item() == exact
    assert _require_array(simulation.calculate(PROBE, period)).item() == exact


@pytest.mark.parametrize("route", ["calculate_add", "calculate"])
def test_float32_add_rounds_above_a_midpoint_and_retains_masks(route):
    simulation = SimulationBuilder().build_default_simulation(
        CountryTaxBenefitSystem(), count=3
    )
    span = _parse_period("2024")
    months = span.get_subperiods(MONTH)[:3]
    for month, values in zip(
        months,
        [
            [1, 2, 7],
            np.ma.array([2**-24, 3, 100], mask=[False, False, True]),
            [2**-54, 4, 11],
        ],
        strict=True,
    ):
        simulation.set_input("salary", month, values)

    holder = simulation.get_holder("salary")
    exact = sum(
        Fraction(_require_array(holder.get_array(month))[0].item()) for month in months
    )
    upper = np.nextafter(np.float32(1), np.float32(np.inf))
    upper_fraction = Fraction(upper.item())
    midpoint = (1 + upper_fraction) / 2
    assert midpoint < exact < upper_fraction

    result = getattr(simulation, route)("salary", span)
    expected = np.array([upper, 9], dtype=np.float32)
    for value in (
        result,
        holder.get_array(span),
        simulation.calculate("salary", span),
    ):
        assert isinstance(value, np.ma.MaskedArray)
        np.testing.assert_array_equal(np.ma.getmaskarray(value), [False, False, True])
        np.testing.assert_array_equal(value.compressed(), expected, strict=True)


@pytest.mark.parametrize("route", ["calculate_add", "calculate"])
def test_float32_add_rounds_ties_and_recovers_range_boundaries(route):
    simulation = SimulationBuilder().build_default_simulation(
        CountryTaxBenefitSystem(), count=4
    )
    span = _parse_period("2024")
    maximum = np.finfo(np.float32).max
    for month, values in zip(
        span.get_subperiods(MONTH),
        [
            [2**54, 2**54, maximum, maximum],
            [1, 1 + 2**-23, 2**-149, 2**103],
            [-(2**54), -(2**54), -maximum, -(2**-149)],
            [2**-24, 2**-24, 0, 0],
        ],
        strict=False,
    ):
        simulation.set_input("salary", month, values)

    with np.errstate(over="raise"):
        result = getattr(simulation, route)("salary", span)

    expected = np.array([1, 1 + 2**-22, 2**-149, maximum], dtype=np.float32)
    holder = simulation.get_holder("salary")
    np.testing.assert_array_equal(result, expected, strict=True)
    np.testing.assert_array_equal(holder.get_array(span), expected, strict=True)
    assert holder.is_derived(span)


@pytest.mark.parametrize("route", ["calculate_add", "calculate"])
def test_empty_annual_flow_returns_uncached_scalar_zero_for_two_people(route):
    simulation = SimulationBuilder().build_default_simulation(
        CountryTaxBenefitSystem(), count=2
    )
    month = _parse_period("2024-01")
    simulation.set_input("salary", month, [1, 2])
    span = _parse_period("year:2024:0")
    holder = simulation.get_holder("salary")
    assert span.get_subperiods(MONTH) == []
    np.testing.assert_array_equal(holder.get_array(month), [1.0, 2.0])

    for method in (getattr(simulation, route), simulation.calculate):
        result = method("salary", span)
        assert type(result) is int
        assert result == 0
        assert ("salary", span) not in simulation._fast_cache
        assert holder.get_array(span) is None


@pytest.mark.parametrize("route", ["calculate_add", "calculate"])
@pytest.mark.parametrize(
    ("amounts", "expected"),
    [
        ([np.inf, -np.inf], np.nan),
        ([-0.0] * 12, 0.0),
        ([np.finfo(np.float32).max] * 2, np.inf),
        ([-np.finfo(np.float32).max] * 2, -np.inf),
    ],
    ids=[
        "opposite-infinities",
        "negative-zero",
        "positive-overflow",
        "negative-overflow",
    ],
)
def test_float32_add_preserves_special_values_and_overflow(route, amounts, expected):
    span = _parse_period("2024")
    months = span.get_subperiods(MONTH)
    inputs = dict(zip(map(str, months), amounts, strict=False))
    simulation = build(make_probe(MONTH, FLOW), inputs)
    holder = simulation.get_holder(PROBE)
    if expected == 0:
        assert all(
            np.signbit(_require_array(holder.get_array(month)).item())
            for month in months
        )

    with np.errstate(invalid="ignore", over="ignore"):
        result = getattr(simulation, route)(PROBE, span)

    expected = np.array([expected], dtype=np.float32)
    for value in (
        result,
        holder.get_array(span),
        simulation.calculate(PROBE, span),
    ):
        np.testing.assert_array_equal(value, expected, strict=True)
        if expected.item() == 0:
            assert not np.signbit(_require_array(value).item())


def test_flow_divide_is_still_cached_as_the_plain_monthly_value():
    probe = make_probe(YEAR, FLOW, with_formula=True)
    simulation = build(probe)
    twelfth = simulation.calculate_divide(PROBE, "2012-03")
    holder = simulation.get_holder(PROBE)
    assert holder.get_array("2012-03").tolist() == twelfth.tolist()
    assert holder.is_derived(periods.period("2012-03"))
    assert periods.period("2012-03") not in holder.get_input_periods()
    assert twelfth.tolist() == [pytest.approx(1012.0 / 12)]


def test_add_does_not_replace_an_input_stored_at_the_year():
    # A monthly FLOW variable whose input is stored at the year itself.
    probe = make_probe(MONTH, FLOW, with_formula=True, set_input=None)
    fresh, after, prior = fresh_and_after(
        probe, {"2012": 7}, ("calculate", "2012"), ("add", "2012")
    )
    assert prior == [sum(1200.0 + month for month in range(1, 13))]
    assert fresh == after == [7.0]


def test_divide_does_not_replace_an_input_stored_at_the_month():
    probe = make_probe(YEAR, FLOW, with_formula=True, set_input=None)
    fresh, after, prior = fresh_and_after(
        probe, {"2012-02": 24}, ("calculate", "2012-02"), ("divide", "2012-02")
    )
    assert prior == [pytest.approx(1012.0 / 12)]
    assert fresh == after == [24.0]


@pytest.mark.parametrize(
    "definition_period, period",
    [(YEAR, "year:2012:2"), (MONTH, "month:2012-01:3")],
)
def test_add_over_several_own_periods_does_not_make_a_plain_read_succeed(
    definition_period, period
):
    probe = make_probe(definition_period, FLOW, with_formula=True)
    fresh, after, prior = fresh_and_after(
        probe, {}, ("calculate", period), ("add", period)
    )
    assert isinstance(prior, list)
    assert fresh == after == "ValueError"


def test_add_over_a_day_variable_leaves_its_monthly_value_alone():
    # A plain read of a day variable over a month runs its formula for the
    # month; it does not sum the days.
    probe = make_probe(DAY, FLOW, with_formula=True)
    fresh, after, prior = fresh_and_after(
        probe, {}, ("calculate", "2012-01"), ("add", "2012-01")
    )
    assert prior == [31 * 1201.0]
    assert fresh == after == [1201.0]


def test_stock_add_in_a_branch_leaves_the_branch_annual_value_alone():
    probe = make_probe(MONTH, STOCK, with_formula=True)
    fresh = build(probe).get_branch("other")
    used = build(probe).get_branch("other")
    used.calculate_add(PROBE, "2012")
    assert run(used, "calculate", "2012") == run(fresh, "calculate", "2012")
    assert run(used, "calculate", "2012") == [1212.0]


def test_a_twelfth_of_an_integer_flow_is_not_cached_truncated():
    # Storing 1012 / 12 in an integer variable would truncate it to 84, so a
    # second monthly read would differ from the first.
    probe = make_probe(YEAR, FLOW, value_type=int, with_formula=True)
    fresh, after, prior = fresh_and_after(
        probe, {}, ("calculate", "2012-01"), ("calculate", "2012-01")
    )
    assert fresh == after == prior == [pytest.approx(1012 / 12)]


@pytest.mark.parametrize(
    "definition_period, native, target, option, first, second",
    [
        (MONTH, "2012-01", "2012", "add", [12.0], [24.0]),
        (YEAR, "2012", "2012-01", "divide", [1.0], [2.0]),
    ],
)
def test_an_option_refreshes_the_aggregate_it_cached_before(
    definition_period, native, target, option, first, second
):
    # The cached aggregate predates the new input; running the option again
    # replaces it, as on master, so the plain read follows the input.
    simulation = build(make_probe(definition_period, FLOW))
    simulation.set_input(PROBE, native, [12])
    assert run(simulation, option, target) == first
    simulation.set_input(PROBE, native, [24])
    assert run(simulation, option, target) == second
    assert run(simulation, "calculate", target) == second


@pytest.mark.parametrize(
    "definition_period, target, option, result",
    [
        (MONTH, "2012", "add", [sum(1200.0 + month for month in range(1, 13))]),
        (YEAR, "2012-02", "divide", [pytest.approx(1012.0 / 12)]),
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_an_option_in_a_branch_does_not_replace_a_parent_input(
    definition_period, target, option, result, nested
):
    probe = make_probe(definition_period, FLOW, with_formula=True, set_input=None)
    simulation = build(probe, {target: 7})
    if nested:
        simulation = simulation.get_branch("parent")
        # A raw holder write has an input mark, without a set_input record.
        # The nearest ancestor must take precedence over default's input.
        simulation.get_holder(PROBE).put_in_cache(
            [9], periods.period(target), simulation.branch_name
        )
    branch = simulation.get_branch("other")
    assert run(branch, option, target) == result
    assert run(branch, "calculate", target) == [9.0 if nested else 7.0]
    assert not branch.get_holder(PROBE).is_derived(
        periods.period(target), branch.branch_name
    )


@pytest.mark.parametrize(
    "definition_period, deleted, native, target, option, first, second",
    [
        (MONTH, "2012", "2012-01", "2012", "add", [12.0], [24.0]),
        (YEAR, "2012-01", "2012", "2012-01", "divide", [1.0], [2.0]),
    ],
)
def test_an_option_refreshes_its_aggregate_where_a_deleted_input_was(
    definition_period, deleted, native, target, option, first, second
):
    # Deleting the target input also removes its supplied-input record. The
    # aggregate subsequently cached there is derived, so running the option
    # again replaces it with the result from the current native inputs.
    probe = make_probe(definition_period, FLOW, set_input=None)
    simulation = build(probe, {deleted: 7})
    simulation.delete_arrays(PROBE, deleted)
    simulation.set_input(PROBE, native, [12])
    assert run(simulation, option, target) == first
    simulation.set_input(PROBE, native, [24])
    assert run(simulation, option, target) == second
    assert run(simulation, "calculate", target) == second


@pytest.mark.parametrize(
    "definition_period, stored, option, result",
    [
        (MONTH, "2012", "add", [sum(1200.0 + month for month in range(1, 13))]),
        (YEAR, "2012-02", "divide", [pytest.approx(1012.0 / 12)]),
    ],
)
def test_an_option_does_not_replace_an_input_restored_from_a_dump(
    definition_period, stored, option, result, tmp_path
):
    # ``restore_simulation`` restores storage's input mark and registers the
    # supplied input for replay. The option must preserve the visible input.
    probe = make_probe(definition_period, FLOW, with_formula=True, set_input=None)
    built = build(probe, {stored: 7})
    dump_simulation(built, str(tmp_path / "dump"))
    restored = restore_simulation(str(tmp_path / "dump"), built.tax_benefit_system)
    assert run(restored, option, stored) == result
    assert run(restored, "calculate", stored) == [7.0]
    assert not restored.get_holder(PROBE).is_derived(_parse_period(stored))


@pytest.mark.parametrize(
    "definition_period, option, target, later",
    [
        (MONTH, "add", "2012", "2013-01"),
        (YEAR, "divide", "2012-06", "2013"),
    ],
)
def test_an_option_result_does_not_carry_past_a_formula_end(
    definition_period, option, target, later
):
    probe = make_probe(definition_period, FLOW, with_formula=True)
    probe.end = "2012-12-31"
    fresh = build(probe, carry_over=True)
    used = build(probe, carry_over=True)
    run(used, option, target)
    assert used.get_holder(PROBE).is_derived(_parse_period(target))
    assert run(used, "calculate", later) == run(fresh, "calculate", later) == [0.0]
