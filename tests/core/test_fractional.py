"""Compare short decimal population arithmetic to integer-cent expectations."""

import os
import subprocess
import sys

import numpy as np
import pytest

from policyengine_core._fractional import FractionalArray, as_operand, sum_by_group
from policyengine_core.country_template.entities import Person
from policyengine_core.periods import MONTH
from policyengine_core.populations import population
from policyengine_core.simulations import simulation
from policyengine_core.variables import Variable


def money(values):
    return as_operand(np.asarray(values, dtype=np.float64), "currency-USD")


def test_default_precision_in_a_fresh_process():
    env = os.environ.copy()
    env.pop("POLICYENGINE_EXPERIMENTAL_PRECISION", None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import numpy as np
from policyengine_core._fractional import PRECISION
from policyengine_core.variables import VALUE_TYPES

assert PRECISION == "fraction"
assert VALUE_TYPES[float]["dtype"] == np.float64
""",
        ],
        env=env,
        check=True,
    )


@pytest.mark.parametrize("offset", [0, 50_000])
def test_products_ratios_and_cliffs(offset):
    # 8 sizes, 10 shares and three independently specified cent positions.
    bases = np.arange(15_960, 55_721, 5_680)[:, None]
    amount = money(bases)
    for percent in (100, 130, 133, 135, 138, 150, 185, 200, 250, 400):
        rate = percent / 100
        cents = bases * percent + offset * 100 + [-1, 0, 1]
        income = money(cents / 100)
        limit = offset + rate * amount
        below = np.broadcast_to([True, False, False], income.shape)
        above = np.broadcast_to([False, False, True], income.shape)
        np.testing.assert_array_equal(income < limit, below)
        np.testing.assert_array_equal(income <= limit, ~above)
        np.testing.assert_array_equal(income - offset - amount * rate > 0, above)
        np.testing.assert_array_equal((income - offset) / amount > rate, above)


def test_fractional_rows_do_not_depend_on_other_rows():
    # The last rows must retain float64 semantics even in a mixed population.
    amounts = money([21_640, 150.00001, -0.0, -21_640, 1e19, np.inf, np.nan])
    expected = np.asarray(amounts) * 1.38
    expected[0], expected[3] = 29_863.20, -29_863.20
    for result in (amounts * 1.38, np.full(amounts.shape, 1.38) * amounts):
        np.testing.assert_array_equal(result, expected)
        assert np.signbit(result[2])
    assert (amounts[:1] * 1.38)[0] == expected[0]


def test_numpy_output_and_zero_denominators():
    source = money([29_863.2, 10])
    target = money([0, -1])
    mask = np.ones_like(source, dtype=bool)
    mask[1] = False
    with np.errstate(divide="raise"):
        result = np.divide(source, [2.0, 0.0], out=target, where=mask)
        assert result is target
        np.testing.assert_array_equal(target, [14_931.6, -1])
        with pytest.raises(FloatingPointError):
            np.divide(source, 0)
    assert np.sum(source) == 29_873.2
    assert not isinstance(source > 1, FractionalArray)


def test_unchanged_formula_reads_and_cached_results(
    isolated_tax_benefit_system, make_simulation, monkeypatch
):
    class Funds(Variable):
        label = "Available funds"
        value_type = float
        unit = "currency-USD"
        definition_period = MONTH
        entity = Person

    def share_formula(person, period):
        return person("Funds", period) / 21_640

    class Share(Variable):
        label = "Fraction of annual allowance"
        value_type = float
        unit = "/1"
        definition_period = MONTH
        entity = Person

        formula = share_formula

    system = isolated_tax_benefit_system
    for module in (population, simulation):
        monkeypatch.setattr(module, "PRECISION", "fraction")
    system.add_variables(Funds, Share)
    for name in ("Funds", "Share"):
        system.variables[name].dtype = np.float64
    sim = make_simulation(system, {"Funds": [29_863.2, 29_863.21]}, "2025-01")
    calculated = sim.calculate("Share", "2025-01")
    assert calculated[0] == 1.38
    assert calculated[1] > 1.38
    assert type(calculated) is np.ndarray
    assert type(sim.calculate("Share", "2025-01")) is np.ndarray
    assert type(sim.calculate("Funds", "2025-01")) is np.ndarray


def test_monthly_cliff_and_ratio_use_the_same_annual_cents():
    # The originals are whole dollars. Even with an exactly represented rate,
    # 68,300 / 12 and (27,320 / 12) * 2.5 differ in binary64.
    income = money([68_299.99, 68_300, 68_300.01]) / 12
    guideline = money([27_320]) / 12
    limit = guideline * 2.5
    np.testing.assert_array_equal(income < limit, [True, False, False])
    np.testing.assert_array_equal(income <= limit, [True, True, False])
    np.testing.assert_array_equal(income / guideline > 2.5, [False, False, True])


@pytest.mark.parametrize("offset", [0, 50_000])
def test_converting_equivalent_annual_amounts_to_months(offset):
    # Generate the inputs and expected decisions independently with integers.
    guidelines = np.arange(15_960, 55_721, 5_680)[:, None]
    base = money(guidelines) / 12
    extra = money(offset) / 12
    for percent in (100, 130, 133, 135, 138, 150, 185, 200, 250, 400):
        cutoff = guidelines * percent + offset * 100
        cents = cutoff + np.array([-1, 0, 1])
        monthly = money(cents / 100) / 12
        limit = extra + base * (percent / 100)
        np.testing.assert_array_equal(monthly <= limit, cents <= cutoff)
        np.testing.assert_array_equal(monthly < limit, cents < cutoff)
        np.testing.assert_array_equal(
            monthly - extra - base * (percent / 100) > 0,
            cents > cutoff,
        )


def test_decimal_array_rate_on_either_side_of_currency():
    rates = np.array([1.003, 0.123456, 1.38, -1.003])[:, None]
    amounts = money([1_000, 2_000])
    expected = np.array(
        [[1003, 2006], [123.456, 246.912], [1380, 2760], [-1003, -2006]]
    )
    for limits in (amounts * rates, rates * amounts):
        np.testing.assert_array_equal(limits, expected)
        np.testing.assert_array_equal(limits[0], 1.003 * amounts)
        assert not np.any(expected < limits)
        assert np.all(expected <= limits)
        assert np.all(expected - 0.01 < limits)
        assert np.all(expected + 0.01 > limits)


def test_subcent_values_are_never_snapped_to_a_boundary():
    exact = 27_320 / 12
    deviations = money(np.nextafter(exact, [-np.inf, np.inf]))
    np.testing.assert_array_equal(deviations * 2.5, np.asarray(deviations) * 2.5)
    assert not (money([28_132]) <= money([28_131.998]))[0]
    assert (money([1.005]) * 2)[0] == 2.01
    rates = np.array([np.nextafter(1.003, np.inf), np.nan, np.inf, 1e20])
    np.testing.assert_array_equal(money([1_000]) * rates, 1_000 * rates)


def test_group_bounds_are_checked_before_cancellation():
    # Each large member fits separately. The partial sums exceed the bound
    # for exact integers before cancellation. Only that group falls back.
    huge = 400_000_000.0
    values = money([0.1, 0.2] + [huge] * 10 + [0.01] + [-huge] * 10 + [np.nan])
    groups = np.array([0, 0] + [1] * 21 + [2])
    ordinary = np.bincount(groups, weights=np.asarray(values), minlength=4)
    expected = ordinary.copy()
    expected[0] = 0.3
    np.testing.assert_array_equal(sum_by_group(groups, values, 4), expected)


def test_two_currency_views_keep_multiplication_commutative():
    monthly = money([27_320, 12_000]) / 12
    rates = np.full_like(monthly, 1.38)
    rates[1] = 1.003
    for result in (rates * monthly, monthly * rates):
        np.testing.assert_array_equal(result, [3_141.8, 1_003])
    # A large amount times a short rate fits when using a small denominator.
    large = money([6_000_000])
    np.testing.assert_array_equal(large * np.array([1.38]), large * 1.38)


@pytest.mark.parametrize("months", range(1, 13))
def test_rate_on_each_remaining_month_count(months):
    # $55,720 split over 11 months at 165% should give exactly $8,358.
    # The largest row also requires reducing the fraction before multiplying.
    cents = np.array([5_572_000, 1_565_000, 27_288_001, 300_000_001])
    monthly = money(cents / 100) / months
    for rate_units in (1_650_000, 1_100_000, 1_003_000, 123_456):
        expected = (cents * rate_units) / (months * 100 * 1_000_000)
        rate = rate_units / 1_000_000
        for rates in (rate, np.full(len(cents), rate), np.full_like(monthly, rate)):
            for result in (monthly * rates, rates * monthly):
                np.testing.assert_array_equal(result, expected)
                assert not np.any(expected < result)
                assert np.all(expected <= result)
