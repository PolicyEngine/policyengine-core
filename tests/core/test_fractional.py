"""Compare short decimal population arithmetic to integer-cent expectations."""

import numpy as np
import pytest

from policyengine_core._fractional import FractionalArray, as_operand
from policyengine_core.country_template.entities import Person
from policyengine_core.periods import MONTH
from policyengine_core.populations import population
from policyengine_core.simulations import simulation
from policyengine_core.variables import Variable


def money(values):
    return as_operand(np.asarray(values, dtype=np.float64), "currency-USD")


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
