import numpy as np
import pytest

from policyengine_core import taxscales, tools
from tests.fixtures.retired_names import ALLOW_LINEAR_AVERAGE_SCALE


def test_bracket_indices():
    tax_base = np.array([0, 1, 2, 3, 4, 5])
    tax_scale = taxscales.LinearAverageRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(2, 0)
    tax_scale.add_bracket(4, 0)

    result = tax_scale.bracket_indices(tax_base)

    tools.assert_near(result, [0, 0, 0, 1, 1, 2])


def test_bracket_indices_with_factor():
    tax_base = np.array([0, 1, 2, 3, 4, 5])
    tax_scale = taxscales.LinearAverageRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(2, 0)
    tax_scale.add_bracket(4, 0)

    result = tax_scale.bracket_indices(tax_base, factor=2.0)

    tools.assert_near(result, [0, 0, 0, 0, 1, 1])


def test_bracket_indices_with_round_decimals():
    tax_base = np.array([0, 1, 2, 3, 4, 5])
    tax_scale = taxscales.LinearAverageRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(2, 0)
    tax_scale.add_bracket(4, 0)

    result = tax_scale.bracket_indices(tax_base, round_decimals=0)

    tools.assert_near(result, [0, 0, 1, 1, 2, 2])


def test_bracket_indices_without_tax_base():
    tax_base = np.array([])
    tax_scale = taxscales.LinearAverageRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(2, 0)
    tax_scale.add_bracket(4, 0)

    with pytest.raises(taxscales.EmptyArgumentError):
        tax_scale.bracket_indices(tax_base)


def test_bracket_indices_without_brackets():
    tax_base = np.array([0, 1, 2, 3, 4, 5])
    tax_scale = taxscales.LinearAverageRateTaxScale()

    with pytest.raises(taxscales.EmptyArgumentError):
        tax_scale.bracket_indices(tax_base)


def test_to_dict():
    tax_scale = taxscales.LinearAverageRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(100, 0.1)

    result = tax_scale.to_dict()

    assert result == {"0": 0.0, "100": 0.1}


def test_calc():
    tax_base = np.array([1, 1.5, 2, 2.5, 3.0, 4.0])
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(1, 0.1)
    tax_scale.add_bracket(2, 0.2)
    tax_scale.add_bracket(3, 0)

    result = tax_scale.calc(tax_base)

    tools.assert_near(
        result,
        [0, 0.05, 0.1, 0.2, 0.3, 0.3],
        absolute_error_margin=1e-10,
    )


def test_calc_without_round():
    tax_base = np.array([200, 200.2, 200.002, 200.6, 200.006, 200.5, 200.005])
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(100, 0.1)

    result = tax_scale.calc(tax_base)

    tools.assert_near(
        result,
        [10, 10.02, 10.0002, 10.06, 10.0006, 10.05, 10.0005],
        absolute_error_margin=1e-10,
    )


def test_calc_when_round_is_1():
    tax_base = np.array([200, 200.2, 200.002, 200.6, 200.006, 200.5, 200.005])
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(100, 0.1)

    result = tax_scale.calc(tax_base, round_base_decimals=1)

    tools.assert_near(
        result,
        [10, 10.0, 10.0, 10.1, 10.0, 10, 10.0],
        absolute_error_margin=1e-10,
    )


def test_calc_when_round_is_2():
    tax_base = np.array([200, 200.2, 200.002, 200.6, 200.006, 200.5, 200.005])
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(100, 0.1)

    result = tax_scale.calc(tax_base, round_base_decimals=2)

    tools.assert_near(
        result,
        [10, 10.02, 10.0, 10.06, 10.00, 10.05, 10],
        absolute_error_margin=1e-10,
    )


def test_calc_when_round_is_3():
    tax_base = np.array([200, 200.2, 200.002, 200.6, 200.006, 200.5, 200.005])
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(100, 0.1)

    result = tax_scale.calc(tax_base, round_base_decimals=3)

    tools.assert_near(
        result,
        [10, 10.02, 10.0, 10.06, 10.001, 10.05, 10],
        absolute_error_margin=1e-10,
    )


def test_marginal_rates():
    tax_base = np.array([0, 10, 50, 125, 250])
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(100, 0.1)
    tax_scale.add_bracket(200, 0.2)

    result = tax_scale.marginal_rates(tax_base)

    tools.assert_near(result, [0, 0, 0, 0.1, 0.2])


def test_inverse():
    gross_tax_base = np.array([1, 2, 3, 4, 5, 6])
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(1, 0)
    tax_scale.add_bracket(3, 0)
    net_tax_base = gross_tax_base - tax_scale.calc(gross_tax_base)

    result = tax_scale.inverse()

    tools.assert_near(result.calc(net_tax_base), gross_tax_base, 1e-15)


def test_scale_tax_scales():
    tax_base = np.array([1, 2, 3])
    tax_base_scale = 12.345
    scaled_tax_base = tax_base * tax_base_scale
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(1, 0)
    tax_scale.add_bracket(2, 0)
    tax_scale.add_bracket(3, 0)

    result = tax_scale.scale_tax_scales(tax_base_scale)

    tools.assert_near(result.thresholds, scaled_tax_base)


def test_inverse_scaled_marginal_tax_scales():
    gross_tax_base = np.array([1, 2, 3, 4, 5, 6])
    gross_tax_base_scale = 12.345
    scaled_gross_tax_base = gross_tax_base * gross_tax_base_scale
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(1, 0.1)
    tax_scale.add_bracket(3, 0.05)
    scaled_tax_scale = tax_scale.scale_tax_scales(gross_tax_base_scale)
    scaled_net_tax_base = +scaled_gross_tax_base - scaled_tax_scale.calc(
        scaled_gross_tax_base
    )

    result = scaled_tax_scale.inverse()

    tools.assert_near(result.calc(scaled_net_tax_base), scaled_gross_tax_base, 1e-13)


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
def test_to_average():
    tax_base = np.array([1, 1.5, 2, 2.5])
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(1, 0.1)
    tax_scale.add_bracket(2, 0.2)

    result = tax_scale.to_average()

    # Note: assert_near doesn't work for inf.
    assert result.thresholds == [0, 1, 2, np.inf]
    assert result.rates == [0, 0, 0.05, 0.2]
    tools.assert_near(
        result.calc(tax_base),
        [0, 0.0375, 0.1, 0.125],
        absolute_error_margin=1e-10,
    )


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
@pytest.mark.parametrize("rate", [0, 0.37])
def test_to_average_of_a_single_bracket(rate):
    # One bracket used to raise UnboundLocalError: the top rate was read from
    # a loop variable that only the second and later brackets set.
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, rate)

    result = tax_scale.to_average()

    # For rate 0.37: 1 * 0.37 = 0.37, 1.5 * 0.37 = 0.555,
    # and 1_000 * 0.37 = 370. Negative bases owe no marginal tax.
    tax_base = np.array([-1, 0, 1, 1.5, 1_000])
    tools.assert_near(
        result.calc(tax_base),
        [0, 0, rate, 1.5 * rate, 1_000 * rate],
        absolute_error_margin=1e-10,
    )
    assert result.thresholds == [0, np.inf]
    assert result.rates == [rate, rate]
    assert result.to_marginal().rates == [rate]


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
@pytest.mark.parametrize("rates_type", [list, np.array])
def test_to_average_uses_last_paired_rate(rates_type):
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.thresholds = [0, 100]
    tax_scale.rates = rates_type([0.1, 0.2, 0.8])

    result = tax_scale.to_average()

    assert result.thresholds == [0, 100, np.inf]
    # Tax at 100 is 100 * 0.1 = 10, so its average rate is 10 / 100 = 0.1.
    # The terminal marginal rate paired with threshold 100 is 0.2, not 0.8.
    assert result.rates == [0, 0.1, 0.2]


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
@pytest.mark.parametrize("rates_type", [list, np.array])
def test_to_average_of_a_single_bracket_uses_its_paired_rate(rates_type):
    # The surplus rate 0.8 used to send one bracket down the path for longer
    # scales, which gave an average scale that levied no tax.
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.thresholds = [0]
    tax_scale.rates = rates_type([0.3, 0.8])

    result = tax_scale.to_average()

    assert result.thresholds == [0, np.inf]
    assert result.rates == [0.3, 0.3]
    tools.assert_near(
        result.calc(np.array([-1, 0, 1, 1_000])),
        [0, 0, 0.3, 300],
        absolute_error_margin=1e-10,
    )


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
@pytest.mark.parametrize("threshold", [50, -50])
def test_to_average_rejects_a_single_bracket_away_from_0(threshold):
    # One bracket from 50 taxes 0.37 * (base - 50), so its average rate is
    # 0.37 * (1 - 50 / base). No linear average rate scale levies that tax.
    # This used to give an average scale that taxed every base at 0, and a
    # round trip to a bracket from 0. Before that it raised UnboundLocalError.
    # From -50 the tax at base 0 is 0.37 * 50 = 18.5, but an average rate
    # scale taxes a base of 0 at 0.
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(threshold, 0.37)

    with pytest.raises(ValueError, match="cannot convert one bracket"):
        tax_scale.to_average()


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
@pytest.mark.parametrize("threshold", [50, -50])
def test_to_average_of_a_single_zero_rate_bracket_away_from_0(threshold):
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(threshold, 0)

    result = tax_scale.to_average()

    assert result.thresholds == [threshold, np.inf]
    assert result.rates == [0, 0]
    tools.assert_near(
        result.calc(np.array([-1_000, threshold, 0, 1_000])),
        [0, 0, 0, 0],
        absolute_error_margin=1e-10,
    )
    round_trip = result.to_marginal()
    assert round_trip.thresholds == [threshold]
    assert round_trip.rates == [0]


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
@pytest.mark.parametrize(
    ("thresholds", "average_rates"),
    [
        # Tax at 100 is 0.1 * (100 - 50) = 5, so its average rate is 0.05.
        ([50, 100], [0, 0.05, 0.2]),
        # Tax at 100 is 0.1 * (100 + 50) = 15, so its average rate is 0.15.
        ([-50, 100], [0, 0.15, 0.2]),
    ],
)
def test_to_average_keeps_a_first_threshold_away_from_0(thresholds, average_rates):
    # The first threshold used to become 0. From 50, that taxed a base of 50
    # at 50 * (50 * 0.05 / 100) = 1.25 instead of 0, and the round trip gave
    # brackets from 0 and 100 with rates 0.05 and 0.2.
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(thresholds[0], 0.1)
    tax_scale.add_bracket(thresholds[1], 0.2)

    result = tax_scale.to_average()

    assert result.thresholds == [*thresholds, np.inf]
    tools.assert_near(result.rates, average_rates, absolute_error_margin=1e-12)
    tools.assert_near(
        result.calc(np.array(thresholds)),
        tax_scale.calc(np.array(thresholds)),
        absolute_error_margin=1e-10,
    )
    round_trip = result.to_marginal()
    assert round_trip.thresholds == thresholds
    tools.assert_near(round_trip.rates, [0.1, 0.2], absolute_error_margin=1e-12)


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
def test_to_average_with_no_tax_at_a_threshold_of_0():
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(-50, 0)
    tax_scale.add_bracket(0, 0.2)
    tax_scale.add_bracket(100, 0.3)

    result = tax_scale.to_average()

    # Tax at 100 is 0.2 * 100 = 20, so its average rate is 0.2.
    assert result.thresholds == [-50, 0, 100, np.inf]
    tools.assert_near(result.rates, [0, 0, 0.2, 0.3], absolute_error_margin=1e-12)
    round_trip = result.to_marginal()
    assert round_trip.thresholds == [-50, 0, 100]
    tools.assert_near(round_trip.rates, [0, 0.2, 0.3], absolute_error_margin=1e-12)


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
def test_to_average_rejects_tax_at_a_threshold_of_0():
    # Tax at 0 is 0.1 * 50 = 5, but an average rate scale taxes 0 at 0. This
    # used to raise ZeroDivisionError.
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(-50, 0.1)
    tax_scale.add_bracket(0, 0.2)
    tax_scale.add_bracket(100, 0.3)

    with pytest.raises(ValueError, match="threshold of 0 at which the tax is 5"):
        tax_scale.to_average()


def test_rate_from_bracket_indice():
    tax_base = np.array([0, 1_000, 1_500, 50_000])
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(400, 0.1)
    tax_scale.add_bracket(15_000, 0.4)

    bracket_indice = tax_scale.bracket_indices(tax_base)
    result = tax_scale.rate_from_bracket_indice(bracket_indice)

    assert isinstance(result, np.ndarray)
    assert (result == np.array([0.0, 0.1, 0.1, 0.4])).all()


def test_rate_from_tax_base():
    tax_base = np.array([0, 3_000, 15_500, 500_000])
    tax_scale = taxscales.MarginalRateTaxScale()
    tax_scale.add_bracket(0, 0)
    tax_scale.add_bracket(400, 0.1)
    tax_scale.add_bracket(15_000, 0.4)
    tax_scale.add_bracket(200_000, 0.6)

    result = tax_scale.rate_from_tax_base(tax_base)

    assert isinstance(result, np.ndarray)
    assert (result == np.array([0.0, 0.1, 0.4, 0.6])).all()
