"""Brackets that share a threshold keep their places, and the last one applies.

Each test compares a scale that has such brackets with the same scale without
the ones that end where they start.
"""

from typing import Any

import numpy as np
import pytest

from policyengine_core.taxscales import (
    LinearAverageRateTaxScale,
    MarginalAmountTaxScale,
    MarginalRateTaxScale,
    SingleAmountTaxScale,
    combine_tax_scales,
)
from tests.fixtures.retired_names import ALLOW_LINEAR_AVERAGE_SCALE

BASES = [-5.0, 0.0, 1.0, 40.0, 50.0, 50.5, 80.0, 1_000.0]


def scale(kind: Any, *rows: tuple[float, float]) -> Any:
    result = kind()
    for threshold, value in rows:
        result.insert_bracket(threshold, value)
    return result


def rates(*rows: tuple[float, float]) -> Any:
    return scale(MarginalRateTaxScale, *rows)


def calc(tax_scale: Any, **options: Any) -> list[float]:
    return list(tax_scale.calc(np.array(BASES), **options))


# A scale with brackets that end where they start, and the same scale without.
AT_THE_BOTTOM = [(0, 0.2), (0, 0.4), (80, 0.5)], [(0, 0.4), (80, 0.5)]
IN_THE_MIDDLE = [(0, 0.1), (50, 0.2), (50, 0.4)], [(0, 0.1), (50, 0.4)]
THREE_AT_ONE = [(0, 0.1), (50, 0.2), (50, 0.3), (50, 0.4)], [(0, 0.1), (50, 0.4)]
ALL_AT_ONE = [(0, 0.2), (0, 0.4)], [(0, 0.4)]
SCALES = pytest.mark.parametrize(
    ("rows", "applying"), [AT_THE_BOTTOM, IN_THE_MIDDLE, THREE_AT_ONE, ALL_AT_ONE]
)


def test_insert_bracket_keeps_every_bracket_in_place():
    result = rates((125_140, 0.45), (0, 0.2), (0, 0.4))
    assert result.thresholds == [0, 0, 125_140]
    assert result.rates == [0.2, 0.4, 0.45]


@SCALES
def test_rate_scales_apply_the_last_rate(rows, applying):
    both, last = rates(*rows), rates(*applying)
    bases = np.array(BASES[1:])
    assert calc(both) == calc(last)
    assert calc(both, factor=2) == calc(last, factor=2)
    assert calc(both, round_base_decimals=1) == calc(last, round_base_decimals=1)
    for method in ("marginal_rates", "rate_from_tax_base", "threshold_from_tax_base"):
        assert list(getattr(both, method)(bases)) == list(getattr(last, method)(bases))


def test_bracket_indices_count_every_bracket():
    result = rates((0, 0.2), (0, 0.4), (80, 0.5))
    indices = result.bracket_indices(np.array([10.0, 100.0]))
    assert list(indices) == [1, 2]
    assert list(result.rate_from_bracket_indice(indices)) == [0.4, 0.5]


def test_rates_from_minus_infinity():
    both = rates((-np.inf, 0.2), (-np.inf, 0.4), (50, 0.5))
    # A rate above 0 from minus infinity taxes an endless base.
    assert calc(both) == [np.inf] * len(BASES)
    assert list(both.marginal_rates(np.array([0.0, 60.0]))) == [0.4, 0.5]


@SCALES
def test_inverse(rows, applying):
    inverse = rates(*rows).inverse()
    assert inverse.thresholds == rates(*applying).inverse().thresholds
    assert inverse.rates == rates(*applying).inverse().rates


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
@SCALES
def test_to_average_and_back(rows, applying):
    average = rates(*rows).to_average()
    assert calc(average) == calc(rates(*applying).to_average())
    assert average.to_marginal().thresholds == [t for t, _ in applying]
    assert average.to_marginal().rates == pytest.approx([r for _, r in applying])


@SCALES
def test_adding_scales(rows, applying):
    # The scale with shared thresholds is added to another, then has one added.
    added = rates((0, 0.01), (60, 0.02))
    added.add_tax_scale(rates(*rows))
    changed = rates(*rows)
    changed.add_tax_scale(rates((0, 0.01), (60, 0.02)))
    expected = rates((0, 0.01), (60, 0.02))
    expected.add_tax_scale(rates(*applying))
    assert calc(added) == pytest.approx(calc(expected))
    assert calc(changed) == pytest.approx(calc(expected))
    node: Any = {"this": rates(*rows), "other": rates((0, 0.01), (60, 0.02))}
    assert calc(combine_tax_scales(node)) == pytest.approx(calc(expected))


def test_combine_bracket_with_a_limit_of_0():
    result = rates((0, 0.1), (50, 0.2))
    result.combine_bracket(0.4, 0, 0)  # From 0 to 0 there is nothing to add to.
    assert result.rates == [0.1, 0.2]


@pytest.mark.parametrize("no_limit", [(), (False,), (None,)])
def test_combine_bracket_with_no_limit(no_limit):
    result = rates((0, 0.1), (50, 0.2))
    result.combine_bracket(0.4, 0, *no_limit)  # The rate goes on every bracket.
    assert result.rates == [0.5, pytest.approx(0.6)]


@SCALES
def test_changing_rates_and_thresholds(rows, applying):
    for change in (
        lambda s: s.multiply_rates(2, inplace=False),
        lambda s: s.multiply_rates(2),
        lambda s: s.multiply_thresholds(1.5, inplace=False),
        lambda s: s.multiply_thresholds(1.26, decimals=0),
        lambda s: s.scale_tax_scales(3),
        lambda s: s.copy(),
    ):
        both, last = change(rates(*rows)), change(rates(*applying))
        assert len(both.thresholds) == len(both.rates) == len(rows)
        assert calc(both) == calc(last)


@pytest.mark.parametrize(
    ("kind", "attribute"),
    [
        (MarginalRateTaxScale, "rates"),
        (SingleAmountTaxScale, "amounts"),
        (MarginalAmountTaxScale, "amounts"),
    ],
)
def test_add_bracket_adds_to_the_bracket_that_applies(kind, attribute):
    result = scale(kind, (0, 1), (0, 3), (50, 5))
    result.add_bracket(0, 10)
    assert result.thresholds == [0, 0, 50]
    assert getattr(result, attribute) == [1, 13, 5]


def test_text_and_dictionary_forms():
    result = rates((0, 0.2), (0.0, 0.4), (80, 0.5))
    assert [line.strip() for line in repr(result).splitlines()] == [
        "- threshold: 0",
        "rate: 0.2",
        "- threshold: 0.0",
        "rate: 0.4",
        "- threshold: 80",
        "rate: 0.5",
    ]
    # A dictionary holds one value for each threshold: the one that applies.
    assert result.to_dict() == {"0": 0.4, "80": 0.5}
    rows = [(0, 3), (0, 7), (80, 9)]
    assert scale(SingleAmountTaxScale, *rows).to_dict() == {"0": 7, "80": 9}
    assert scale(MarginalAmountTaxScale, *rows).to_dict() == {"0": 10, "80": 9}


@pytest.mark.parametrize("threshold", [-np.inf, 0, 50])
def test_single_amounts_pay_the_last_amount(threshold):
    both = scale(SingleAmountTaxScale, (threshold, 3), (threshold, 7), (80, 9))
    last = scale(SingleAmountTaxScale, (threshold, 7), (80, 9))
    for right in (False, True):
        assert calc(both, right=right) == calc(last, right=right)


@pytest.mark.parametrize("threshold", [-np.inf, 0, 50])
def test_marginal_amounts_pay_every_amount(threshold):
    both = scale(MarginalAmountTaxScale, (threshold, 3), (threshold, 7), (80, 9))
    merged = scale(MarginalAmountTaxScale, (threshold, 10), (80, 9))
    assert calc(both) == calc(merged)


def test_average_rates_cannot_share_a_threshold():
    result = scale(LinearAverageRateTaxScale, (0, 0), (50, 0.1), (50, 0.2))
    with pytest.raises(ValueError, match="two brackets at threshold 50"):
        calc(result)
    with pytest.raises(ValueError, match="two brackets at threshold 50"):
        result.to_marginal()
