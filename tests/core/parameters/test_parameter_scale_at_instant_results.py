"""Results of ``ParameterScale._get_at_instant``: the tax scale for a date.

Each test builds a scale of one kind and records the class of tax scale it
gives on a date, with the thresholds and the amounts or rates of the brackets
that apply then.
"""

import warnings
from typing import Any

import pytest

from policyengine_core.parameters import ParameterNode
from policyengine_core.taxscales import (
    LinearAverageRateTaxScale,
    MarginalAmountTaxScale,
    MarginalRateTaxScale,
    SingleAmountTaxScale,
)
from tests.fixtures.retired_names import ALLOW_LINEAR_AVERAGE_SCALE


def _scale(brackets, **metadata) -> Any:
    data = {"brackets": brackets}
    if metadata:
        data["metadata"] = metadata
    with warnings.catch_warnings():
        # Brackets that never apply warn when the scale is built.
        warnings.simplefilter("ignore")
        root: Any = ParameterNode("", data={"scale": data})
    return root.scale


def test_a_single_amount_scale():
    scale = _scale(
        [
            {"threshold": {"2015-01-01": 0}, "amount": {"2015-01-01": 10}},
            {"threshold": {"2015-01-01": 100}, "amount": {"2015-01-01": 20}},
            {"threshold": {"2015-01-01": 200}},
            {"amount": {"2015-01-01": 40}},
        ],
        type="single_amount",
    )

    result = scale("2016-01-01")

    assert type(result) is SingleAmountTaxScale
    assert result.thresholds == [0, 100]
    assert result.amounts == [10, 20]


def test_a_single_amount_scale_adds_up_brackets_at_infinity():
    scale = _scale(
        [
            {"threshold": {"2015-01-01": 0}, "amount": {"2015-01-01": 10}},
            {"threshold": {"2015-01-01": float("inf")}, "amount": {"2015-01-01": 1}},
            {"threshold": {"2015-01-01": float("inf")}, "amount": {"2015-01-01": 2}},
        ],
        type="single_amount",
    )

    result = scale("2016-01-01")

    assert type(result) is SingleAmountTaxScale
    assert result.thresholds == [0, float("inf")]
    assert result.amounts == [10, 3]


def test_a_marginal_amount_scale_from_brackets_with_amounts():
    scale = _scale(
        [
            {"threshold": {"2015-01-01": 100}, "amount": {"2015-01-01": 20}},
            {"threshold": {"2015-01-01": 0}, "amount": {"2015-01-01": 10}},
            {"threshold": {"2015-01-01": 200}, "rate": {"2015-01-01": 0.5}},
        ]
    )

    result = scale("2016-01-01")

    assert type(result) is MarginalAmountTaxScale
    assert result.thresholds == [0, 100]
    assert result.amounts == [10, 20]


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
def test_a_linear_average_rate_scale_multiplies_rates_by_their_base():
    scale = _scale(
        [
            {
                "threshold": {"2015-01-01": 0},
                "average_rate": {"2015-01-01": 0.1},
                "base": {"2015-01-01": 2},
            },
            {"threshold": {"2015-01-01": 100}, "average_rate": {"2015-01-01": 0.2}},
            {"threshold": {"2016-01-01": 300}, "average_rate": {"2015-01-01": 0.3}},
        ]
    )

    before = scale("2015-06-01")
    after = scale("2016-06-01")

    assert type(before) is LinearAverageRateTaxScale
    assert before.thresholds == [0, 100]
    assert before.rates == [pytest.approx(0.2), pytest.approx(0.2)]
    assert after.thresholds == [0, 100, 300]
    assert after.rates == [pytest.approx(0.2), pytest.approx(0.2), pytest.approx(0.3)]


def test_a_marginal_rate_scale_multiplies_rates_by_their_base():
    scale = _scale(
        [
            {
                "threshold": {"2015-01-01": 0},
                "rate": {"2015-01-01": 0.1},
                "base": {"2015-01-01": 2},
            },
            {"threshold": {"2015-01-01": 100}, "rate": {"2015-01-01": 0.2}},
            {"threshold": {"2015-01-01": float("inf")}, "rate": {"2015-01-01": 0.3}},
            {"threshold": {"2015-01-01": float("inf")}, "rate": {"2015-01-01": 0.4}},
            {"rate": {"2015-01-01": 0.9}},
        ]
    )

    result = scale("2015-06-01")

    assert type(result) is MarginalRateTaxScale
    assert result.thresholds == [0, 100, float("inf")]
    assert result.rates == [
        pytest.approx(0.2),
        pytest.approx(0.2),
        pytest.approx(0.7),
    ]


def test_a_marginal_rate_scale_orders_its_brackets_by_threshold():
    scale = _scale(
        [
            {"threshold": {"2015-01-01": 100}, "rate": {"2015-01-01": 0.2}},
            {"threshold": {"2015-01-01": 0}, "rate": {"2015-01-01": 0.1}},
        ]
    )

    result = scale("2015-06-01")

    assert type(result) is MarginalRateTaxScale
    assert result.thresholds == [0, 100]
    assert result.rates == [0.1, 0.2]


def test_a_scale_without_brackets_is_an_empty_marginal_rate_scale():
    result = _scale([])("2015-06-01")

    assert type(result) is MarginalRateTaxScale
    assert result.thresholds == []
    assert result.rates == []


def test_a_scale_whose_file_repeats_a_threshold_raises():
    root: Any = ParameterNode(
        "",
        data={
            "scale": {
                "brackets": [
                    {"threshold": {"2015-01-01": 10}, "rate": {"2015-01-01": 0.1}},
                    {"threshold": {"2015-01-01": 10}, "rate": {"2015-01-01": 0.2}},
                ]
            }
        },
        file_path="scale.yaml",
    )

    with pytest.raises(ValueError, match="duplicate threshold") as error:
        root.scale("2015-06-01")
    assert str(error.value) == (
        "Scale 'scale' on 2015-06-01 has duplicate threshold 10 in brackets 0 and 1."
    )
