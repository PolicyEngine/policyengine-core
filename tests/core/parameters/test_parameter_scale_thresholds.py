"""Check thresholds as of the requested date, before tax scales combine rows."""

from math import inf

import pytest

# The smoke job collects tests without the dev dependencies.
pytest.importorskip("hypothesis")

from hypothesis import given
from hypothesis import strategies as st

from policyengine_core.parameters import ParameterScale
from policyengine_core.periods import Instant
from tests.fixtures.retired_names import ALLOW_LINEAR_AVERAGE_SCALE

JAN = Instant((2024, 1, 1))
JUL = Instant((2024, 7, 1))


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
@pytest.mark.parametrize(
    ("scale_type", "component"),
    [
        ("single_amount", "amount"),
        ("marginal_amount", "amount"),
        ("marginal_rate", "rate"),
        ("linear_average_rate", "average_rate"),
    ],
)
def test_duplicate_threshold_names_scale_date_value_and_brackets(scale_type, component):
    scale = ParameterScale(
        "tax.table",
        {
            "metadata": {"type": scale_type},
            "brackets": [
                {"threshold": {"2024-01-01": 24_200}, component: {"2024-01-01": 92}},
                {"threshold": {"2024-01-01": 0}, component: {"2024-01-01": 0}},
                {
                    "threshold": {"2024-01-01": 24_300, "2024-07-01": 24_200},
                    component: {"2024-01-01": 104},
                },
            ],
        },
        "table.yaml",
    )

    assert scale(JAN).thresholds == [0, 24_200, 24_300]
    with pytest.raises(ValueError, match=r"tax\.table.*2024-07-01.*24200.*0 and 2"):
        scale(JUL)


@pytest.mark.filterwarnings(ALLOW_LINEAR_AVERAGE_SCALE)
@pytest.mark.parametrize("component", ["amount", "rate", "average_rate"])
def test_a_bracket_counts_once_its_value_starts(component: str) -> None:
    scale = ParameterScale(
        "tax.table",
        {
            "brackets": [
                {"threshold": {"2024-01-01": 100}, component: {"2024-01-01": 92}},
                {"threshold": {"2024-01-01": 100}, component: {"2024-07-01": 104}},
            ],
        },
        "table.yaml",
    )

    assert scale(JAN).thresholds == [100]
    with pytest.raises(ValueError, match="duplicate threshold 100 in brackets 0 and 1"):
        scale(JUL)


def test_same_threshold_across_dates_in_one_bracket():
    scale = ParameterScale(
        "tax.table",
        {
            "brackets": [
                {
                    "threshold": {"2024-01-01": 0, "2024-07-01": 0},
                    "amount": {"2024-01-01": 92, "2024-07-01": 104},
                },
            ],
        },
        "table.yaml",
    )

    assert scale(JAN).amounts == [92]
    assert scale(JUL).amounts == [104]


def test_negative_infinity_and_retired_brackets_keep_their_amounts():
    scale = ParameterScale(
        "tax.table",
        {
            "metadata": {"type": "single_amount"},
            "brackets": [
                {"threshold": {"2024-01-01": -inf}, "amount": {"2024-01-01": 1}},
                {"threshold": {"2024-01-01": inf}, "amount": {"2024-01-01": 2}},
                {"threshold": {"2024-01-01": inf}, "amount": {"2024-01-01": 3}},
            ],
        },
        "table.yaml",
    )

    result = scale(JAN)
    assert result.thresholds == [-inf, inf]
    assert result.amounts == [1, 5]


@given(threshold=st.floats(allow_nan=False, allow_infinity=False))
def test_any_finite_threshold_can_collide_when_a_bracket_starts(threshold):
    scale = ParameterScale(
        "tax.table",
        {
            "brackets": [
                {"threshold": {"2024-01-01": threshold}, "rate": {"2024-01-01": 0.1}},
                {"threshold": {"2024-07-01": threshold}, "rate": {"2024-01-01": 0.2}},
            ],
        },
        "table.yaml",
    )

    assert scale(JAN).thresholds == [threshold]
    with pytest.raises(ValueError, match="duplicate threshold"):
        scale(JUL)
