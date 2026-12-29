"""Results of ``parse_uprating_base`` for each kind of ``uprating`` block.

These tests record the base instant, base value and floor setting that
``parse_uprating_base`` returns for valid blocks, and the exception type and
message it raises for each malformed one, so that a change to how the
function is organised can be checked against today's results.
"""

import datetime
import re

import pytest

from policyengine_core.parameters import Parameter
from policyengine_core.parameters.operations._base_mode_uprating import (
    parse_uprating_base,
)
from policyengine_core.periods import Instant, instant, period

PARAMETER = Parameter("gov.amount", data={"2025-01-01": 100})
MESSAGE_PREFIX = "Failed to uprate gov.amount from its base: "


def exact_message(message: str) -> str:
    return f"^{re.escape(MESSAGE_PREFIX + message)}$"


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        (
            {"parameter": "index", "base": {"period": 2025}},
            (Instant((2025, 1, 1)), None, False),
        ),
        (
            {
                "parameter": "index",
                "base": {"period": "2025-03-01", "value": 1.5, "floor": True},
                "rounding": 50,
            },
            (Instant((2025, 3, 1)), 1.5, True),
        ),
        (
            {
                "parameter": "index",
                "base": {"period": datetime.date(2025, 3, 1), "value": 7},
            },
            (Instant((2025, 3, 1)), 7, False),
        ),
        (
            {"parameter": "index", "base": {"period": instant("2024-06-01")}},
            (Instant((2024, 6, 1)), None, False),
        ),
        (
            {"parameter": "index", "base": {"period": period("month:2024-06")}},
            (Instant((2024, 6, 1)), None, False),
        ),
        (
            {"parameter": "index", "base": {"period": "2025", "floor": False}},
            (Instant((2025, 1, 1)), None, False),
        ),
    ],
    ids=["year", "date-text", "date", "instant", "period", "year-text"],
)
def test_valid_block_returns_instant_value_and_floor(meta: dict, expected: tuple):
    result = parse_uprating_base(PARAMETER, meta)

    assert result == expected
    assert isinstance(result[0], Instant)
    assert type(result[1]) is type(expected[1])


def test_meta_is_read_not_changed():
    base = {"period": 2025, "value": 3}
    meta = {"parameter": "index", "base": base}

    parse_uprating_base(PARAMETER, meta)

    assert meta == {"parameter": "index", "base": {"period": 2025, "value": 3}}
    assert meta["base"] is base


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        (
            {
                "parameter": "index",
                "base": {"period": 2025},
                "self": 1,
                "start_instant": 2,
                1: 3,
            },
            (
                "base mode takes only `parameter`, `base` and `rounding`, not "
                "`1`, `self`, `start_instant`."
            ),
        ),
        ({"base": {"period": 2025}}, "`parameter` names no index."),
        ({"parameter": 3, "base": {"period": 2025}}, "`parameter` names no index."),
        (
            {"parameter": "self", "base": {"period": 2025}},
            "`parameter: self` names no index for base mode to read.",
        ),
        (
            {"parameter": "index", "base": 2025},
            (
                "`base` must be a mapping with a `period` and an optional `value` "
                "and `floor`, not 2025."
            ),
        ),
        (
            {"parameter": "index", "base": {"period": 2025, "values": 3, "zz": 1}},
            "`base` takes only `period`, `value` and `floor`, not `values`, `zz`.",
        ),
        ({"parameter": "index", "base": {}}, "`base` has no `period`."),
        ({"parameter": "index", "base": {"period": None}}, "`base` has no `period`."),
    ],
    ids=[
        "unknown-keys",
        "no-parameter",
        "parameter-not-text",
        "parameter-self",
        "base-not-mapping",
        "unknown-base-keys",
        "no-period",
        "null-period",
    ],
)
def test_malformed_block_raises(meta: dict, message: str):
    with pytest.raises(ValueError, match=exact_message(message)):
        parse_uprating_base(PARAMETER, meta)


def test_block_without_base_raises_key_error():
    with pytest.raises(KeyError, match=r"^'base'$"):
        parse_uprating_base(PARAMETER, {"parameter": "index"})


@pytest.mark.parametrize(
    "base_period",
    [True, 2.5, "2020-02-30", 0, "soon", 10**20, [2025]],
    ids=[
        "bool",
        "float",
        "impossible-date",
        "year-zero",
        "text",
        "huge-year",
        "list",
    ],
)
def test_period_that_is_no_instant_raises(base_period: object):
    message = (
        f"`base.period` {base_period!r} is not a period or instant, such as "
        "2025 or 2025-01-01."
    )
    with pytest.raises(ValueError, match=exact_message(message)):
        parse_uprating_base(
            PARAMETER, {"parameter": "index", "base": {"period": base_period}}
        )


@pytest.mark.parametrize(
    "stated_value",
    ["1", float("nan"), float("inf"), True, 10**400],
    ids=["text", "nan", "infinity", "bool", "too-large-for-a-float"],
)
def test_value_that_is_no_finite_number_raises(stated_value: object):
    message = f"`base.value` {stated_value!r} is not a finite number."
    with pytest.raises(ValueError, match=exact_message(message)):
        parse_uprating_base(
            PARAMETER,
            {"parameter": "index", "base": {"period": 2025, "value": stated_value}},
        )


@pytest.mark.parametrize(
    "floor_at_base",
    ["yes", None, 1],
    ids=["text", "null", "int"],
)
def test_floor_that_is_no_bool_raises(floor_at_base: object):
    message = f"`base.floor` {floor_at_base!r} is not `true` or `false`."
    with pytest.raises(ValueError, match=exact_message(message)):
        parse_uprating_base(
            PARAMETER,
            {"parameter": "index", "base": {"period": 2025, "floor": floor_at_base}},
        )


def test_first_failing_check_decides_the_message():
    # Each block below fails several checks; the message names the first.
    message = "base mode takes only `parameter`, `base` and `rounding`, not `x`."
    with pytest.raises(ValueError, match=exact_message(message)):
        parse_uprating_base(PARAMETER, {"parameter": 1, "base": 2025, "x": 1})
    with pytest.raises(ValueError, match=exact_message("`parameter` names no index.")):
        parse_uprating_base(PARAMETER, {"parameter": 1, "base": 2025})
    with pytest.raises(ValueError, match=exact_message("`base` has no `period`.")):
        parse_uprating_base(
            PARAMETER,
            {"parameter": "index", "base": {"value": "x", "floor": "y"}},
        )
    message = "`base.value` 'x' is not a finite number."
    with pytest.raises(ValueError, match=exact_message(message)):
        parse_uprating_base(
            PARAMETER,
            {"parameter": "index", "base": {"period": 2025, "value": "x", "floor": 2}},
        )
