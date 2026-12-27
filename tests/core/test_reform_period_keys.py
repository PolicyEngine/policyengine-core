"""Unit tests for the pure period-key helpers behind ``Reform.from_dict``."""

import pytest

from policyengine_core.periods import Instant, instant, period
from policyengine_core.reforms.reform import (
    _bounded_period_update_kwargs,
    _eternity_update_kwargs,
    _from_instant_update_kwargs,
    _period_key_update_kwargs,
    _range_update_kwargs,
    _update_start_instant,
)

# ---- individual per-format builders ---------------------------------------


def test_eternity_update_kwargs():
    assert _eternity_update_kwargs(0.5) == {"value": 0.5}


def test_range_update_kwargs():
    assert _range_update_kwargs("2026-01-01.2027-12-31", 0.5) == {
        "start": instant("2026-01-01"),
        "stop": instant("2027-12-31"),
        "value": 0.5,
    }


def test_bounded_period_update_kwargs():
    assert _bounded_period_update_kwargs("year:2026:5", 0.5) == {
        "period": period("year:2026:5"),
        "value": 0.5,
    }


def test_from_instant_update_kwargs():
    assert _from_instant_update_kwargs("2026-01-01", 0.5) == {
        "start": instant("2026-01-01"),
        "value": 0.5,
    }


# ---- dispatcher: classification + int coercion ----------------------------


@pytest.mark.parametrize(
    ("period_key", "expected"),
    [
        ("ETERNITY", {"value": 0.5}),
        ("2026", {"start": Instant((2026, 1, 1)), "value": 0.5}),
        ("2026-01", {"start": Instant((2026, 1, 1)), "value": 0.5}),
        ("2026-01-01", {"start": Instant((2026, 1, 1)), "value": 0.5}),
        ("2026-06-15", {"start": Instant((2026, 6, 15)), "value": 0.5}),
        (
            "2026-01-01.2027-12-31",
            {
                "start": Instant((2026, 1, 1)),
                "stop": Instant((2027, 12, 31)),
                "value": 0.5,
            },
        ),
        # Non-string key is coerced to str rather than raising.
        (2026, {"start": Instant((2026, 1, 1)), "value": 0.5}),
        # A range or a period with no end date.
        ("2026-01-01.onward", {"start": Instant((2026, 1, 1)), "value": 0.5}),
        ("2026.onward", {"start": Instant((2026, 1, 1)), "value": 0.5}),
        ("2026-01-01.2100-12-31", {"start": Instant((2026, 1, 1)), "value": 0.5}),
        ("2026-01-01.9999-12-31", {"start": Instant((2026, 1, 1)), "value": 0.5}),
        ("year:2000:101", {"start": Instant((2000, 1, 1)), "value": 0.5}),
        ("year:9999:2", {"start": Instant((9999, 1, 1)), "value": 0.5}),
        (
            "2026-01-01.2100-12-30",
            {
                "start": Instant((2026, 1, 1)),
                "stop": Instant((2100, 12, 30)),
                "value": 0.5,
            },
        ),
    ],
)
def test_period_key_update_kwargs_dispatch(period_key, expected):
    assert _period_key_update_kwargs(period_key, 0.5) == expected


def test_period_key_update_kwargs_compound_period():
    assert _period_key_update_kwargs("year:2026:5", 0.5) == {
        "period": period("year:2026:5"),
        "value": 0.5,
    }


def test_period_key_update_kwargs_malformed_raises():
    with pytest.raises(ValueError, match="'not-a-period' is not a valid instant"):
        _period_key_update_kwargs("not-a-period", 0.5)


@pytest.mark.parametrize(
    "period_key",
    [
        "onward",
        "onwards",
        "*",
        "forever",
        "2026-01-01.onwards",
        "2026-01-01.",
        ".2026-12-31",
        "onward.2026-12-31",
        "2026-1-1",
        "2026-1",
        "2026-1-1.2026-12-31",
        "2026-01-01.2026-1-31",
        "year:2026-1-1:1",
        "month:2026-1:3",
    ],
)
def test_period_keys_core_does_not_read_are_refused(period_key):
    """The message names the forms that are accepted."""
    with pytest.raises(ValueError, match="is not a valid instant") as refusal:
        _period_key_update_kwargs(period_key, 0.5)

    for accepted in ("2026-01-01.onward", "2026-01-01.2027-12-31", "ETERNITY"):
        assert accepted in str(refusal.value)


# ---- sort key -------------------------------------------------------------


@pytest.mark.parametrize(
    ("update_kwargs", "expected"),
    [
        ({"start": instant("2026-01-01"), "value": 1}, Instant((2026, 1, 1))),
        (
            {
                "start": instant("2026-01-01"),
                "stop": instant("2027-12-31"),
                "value": 1,
            },
            Instant((2026, 1, 1)),
        ),
        ({"period": period("year:2026:5"), "value": 1}, Instant((2026, 1, 1))),
        # Value-only (ETERNITY) sorts first as the all-time base.
        ({"value": 1}, Instant((1, 1, 1))),
    ],
)
def test_update_start_instant(update_kwargs, expected):
    assert _update_start_instant(update_kwargs) == expected
