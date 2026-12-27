"""Every form of date key that core reads, through both of its readers."""

from typing import Any

import pytest

from policyengine_core import reforms
from policyengine_core.periods import instant
from policyengine_core.reforms.reform import _period_key_update_kwargs

# Read when a test runs, so that each test fails on its own without the change.
core_reforms: Any = reforms

#: Each key, and the first and last day it names.
DATES_BY_KEY = {
    "ETERNITY": ("0000-01-01", None),
    "2026": ("2026-01-01", None),
    "2026-01": ("2026-01-01", None),
    "2026-01-01": ("2026-01-01", None),
    "2026-06-15": ("2026-06-15", None),
    "2026-01-01.2027-12-31": ("2026-01-01", "2027-12-31"),
    # A key that isn't text is read as its text.
    2026: ("2026-01-01", None),
    # A range or a period with no end date.
    "2026-01-01.onward": ("2026-01-01", None),
    "2026.onward": ("2026-01-01", None),
    "2026-01-01.2100-12-31": ("2026-01-01", None),
    "2026-01-01.9999-12-31": ("2026-01-01", None),
    "year:2000:101": ("2000-01-01", None),
    "year:9999:2": ("9999-01-01", None),
    "2026-01-01.2100-12-30": ("2026-01-01", "2100-12-30"),
    # Periods.
    "year:2026:5": ("2026-01-01", "2030-12-31"),
    "year:2026": ("2026-01-01", "2026-12-31"),
    "year:2026-04-06:1": ("2026-04-06", "2027-04-05"),
    "month:2026-01:3": ("2026-01-01", "2026-03-31"),
    "day:2026-01-01:3": ("2026-01-01", "2026-01-03"),
}


@pytest.mark.parametrize(("period_key", "dates"), DATES_BY_KEY.items())
def test_period_keys_give_their_first_and_last_day(period_key, dates):
    assert core_reforms.read_period_key(period_key, "taxes.rate") == dates


@pytest.mark.parametrize(("period_key", "dates"), DATES_BY_KEY.items())
def test_period_key_update_kwargs_gives_the_same_dates(period_key, dates):
    """policyengine-uk passes them to ``Parameter.update``."""
    start, end = dates
    expected: dict = {"value": 0.5}
    if start != "0000-01-01":
        expected["start"] = instant(start)
    if end is not None:
        expected["stop"] = instant(end)

    assert _period_key_update_kwargs(period_key, 0.5) == expected


def test_value_without_a_key_applies_for_a_century():
    """``None`` stands for the key of a value given as ``{path: value}``."""
    assert core_reforms.read_period_key(None, "taxes.rate") == (
        "2000-01-01",
        "2099-12-31",
    )


@pytest.mark.parametrize(
    "period_key",
    [
        "not-a-period",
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
    """Both readers refuse them, and the message names the key."""
    for refuse in (
        lambda: core_reforms.read_period_key(period_key, "taxes.rate"),
        lambda: _period_key_update_kwargs(period_key, 0.5),
    ):
        with pytest.raises(core_reforms.ReformDictionaryError) as refusal:
            refuse()
        assert f"'{period_key}'" in str(refusal.value)
