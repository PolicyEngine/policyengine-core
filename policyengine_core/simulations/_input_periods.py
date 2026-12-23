"""Uprating index values, and the order in which stored input periods are read."""

from __future__ import annotations

from typing import TYPE_CHECKING

from policyengine_core import periods
from policyengine_core.periods.config import ETERNITY, MONTH

if TYPE_CHECKING:
    from policyengine_core.parameters import Parameter
    from policyengine_core.periods import Instant, Period


def _uprating_index_value(parameter: Parameter, instant: Instant | str) -> float | None:
    """Return an uprating index's value at ``instant``, held flat where it has none.

    ``parameter`` is a variable's uprating index. Before the index's first
    value this returns that first value, as if the earliest value had been
    extended backward (country packages backdate parameters this way; a
    parameter itself returns ``None`` there). After an explicit null it
    returns the last value before the null. A value known for a period the
    index does not reach is therefore carried over unchanged until the index
    starts, then uprated with it. Returns ``None`` only if the index has no
    non-null value at all.
    """
    value = parameter(instant)
    if value is not None:
        return value
    defined = [
        value_at_instant
        for value_at_instant in getattr(parameter, "values_list", [])
        if value_at_instant.value is not None
    ]
    if not defined:
        return None
    # ``values_list`` runs from the latest instant to the earliest.
    instant_str = str(instant)
    for value_at_instant in defined:
        if value_at_instant.instant_str <= instant_str:
            return value_at_instant.value
    return defined[-1].value


_DAYS_BEFORE_MONTH = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)

# A leap year's extra day falls in this month, so later months start a day later.
_FEBRUARY = 2


def _end_order(period: Period) -> float:
    """Return a key that sorts periods by when they end.

    The key is the number of the day after the period's last day, counting
    days as ``date.toordinal`` does, and infinity for an eternity period.

    ``period.stop`` gives the same order wherever it has a value, but it
    raises for a period that ends after 9999-12-31 (``day:9999-12-30:3``),
    the last date ``datetime`` can represent. This is integer arithmetic on
    the same (proleptic Gregorian) calendar, so every period has a value and
    one that ends later always sorts later.
    """
    unit, (year, month, day), size = period
    if unit == ETERNITY:
        return float("inf")
    if unit == periods.DAY:
        day += size
    elif unit == MONTH:
        year, month = divmod(year * 12 + month - 1 + size, 12)
        month += 1
    else:
        year += size
    # The first day of that month, then ``day - 1`` days on: a day past the
    # month's end runs into the next month, as it does in ``period.stop``.
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    days_before_year = (
        (year - 1) * 365 + (year - 1) // 4 - (year - 1) // 100 + (year - 1) // 400
    )
    return (
        days_before_year
        + _DAYS_BEFORE_MONTH[month - 1]
        + (leap and month > _FEBRUARY)
        + day
    )


def _latest_input_key(period: Period, definition_period: str) -> tuple:
    """Sort key for the stored input that auto-carry-over or uprating reads.

    The input at the variable's own definition-period unit beats one in
    another unit; then the one that starts last wins; on a tie, the one that
    ends last (``_end_order``), then the larger unit, then the period's
    string form. Distinct periods never tie, so the input chosen depends only
    on which periods are stored, never on the order they were stored in (or
    on whether a value is in memory or on disk). Compare ``period.start``
    (temporal order): sorting Period tuples lexicographically puts "year"
    before "month" alphabetically, so a known "2023" annual value would win
    over a later "2024-06" monthly value (bug H1).
    """
    return (
        period.unit == definition_period,
        period.start,
        _end_order(period),
        periods.unit_weight(period.unit),
        str(period),
    )
