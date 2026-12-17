"""The order of a variable's stored inputs: which one a later period reads.

``Holder.fallback_input_period`` picks, by ``latest_input_key``, the input
that uprating grows or auto-carry-over carries to a period.
"""

from policyengine_core import periods
from policyengine_core.periods import Period

_DAYS_BEFORE_MONTH = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
_FEBRUARY = 2


def end_order(period: Period) -> float:
    """Sort periods by when they end.

    The number of the day after the period's last day, counting days as
    ``date.toordinal`` does. ``period.stop`` gives the same order wherever it
    has a value, but it raises for a period that ends after 9999-12-31
    (``day:9999-12-30:3``), the last date ``datetime`` can represent. This is
    integer arithmetic on the same (proleptic Gregorian) calendar, so every
    period has a value and one that ends later always sorts later.
    """
    unit, (year, month, day), size = period
    if unit == periods.ETERNITY:
        return float("inf")
    if unit == periods.DAY:
        day += size
    elif unit == periods.MONTH:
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


def latest_input_key(period: Period, definition_period: str) -> tuple:
    """Sort key for the stored input that auto-carry-over or uprating reads.

    The input at the variable's own definition-period unit beats one in
    another unit; then the one that starts last wins; on a tie, the one that
    ends last (``end_order``), then the larger unit, then the period's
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
        end_order(period),
        periods.unit_weight(period.unit),
        str(period),
    )
