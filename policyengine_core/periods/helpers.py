"""Building instants and periods from strings, numbers, dates and tuples."""

from __future__ import annotations

import datetime
import os
from functools import lru_cache
from typing import TYPE_CHECKING, Never, overload

from policyengine_core import periods
from policyengine_core.periods import config

if TYPE_CHECKING:
    from policyengine_core.periods.instant_ import Instant
    from policyengine_core.periods.period_ import Period

# Global cache for instant objects to avoid repeated tuple creation
_instant_cache: dict = {}

# How many parts an instant is written with: a year and a month, or a year, a
# month and a day.
_YEAR_AND_MONTH_PARTS = 2
_YEAR_MONTH_AND_DAY_PARTS = 3

# How many ``:``-separated components a complex period string has: a unit and
# a start, or a unit, a start and a size.
_UNIT_AND_START_COMPONENTS = 2
_UNIT_START_AND_SIZE_COMPONENTS = 3


@lru_cache(maxsize=10000)
def _instant_from_string(instant_str: str) -> periods.Instant:
    """Parse an instant string, caching the result.

    Reads ``YYYY``, ``YYYY-MM`` and ``YYYY-MM-DD``, with a missing month or day
    set to 1, and raises ``ValueError`` for anything else.
    """
    if not config.INSTANT_PATTERN.match(instant_str):
        msg = (
            f"'{instant_str}' is not a valid instant. Instants are "
            "described using the 'YYYY-MM-DD' format, for instance "
            "'2015-06-15'."
        )
        raise ValueError(msg)
    parts = instant_str.split("-", 2)[:3]
    if len(parts) == 1:
        return periods.Instant((int(parts[0]), 1, 1))
    if len(parts) == _YEAR_AND_MONTH_PARTS:
        return periods.Instant((int(parts[0]), int(parts[1]), 1))
    return periods.Instant((int(parts[0]), int(parts[1]), int(parts[2])))


def _instant_cache_key(instant: object) -> tuple | None:
    """Return the cache key of a date, a number, a tuple or a list.

    The key is ``(year, month, day)``. Any other value has none.
    """
    if isinstance(instant, datetime.date):
        return (instant.year, instant.month, instant.day)
    if isinstance(instant, int):
        return (instant, 1, 1)
    if isinstance(instant, (tuple, list)):
        if len(instant) == 1:
            return (instant[0], 1, 1)
        if len(instant) == _YEAR_AND_MONTH_PARTS:
            return (instant[0], instant[1], 1)
        if len(instant) == _YEAR_MONTH_AND_DAY_PARTS:
            return tuple(instant)
    return None


def _instant_from_other_value(instant: object) -> periods.Instant:
    """Build the instant of a value that has no cache key.

    Each value that reaches it fails one of its checks, which raise
    AssertionError.
    """
    if not isinstance(instant, tuple):
        raise AssertionError(instant)  # noqa: TRY004  # keeps the AssertionError the assert raised
    if not (1 <= len(instant) <= _YEAR_MONTH_AND_DAY_PARTS):
        raise AssertionError
    if len(instant) == 1:
        return periods.Instant((instant[0], 1, 1))
    if len(instant) == _YEAR_AND_MONTH_PARTS:
        return periods.Instant((instant[0], instant[1], 1))
    return periods.Instant(instant)


@overload
def instant(instant: None) -> None: ...


@overload
def instant(
    instant: str
    | int
    | datetime.date
    | tuple[int, ...]
    | list[int]
    | periods.Period
    | periods.Instant,
) -> periods.Instant: ...


def instant(
    instant: Instant | Period | datetime.date | str | int | tuple | list | None,
) -> Instant | None:
    """Return a new instant, aka a triple of integers (year, month, day).

    >>> instant(2014)
    Instant((2014, 1, 1))
    >>> instant('2014')
    Instant((2014, 1, 1))
    >>> instant('2014-02')
    Instant((2014, 2, 1))
    >>> instant('2014-3-2')
    Instant((2014, 3, 2))
    >>> instant(instant('2014-3-2'))
    Instant((2014, 3, 2))
    >>> instant(period('month', '2014-3-2'))
    Instant((2014, 3, 2))

    >>> instant(None)
    """
    if instant is None:
        return None
    if isinstance(instant, periods.Instant):
        return instant
    if isinstance(instant, str):
        return _instant_from_string(instant)
    # Check Period before tuple since Period is a subclass of tuple
    if isinstance(instant, periods.Period):
        return instant.start

    # For other types, create a cache key and check the cache
    cache_key = _instant_cache_key(instant)
    if cache_key is None:
        # Fallback for unexpected types
        return _instant_from_other_value(instant)
    cached = _instant_cache.get(cache_key)
    if cached is None:
        cached = _instant_cache[cache_key] = periods.Instant(cache_key)
    return cached


def instant_date(instant: Instant | None) -> datetime.date | None:
    """Return the ``datetime.date`` of ``instant``, or ``None`` for ``None``.

    The dates are cached in ``config.date_by_instant_cache``, keyed by instant.
    """
    if instant is None:
        return None
    instant_date = config.date_by_instant_cache.get(instant)
    if instant_date is None:
        config.date_by_instant_cache[instant] = instant_date = datetime.date(*instant)
    return instant_date


@lru_cache(maxsize=1024)
def _parse_simple_period(value: str) -> Period | None:
    """Parse a simple period respecting the ISO format, caching the result.

    ``YYYY`` gives a year, ``YYYY-MM`` a month and ``YYYY-MM-DD`` a day, each of
    size 1. As ``strptime`` reads them, the month and the day may also have one
    digit (``2014-2``, ``2014-2-3``), and the day a space before one digit.
    Returns ``None`` for anything else.
    """
    try:
        date = datetime.datetime.strptime(value, "%Y").replace(tzinfo=datetime.UTC)
    except ValueError:
        try:
            date = datetime.datetime.strptime(value, "%Y-%m").replace(
                tzinfo=datetime.UTC
            )
        except ValueError:
            try:
                date = datetime.datetime.strptime(value, "%Y-%m-%d").replace(
                    tzinfo=datetime.UTC
                )
            except ValueError:
                return None
            else:
                return periods.Period(
                    (
                        config.DAY,
                        periods.Instant((date.year, date.month, date.day)),
                        1,
                    )
                )
        else:
            return periods.Period(
                (
                    config.MONTH,
                    periods.Instant((date.year, date.month, 1)),
                    1,
                )
            )
    else:
        return periods.Period(
            (config.YEAR, periods.Instant((date.year, date.month, 1)), 1)
        )


def _raise_period_error(value: object) -> Never:
    message = os.linesep.join(
        [
            (
                "Expected a period (eg. '2017', '2017-01', '2017-01-01', "
                f"...); got: '{value}'."
            ),
            "Learn more about legal period formats in OpenFisca:",
            "<https://openfisca.org/doc/coding-the-legislation/35_periods.html#periods-in-simulations>.",
        ]
    )
    raise ValueError(message)


@lru_cache(maxsize=1024)
def _period_from_string(value: str) -> periods.Period:
    """Parse a period string, caching the result.

    Reads a simple period (see ``_parse_simple_period``), ``<unit>:<start>`` or
    ``<unit>:<start>:<size>``, and raises ``ValueError`` for anything else. A
    start coarser than the unit (``month:2014``, ``day:2014-01``) also raises
    ``ValueError``.
    """
    # try to parse as a simple period
    result = _parse_simple_period(value)
    if result is not None:
        return result

    # complex period must have a ':' in their strings
    if ":" not in value:
        _raise_period_error(value)

    components = value.split(":")

    # left-most component must be a valid unit
    unit = components[0]
    if unit not in (config.DAY, config.MONTH, config.YEAR):
        _raise_period_error(value)

    # middle component must be a valid iso period
    base_period = _parse_simple_period(components[1])
    if not base_period:
        _raise_period_error(value)

    # period like year:2015-03 have a size of 1
    if len(components) == _UNIT_AND_START_COMPONENTS:
        size = 1
    # if provided, make sure the size is an integer
    elif len(components) == _UNIT_START_AND_SIZE_COMPONENTS:
        try:
            size = int(components[2])
        except ValueError:
            _raise_period_error(value)
    # if there is more than 2 ":" in the string, the period is invalid
    else:
        _raise_period_error(value)

    # reject ambiguous period such as month:2014
    if unit_weight(base_period.unit) > unit_weight(unit):
        _raise_period_error(value)

    return periods.Period((unit, base_period.start, size))


def period(value: Period | Instant | str | int) -> Period:
    """Return a new period, aka a triple (unit, start_instant, size).

    >>> period('2014')
    Period((YEAR, Instant((2014, 1, 1)), 1))
    >>> period('year:2014')
    Period((YEAR, Instant((2014, 1, 1)), 1))

    >>> period('2014-2')
    Period((MONTH, Instant((2014, 2, 1)), 1))
    >>> period('2014-02')
    Period((MONTH, Instant((2014, 2, 1)), 1))
    >>> period('month:2014-2')
    Period((MONTH, Instant((2014, 2, 1)), 1))

    >>> period('year:2014-2')
    Period((YEAR, Instant((2014, 2, 1)), 1))
    """
    if isinstance(value, periods.Period):
        return value

    if isinstance(value, periods.Instant):
        return periods.Period((config.DAY, value, 1))

    if value in ("ETERNITY", config.ETERNITY):
        return periods.Period(("eternity", instant(datetime.date.min), float("inf")))

    # check the type
    if isinstance(value, int):
        return periods.Period((config.YEAR, periods.Instant((value, 1, 1)), 1))

    if isinstance(value, str):
        return _period_from_string(value)

    _raise_period_error(value)
    return None


def key_period_size(period: Period) -> str:
    """Return a key that sorts periods by unit, then by size compared as text.

    The key is the string ``"<unit weight>_<size>"`` (see ``unit_weights``).
    Units sort from day to eternity, but within a unit the sizes compare as
    text, not as numbers, so a longer period can sort first.
    For example, sorting ``month:2014-01:3``, ``month:2014-01:12``,
    ``year:2014:2`` and ``year:2014:10`` by this key gives ``month:2014-01:12``,
    ``month:2014-01:3``, ``year:2014:10``, ``year:2014:2``.

    :param period: an OpenFisca period
    :return: a string

    >>> key_period_size(period('2014'))
    '300_1'
    >>> key_period_size(period('2013'))
    '300_1'
    >>> key_period_size(period('2014-01'))
    '200_1'

    """
    unit, _start, size = period

    return f"{unit_weight(unit)}_{size}"


def unit_weights() -> dict[str, int]:
    """Return a weight for each period unit that orders the units by length."""
    return {
        config.DAY: 100,
        config.MONTH: 200,
        config.YEAR: 300,
        config.ETERNITY: 400,
    }


def unit_weight(unit: str) -> int:
    """Return the weight of the period unit ``unit``, as ``unit_weights`` gives it.

    Raises ``KeyError`` for an unknown unit.
    """
    return unit_weights()[unit]
