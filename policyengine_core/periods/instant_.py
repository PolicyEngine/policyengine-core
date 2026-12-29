"""The ``Instant`` class: a date, as a (year, month, day) tuple."""

import calendar
import datetime
from typing import Literal

from policyengine_core import periods
from policyengine_core.periods import config

_MONTHS_PER_YEAR = 12
_DECEMBER = 12
_LAST_DAY_OF_DECEMBER = 31
# The month number that one past December reaches before it wraps to January.
_MONTH_AFTER_DECEMBER = 13


def _first_day_of(year: int, month: int, day: int, unit: str) -> tuple[int, int, int]:
    """Return the first day of the month or year holding the date.

    For any other unit, the date itself.
    """
    if unit == config.MONTH:
        return year, month, 1
    if unit == config.YEAR:
        return year, 1, 1
    return year, month, day


def _last_day_of(year: int, month: int, day: int, unit: str) -> tuple[int, int, int]:
    """Return the last day of the month or year holding the date.

    For any other unit, the date itself.
    """
    if unit == config.MONTH:
        return year, month, calendar.monthrange(year, month)[1]
    if unit == config.YEAR:
        return year, _DECEMBER, _LAST_DAY_OF_DECEMBER
    return year, month, day


def _days_later(year: int, month: int, day: int, offset: int) -> tuple[int, int, int]:
    """Return the date ``offset`` days after the date, or before it if negative."""
    day += offset
    if offset < 0:
        while day < 1:
            month -= 1
            if month == 0:
                year -= 1
                month = _DECEMBER
            day += calendar.monthrange(year, month)[1]
    elif offset > 0:
        month_last_day = calendar.monthrange(year, month)[1]
        while day > month_last_day:
            month += 1
            if month == _MONTH_AFTER_DECEMBER:
                year += 1
                month = 1
            day -= month_last_day
            month_last_day = calendar.monthrange(year, month)[1]
    return year, month, day


def _months_later(year: int, month: int, day: int, offset: int) -> tuple[int, int, int]:
    """Return the date ``offset`` months after the date, or before it if negative.

    The day is kept within the month reached.
    """
    month += offset
    if offset < 0:
        while month < 1:
            year -= 1
            month += _MONTHS_PER_YEAR
    elif offset > 0:
        while month > _MONTHS_PER_YEAR:
            year += 1
            month -= _MONTHS_PER_YEAR
    month_last_day = calendar.monthrange(year, month)[1]
    return year, month, min(day, month_last_day)


def _years_later(year: int, month: int, day: int, offset: int) -> tuple[int, int, int]:
    """Return the date ``offset`` years after the date, or before it if negative.

    The day is kept within the month reached, as February 29th in a year
    that has none.
    """
    year += offset
    month_last_day = calendar.monthrange(year, month)[1]
    return year, month, min(day, month_last_day)


class Instant(tuple):
    """A date, as a tuple of three integers: (year, month, day).

    As a tuple, it compares in date order and can be a dictionary key.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        """Transform instant to to its Python representation as a string.

        >>> repr(instant(2014))
        'Instant((2014, 1, 1))'
        >>> repr(instant('2014-2'))
        'Instant((2014, 2, 1))'
        >>> repr(instant('2014-2-3'))
        'Instant((2014, 2, 3))'
        """
        return f"{self.__class__.__name__}({super().__repr__()})"

    def __str__(self) -> str:
        """Transform instant to a string.

        >>> str(instant(2014))
        '2014-01-01'
        >>> str(instant('2014-2'))
        '2014-02-01'
        >>> str(instant('2014-2-3'))
        '2014-02-03'

        """
        instant_str = config.str_by_instant_cache.get(self)
        if instant_str is None:
            config.str_by_instant_cache[self] = instant_str = self.date.isoformat()
        return instant_str

    @property
    def date(self) -> datetime.date:
        """Convert instant to a date.

        >>> instant(2014).date
        datetime.date(2014, 1, 1)
        >>> instant('2014-2').date
        datetime.date(2014, 2, 1)
        >>> instant('2014-2-3').date
        datetime.date(2014, 2, 3)
        """
        instant_date = config.date_by_instant_cache.get(self)
        if instant_date is None:
            config.date_by_instant_cache[self] = instant_date = datetime.date(*self)
        return instant_date

    @property
    def day(self) -> int:
        """Extract day from instant.

        >>> instant(2014).day
        1
        >>> instant('2014-2').day
        1
        >>> instant('2014-2-3').day
        3
        """
        return self[2]

    @property
    def month(self) -> int:
        """Extract month from instant.

        >>> instant(2014).month
        1
        >>> instant('2014-2').month
        2
        >>> instant('2014-2-3').month
        2
        """
        return self[1]

    def period(self, unit: str, size: int = 1) -> "periods.Period":
        """Create a new period starting at instant.

        >>> instant(2014).period('month')
        Period(('month', Instant((2014, 1, 1)), 1))
        >>> instant('2014-2').period('year', 2)
        Period(('year', Instant((2014, 2, 1)), 2))
        >>> instant('2014-2-3').period('day', size = 2)
        Period(('day', Instant((2014, 2, 3)), 2))
        """
        if unit not in (
            config.DAY,
            config.MONTH,
            config.YEAR,
        ):
            msg = f"Invalid unit: {unit} of type {type(unit)}"
            raise AssertionError(msg)
        if not (size >= 1 if isinstance(size, int) else False):
            msg = f"Invalid size: {size} of type {type(size)}"
            raise AssertionError(msg)
        return periods.Period((unit, self, size))

    def offset(
        self, offset: int | Literal["first-of", "last-of"], unit: str
    ) -> "Instant":
        """Increment (or decrement) the given instant with offset units.

        >>> instant(2014).offset(1, 'day')
        Instant((2014, 1, 2))
        >>> instant(2014).offset(1, 'month')
        Instant((2014, 2, 1))
        >>> instant(2014).offset(1, 'year')
        Instant((2015, 1, 1))

        >>> instant('2014-1-31').offset(1, 'day')
        Instant((2014, 2, 1))
        >>> instant('2014-1-31').offset(1, 'month')
        Instant((2014, 2, 28))
        >>> instant('2014-1-31').offset(1, 'year')
        Instant((2015, 1, 31))

        >>> instant('2011-2-28').offset(1, 'day')
        Instant((2011, 3, 1))
        >>> instant('2011-2-28').offset(1, 'month')
        Instant((2011, 3, 28))
        >>> instant('2012-2-29').offset(1, 'year')
        Instant((2013, 2, 28))

        >>> instant(2014).offset(-1, 'day')
        Instant((2013, 12, 31))
        >>> instant(2014).offset(-1, 'month')
        Instant((2013, 12, 1))
        >>> instant(2014).offset(-1, 'year')
        Instant((2013, 1, 1))

        >>> instant('2011-3-1').offset(-1, 'day')
        Instant((2011, 2, 28))
        >>> instant('2011-3-31').offset(-1, 'month')
        Instant((2011, 2, 28))
        >>> instant('2012-2-29').offset(-1, 'year')
        Instant((2011, 2, 28))

        >>> instant('2014-1-30').offset(3, 'day')
        Instant((2014, 2, 2))
        >>> instant('2014-10-2').offset(3, 'month')
        Instant((2015, 1, 2))
        >>> instant('2014-1-1').offset(3, 'year')
        Instant((2017, 1, 1))

        >>> instant(2014).offset(-3, 'day')
        Instant((2013, 12, 29))
        >>> instant(2014).offset(-3, 'month')
        Instant((2013, 10, 1))
        >>> instant(2014).offset(-3, 'year')
        Instant((2011, 1, 1))

        >>> instant(2014).offset('first-of', 'month')
        Instant((2014, 1, 1))
        >>> instant('2014-2').offset('first-of', 'month')
        Instant((2014, 2, 1))
        >>> instant('2014-2-3').offset('first-of', 'month')
        Instant((2014, 2, 1))

        >>> instant(2014).offset('first-of', 'year')
        Instant((2014, 1, 1))
        >>> instant('2014-2').offset('first-of', 'year')
        Instant((2014, 1, 1))
        >>> instant('2014-2-3').offset('first-of', 'year')
        Instant((2014, 1, 1))

        >>> instant(2014).offset('last-of', 'month')
        Instant((2014, 1, 31))
        >>> instant('2014-2').offset('last-of', 'month')
        Instant((2014, 2, 28))
        >>> instant('2012-2-3').offset('last-of', 'month')
        Instant((2012, 2, 29))

        >>> instant(2014).offset('last-of', 'year')
        Instant((2014, 12, 31))
        >>> instant('2014-2').offset('last-of', 'year')
        Instant((2014, 12, 31))
        >>> instant('2014-2-3').offset('last-of', 'year')
        Instant((2014, 12, 31))
        """
        year, month, day = self
        if unit not in (
            config.DAY,
            config.MONTH,
            config.YEAR,
        ):
            msg = f"Invalid unit: {unit} of type {type(unit)}"
            raise AssertionError(msg)
        if offset == "first-of":
            year, month, day = _first_day_of(year, month, day, unit)
        elif offset == "last-of":
            year, month, day = _last_day_of(year, month, day, unit)
        else:
            if not isinstance(offset, int):
                msg = f"Invalid offset: {offset} of type {type(offset)}"
                raise AssertionError(msg)
            if unit == config.DAY:
                year, month, day = _days_later(year, month, day, offset)
            elif unit == config.MONTH:
                year, month, day = _months_later(year, month, day, offset)
            elif unit == config.YEAR:
                year, month, day = _years_later(year, month, day, offset)

        return self.__class__((year, month, day))

    @property
    def year(self) -> int:
        """Extract year from instant.

        >>> instant(2014).year
        2014
        >>> instant('2014-2').year
        2014
        >>> instant('2014-2-3').year
        2014
        """
        return self[0]
