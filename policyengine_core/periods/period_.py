"""The ``Period`` class: a span of time, as a (unit, start, size) tuple."""

from __future__ import annotations

import calendar
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, List

from policyengine_core import periods
from policyengine_core.periods import config, helpers

if TYPE_CHECKING:
    from policyengine_core.periods.instant_ import Instant

_MONTHS_PER_YEAR = 12
_DECEMBER = 12
_LAST_DAY_OF_DECEMBER = 31
# The month number that one past December reaches before it wraps to January.
_MONTH_AFTER_DECEMBER = 13


def _one_year_string(year: int, month: int) -> str:
    """Write a period one year long that starts on the first day of ``month``."""
    if month == 1:
        # civil year starting from january
        return str(year)
    # rolling year
    return f"{config.YEAR}:{year}-{month:02d}"


def _days_string(unit: str, year: int, month: int, day: int, size: int) -> str:
    """Write a period of ``size`` days that starts on the date."""
    if size == 1:
        return f"{year}-{month:02d}-{day:02d}"
    return f"{unit}:{year}-{month:02d}-{day:02d}:{size}"


def _check_year_unit(unit: object) -> None:
    """Raise `AssertionError` unless the unit is a year, as `Period.stop` did."""
    if unit != "year":
        msg = f"Invalid unit: {unit} of type {type(unit)}"
        raise AssertionError(msg)


class Period(tuple):
    """Toolbox to handle date intervals.

    A period is a triple (unit, start, size), where unit is either "month" or "year",
    where start format is a
    (year, month, day) triple, and where size is an integer > 1.

    Since a period is a triple it can be used as a dictionary key.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        """Transform period to to its Python representation as a string.

        >>> repr(period('year', 2014))
        "Period(('year', Instant((2014, 1, 1)), 1))"
        >>> repr(period('month', '2014-2'))
        "Period(('month', Instant((2014, 2, 1)), 1))"
        >>> repr(period('day', '2014-2-3'))
        "Period(('day', Instant((2014, 2, 3)), 1))"
        """
        return f"{self.__class__.__name__}({super().__repr__()})"

    def __str__(self) -> str:
        """Transform period to a string.

        >>> str(period(YEAR, 2014))
        '2014'

        >>> str(period(YEAR, '2014-2'))
        'year:2014-02'
        >>> str(period(MONTH, '2014-2'))
        '2014-02'

        >>> str(period(YEAR, 2012, size = 2))
        'year:2012:2'
        >>> str(period(MONTH, 2012, size = 2))
        'month:2012-01:2'
        >>> str(period(MONTH, 2012, size = 12))
        '2012'

        >>> str(period(YEAR, '2012-3', size = 2))
        'year:2012-03:2'
        >>> str(period(MONTH, '2012-3', size = 2))
        'month:2012-03:2'
        >>> str(period(MONTH, '2012-3', size = 12))
        'year:2012-03'
        """
        unit, start_instant, size = self
        if unit == config.ETERNITY:
            return "ETERNITY"
        year, month, day = start_instant

        # 1 year long period
        if (unit == config.MONTH and size == _MONTHS_PER_YEAR) or (
            unit == config.YEAR and size == 1
        ):
            return _one_year_string(year, month)
        # simple month
        if unit == config.MONTH and size == 1:
            return f"{year}-{month:02d}"
        # several civil years
        if unit == config.YEAR and month == 1:
            return f"{unit}:{year}:{size}"

        if unit == config.DAY:
            return _days_string(unit, year, month, day, size)

        # complex period
        return f"{unit}:{year}-{month:02d}:{size}"

    @property
    def date(self) -> datetime.date:
        """The start date of a period of size 1, as a ``datetime.date``.

        For a longer period, raises ``AssertionError``.
        """
        if self.size != 1:
            msg = f'"date" is undefined for a period of size > 1: {self}'
            raise AssertionError(msg)
        return self.start.date

    @property
    def days(self) -> int:
        """Count the number of days in period.

        >>> period('day', 2014).days
        365
        >>> period('month', 2014).days
        365
        >>> period('year', 2014).days
        365

        >>> period('day', '2014-2').days
        28
        >>> period('month', '2014-2').days
        28
        >>> period('year', '2014-2').days
        365

        >>> period('day', '2014-2-3').days
        1
        >>> period('month', '2014-2-3').days
        28
        >>> period('year', '2014-2-3').days
        365
        """
        return (self.stop.date - self.start.date).days + 1

    def intersection(self, start: Instant, stop: Instant) -> Period | None:
        """Return the part of the period from ``start`` to ``stop``, both included.

        A ``None`` bound sets no limit. Returns ``None`` when the period and the
        bounds don't overlap, and the period itself when it lies within them.
        Otherwise the result is in years when it runs from 1 January to 31 December,
        in months when it runs from the first day of a month to the last day of a
        month, and in days otherwise.
        """
        if start is None and stop is None:
            return self
        period_start = self[1]
        period_stop = self.stop
        if start is None:
            start = period_start
        if stop is None:
            stop = period_stop
        if stop < period_start or period_stop < start:
            return None
        intersection_start = max(period_start, start)
        intersection_stop = min(period_stop, stop)
        if intersection_start == period_start and intersection_stop == period_stop:
            return self
        if (
            intersection_start.day == 1
            and intersection_start.month == 1
            and intersection_stop.day == _LAST_DAY_OF_DECEMBER
            and intersection_stop.month == _DECEMBER
        ):
            return self.__class__(
                (
                    "year",
                    intersection_start,
                    intersection_stop.year - intersection_start.year + 1,
                )
            )
        if (
            intersection_start.day == 1
            and intersection_stop.day
            == calendar.monthrange(intersection_stop.year, intersection_stop.month)[1]
        ):
            return self.__class__(
                (
                    "month",
                    intersection_start,
                    (
                        (intersection_stop.year - intersection_start.year) * 12
                        + intersection_stop.month
                        - intersection_start.month
                        + 1
                    ),
                )
            )
        return self.__class__(
            (
                "day",
                intersection_start,
                (intersection_stop.date - intersection_start.date).days + 1,
            )
        )

    def get_subperiods(
        self, unit: str, *, calendar_aligned: bool = True
    ) -> list[Period]:
        """Split the period into periods of unit ``unit``.

        Years and months are calendar ones by default, as many as the period
        has, from the one it starts in. Inputs are stored by calendar year and
        month, so formulas read them with these. When the period starts later
        in its first year or month, they begin before it and end before it does.

        With ``calendar_aligned=False``, they split the period exactly, on the
        anniversaries of its first day. Where a month or year has no such day,
        as with the 31st, one piece runs on to the next one that does.

        Days always run from the period's first to its last.

        Examples:
        >>> period('2017').get_subperiods(MONTH)
        >>> [period('2017-01'), period('2017-02'), ... period('2017-12')]

        >>> period('year:2014:2').get_subperiods(YEAR)
        >>> [period('2014'), period('2015')]

        >>> period('year:2014-03:2').get_subperiods(YEAR)
        >>> [period('2014'), period('2015')]

        >>> period('year:2014-03:2').get_subperiods(YEAR, calendar_aligned=False)
        >>> [period('year:2014-03'), period('year:2015-03')]

        """
        if self.unit == config.ETERNITY:
            # ``ETERNITY`` periods carry ``size=float("inf")``; any attempt
            # to build ``range(self.size)`` below would crash with a
            # cryptic ``TypeError: 'float' object cannot be interpreted as
            # an integer``. Fail fast with a clear message instead (bug H7).
            msg = "ETERNITY periods cannot be subdivided into finite periods."
            raise ValueError(msg)

        if helpers.unit_weight(self.unit) < helpers.unit_weight(unit):
            msg = f"Cannot subdivide {self.unit} into {unit}"
            raise ValueError(msg)

        if self.size <= 0:
            return []

        if unit in (config.YEAR, config.MONTH) and not calendar_aligned:
            return self._split_on_anniversaries(unit)

        if unit == config.YEAR:
            return [self.this_year.offset(i, config.YEAR) for i in range(self.size)]

        if unit == config.MONTH:
            return [
                self.first_month.offset(i, config.MONTH)
                for i in range(self.size_in_months)
            ]

        if unit == config.DAY:
            return [self.first_day.offset(i, config.DAY) for i in range(self.days)]
        return None

    def _split_on_anniversaries(self, unit: str) -> list[Period]:
        """Split the period into years or months that start on its first day's date."""
        count = self.size if unit == config.YEAR else self.size_in_months
        # A year or month without that day gives an earlier one, so it starts nothing
        steps = [
            i for i in range(count) if self.start.offset(i, unit).day == self.start.day
        ]
        return [
            self.start.offset(step, unit).period(unit, following - step)
            for step, following in zip(steps, [*steps[1:], count], strict=True)
        ]

    def offset(self, offset: int, unit: str | None = None) -> Period:
        """Increment (or decrement) the given period with offset units.

        >>> period('day', 2014).offset(1)
        Period(('day', Instant((2014, 1, 2)), 365))
        >>> period('day', 2014).offset(1, 'day')
        Period(('day', Instant((2014, 1, 2)), 365))
        >>> period('day', 2014).offset(1, 'month')
        Period(('day', Instant((2014, 2, 1)), 365))
        >>> period('day', 2014).offset(1, 'year')
        Period(('day', Instant((2015, 1, 1)), 365))

        >>> period('month', 2014).offset(1)
        Period(('month', Instant((2014, 2, 1)), 12))
        >>> period('month', 2014).offset(1, 'day')
        Period(('month', Instant((2014, 1, 2)), 12))
        >>> period('month', 2014).offset(1, 'month')
        Period(('month', Instant((2014, 2, 1)), 12))
        >>> period('month', 2014).offset(1, 'year')
        Period(('month', Instant((2015, 1, 1)), 12))

        >>> period('year', 2014).offset(1)
        Period(('year', Instant((2015, 1, 1)), 1))
        >>> period('year', 2014).offset(1, 'day')
        Period(('year', Instant((2014, 1, 2)), 1))
        >>> period('year', 2014).offset(1, 'month')
        Period(('year', Instant((2014, 2, 1)), 1))
        >>> period('year', 2014).offset(1, 'year')
        Period(('year', Instant((2015, 1, 1)), 1))

        >>> period('day', '2011-2-28').offset(1)
        Period(('day', Instant((2011, 3, 1)), 1))
        >>> period('month', '2011-2-28').offset(1)
        Period(('month', Instant((2011, 3, 28)), 1))
        >>> period('year', '2011-2-28').offset(1)
        Period(('year', Instant((2012, 2, 28)), 1))

        >>> period('day', '2011-3-1').offset(-1)
        Period(('day', Instant((2011, 2, 28)), 1))
        >>> period('month', '2011-3-1').offset(-1)
        Period(('month', Instant((2011, 2, 1)), 1))
        >>> period('year', '2011-3-1').offset(-1)
        Period(('year', Instant((2010, 3, 1)), 1))

        >>> period('day', '2014-1-30').offset(3)
        Period(('day', Instant((2014, 2, 2)), 1))
        >>> period('month', '2014-1-30').offset(3)
        Period(('month', Instant((2014, 4, 30)), 1))
        >>> period('year', '2014-1-30').offset(3)
        Period(('year', Instant((2017, 1, 30)), 1))

        >>> period('day', 2014).offset(-3)
        Period(('day', Instant((2013, 12, 29)), 365))
        >>> period('month', 2014).offset(-3)
        Period(('month', Instant((2013, 10, 1)), 12))
        >>> period('year', 2014).offset(-3)
        Period(('year', Instant((2011, 1, 1)), 1))

        >>> period('day', '2014-2-3').offset('first-of', 'month')
        Period(('day', Instant((2014, 2, 1)), 1))
        >>> period('day', '2014-2-3').offset('first-of', 'year')
        Period(('day', Instant((2014, 1, 1)), 1))

        >>> period('day', '2014-2-3', 4).offset('first-of', 'month')
        Period(('day', Instant((2014, 2, 1)), 4))
        >>> period('day', '2014-2-3', 4).offset('first-of', 'year')
        Period(('day', Instant((2014, 1, 1)), 4))

        >>> period('month', '2014-2-3').offset('first-of')
        Period(('month', Instant((2014, 2, 1)), 1))
        >>> period('month', '2014-2-3').offset('first-of', 'month')
        Period(('month', Instant((2014, 2, 1)), 1))
        >>> period('month', '2014-2-3').offset('first-of', 'year')
        Period(('month', Instant((2014, 1, 1)), 1))

        >>> period('month', '2014-2-3', 4).offset('first-of')
        Period(('month', Instant((2014, 2, 1)), 4))
        >>> period('month', '2014-2-3', 4).offset('first-of', 'month')
        Period(('month', Instant((2014, 2, 1)), 4))
        >>> period('month', '2014-2-3', 4).offset('first-of', 'year')
        Period(('month', Instant((2014, 1, 1)), 4))

        >>> period('year', 2014).offset('first-of')
        Period(('year', Instant((2014, 1, 1)), 1))
        >>> period('year', 2014).offset('first-of', 'month')
        Period(('year', Instant((2014, 1, 1)), 1))
        >>> period('year', 2014).offset('first-of', 'year')
        Period(('year', Instant((2014, 1, 1)), 1))

        >>> period('year', '2014-2-3').offset('first-of')
        Period(('year', Instant((2014, 1, 1)), 1))
        >>> period('year', '2014-2-3').offset('first-of', 'month')
        Period(('year', Instant((2014, 2, 1)), 1))
        >>> period('year', '2014-2-3').offset('first-of', 'year')
        Period(('year', Instant((2014, 1, 1)), 1))

        >>> period('day', '2014-2-3').offset('last-of', 'month')
        Period(('day', Instant((2014, 2, 28)), 1))
        >>> period('day', '2014-2-3').offset('last-of', 'year')
        Period(('day', Instant((2014, 12, 31)), 1))

        >>> period('day', '2014-2-3', 4).offset('last-of', 'month')
        Period(('day', Instant((2014, 2, 28)), 4))
        >>> period('day', '2014-2-3', 4).offset('last-of', 'year')
        Period(('day', Instant((2014, 12, 31)), 4))

        >>> period('month', '2014-2-3').offset('last-of')
        Period(('month', Instant((2014, 2, 28)), 1))
        >>> period('month', '2014-2-3').offset('last-of', 'month')
        Period(('month', Instant((2014, 2, 28)), 1))
        >>> period('month', '2014-2-3').offset('last-of', 'year')
        Period(('month', Instant((2014, 12, 31)), 1))

        >>> period('month', '2014-2-3', 4).offset('last-of')
        Period(('month', Instant((2014, 2, 28)), 4))
        >>> period('month', '2014-2-3', 4).offset('last-of', 'month')
        Period(('month', Instant((2014, 2, 28)), 4))
        >>> period('month', '2014-2-3', 4).offset('last-of', 'year')
        Period(('month', Instant((2014, 12, 31)), 4))

        >>> period('year', 2014).offset('last-of')
        Period(('year', Instant((2014, 12, 31)), 1))
        >>> period('year', 2014).offset('last-of', 'month')
        Period(('year', Instant((2014, 1, 31)), 1))
        >>> period('year', 2014).offset('last-of', 'year')
        Period(('year', Instant((2014, 12, 31)), 1))

        >>> period('year', '2014-2-3').offset('last-of')
        Period(('year', Instant((2014, 12, 31)), 1))
        >>> period('year', '2014-2-3').offset('last-of', 'month')
        Period(('year', Instant((2014, 2, 28)), 1))
        >>> period('year', '2014-2-3').offset('last-of', 'year')
        Period(('year', Instant((2014, 12, 31)), 1))
        """
        return self.__class__(
            (
                self[0],
                self[1].offset(offset, self[0] if unit is None else unit),
                self[2],
            )
        )

    def contains(self, other: Period) -> bool:
        """Return ``True`` if the period contains ``other``.

        For instance, ``period(2015)`` contains ``period(2015-01)``.
        """
        return self.start <= other.start and self.stop >= other.stop

    @property
    def size(self) -> int:
        """Return the size of the period.

        >>> period('month', '2012-2-29', 4).size
        4
        """
        return self[2]

    @property
    def size_in_months(self) -> int:
        """Return the size of the period in months.

        >>> period('month', '2012-2-29', 4).size_in_months
        4
        >>> period('year', '2012', 1).size_in_months
        12
        """
        if self[0] == config.MONTH:
            return self[2]
        if self[0] == config.YEAR:
            return self[2] * 12
        msg = f"Cannot calculate number of months in {self[0]}"
        raise ValueError(msg)

    @property
    def size_in_days(self) -> int:
        """Return the size of the period in days.

        >>> period('month', '2012-2-29', 4).size_in_days
        28
        >>> period('year', '2012', 1).size_in_days
        366
        """
        unit, _instant, length = self

        if unit == config.DAY:
            return length
        if unit in [config.MONTH, config.YEAR]:
            last_day = self.start.offset(length, unit).offset(-1, config.DAY)
            return (last_day.date - self.start.date).days + 1

        msg = f"Cannot calculate number of days in {unit}"
        raise ValueError(msg)

    @property
    def start(self) -> periods.Instant:
        """Return the first day of the period as an Instant instance.

        >>> period('month', '2012-2-29', 4).start
        Instant((2012, 2, 29))
        """
        return self[1]

    @property
    def stop(self) -> periods.Instant:
        """Return the last day of the period as an Instant instance.

        >>> period('year', 2014).stop
        Instant((2014, 12, 31))
        >>> period('month', 2014).stop
        Instant((2014, 12, 31))
        >>> period('day', 2014).stop
        Instant((2014, 12, 31))

        >>> period('year', '2012-2-29').stop
        Instant((2013, 2, 28))
        >>> period('month', '2012-2-29').stop
        Instant((2012, 3, 28))
        >>> period('day', '2012-2-29').stop
        Instant((2012, 2, 29))

        >>> period('year', '2012-2-29', 2).stop
        Instant((2014, 2, 28))
        >>> period('month', '2012-2-29', 2).stop
        Instant((2012, 4, 28))
        >>> period('day', '2012-2-29', 2).stop
        Instant((2012, 3, 1))
        """
        unit, start_instant, size = self
        year, month, day = start_instant
        if unit == config.ETERNITY:
            return periods.Instant((float("inf"), float("inf"), float("inf")))
        if unit == "day":
            if size > 1:
                # Use datetime arithmetic for efficient day calculation
                start_date = date(year, month, day)
                end_date = start_date + timedelta(days=size - 1)
                return periods.Instant((end_date.year, end_date.month, end_date.day))
        else:
            if unit == "month":
                month += size
                while month > _MONTHS_PER_YEAR:
                    year += 1
                    month -= _MONTHS_PER_YEAR
            else:
                _check_year_unit(unit)
                year += size
            day -= 1
            if day < 1:
                month -= 1
                if month == 0:
                    year -= 1
                    month = 12
                day += calendar.monthrange(year, month)[1]
            else:
                month_last_day = calendar.monthrange(year, month)[1]
                if day > month_last_day:
                    month += 1
                    if month == _MONTH_AFTER_DECEMBER:
                        year += 1
                        month = 1
                    day -= month_last_day
        return periods.Instant((year, month, day))

    @property
    def unit(self) -> str:
        """The period's unit: ``day``, ``month``, ``year`` or ``eternity``."""
        return self[0]

    # Reference periods

    @property
    def last_3_months(self) -> Period:
        """The three months before the month the period starts in."""
        return self.first_month.start.period("month", 3).offset(-3)

    @property
    def last_month(self) -> Period:
        """The month before the month the period starts in."""
        return self.first_month.offset(-1)

    @property
    def last_year(self) -> Period:
        """The calendar year before the year the period starts in."""
        return self.start.offset("first-of", "year").period("year").offset(-1)

    @property
    def n_2(self) -> Period:
        """The calendar year two years before the year the period starts in."""
        return self.start.offset("first-of", "year").period("year").offset(-2)

    @property
    def this_year(self) -> Period:
        """The calendar year the period starts in."""
        return self.start.offset("first-of", "year").period("year")

    @property
    def first_month(self) -> Period:
        """The month the period starts in."""
        return self.start.offset("first-of", "month").period("month")

    @property
    def first_day(self) -> Period:
        """The period's first day, as a period of one day."""
        return self.start.period("day")
