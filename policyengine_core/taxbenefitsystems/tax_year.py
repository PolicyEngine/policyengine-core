"""A country's tax year, and the build step that gives each parameter its value for it.

A country whose tax year doesn't start on 1 January declares it with
``TaxBenefitSystem.tax_year``. The build step ``convert_to_tax_year`` then writes,
on 1 January of each year, the value that stands for the tax year with that number,
so a formula that reads a parameter for a year reads that tax year's value. The step
runs again after a reform's changes, which apply to the values from before it: a
reform given to the system when it is built, or applied to the built system if the
system declares ``recalculates_after_reforms``.

Three keys of a parameter's metadata change what the step writes for it:

- ``fiscal_year_blend: true``: the average of its values over the tax year's days,
  each weighted by the number of days it applies. Where a value in the tax year is
  missing or isn't a number, the value on the reading day.
- ``preserve_calendar_dates: true``: nothing. Its values keep their own dates.
- ``also_read_on: "MM-DD"``: also the value in force on that day of each year, from
  that day to the end of the year, where it differs from the year's value, the
  average for a blend.
"""

from __future__ import annotations

import datetime
import itertools
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from policyengine_core.parameters import _reform_record
from policyengine_core.parameters.operations._parameter_paths import (
    parameters_by_path,
)
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.parameters.value_sources import ValueSource
from policyengine_core.periods import DAY, Instant, Period

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from policyengine_core.parameters import Parameter, ParameterNode
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )

MonthDay = tuple[int, int]
"""A month and a day of it, such as ``(4, 6)`` for 6 April."""

_LAST_YEAR = datetime.MAXYEAR
"""The last year a date can be in."""

_AVERAGE_ROUNDING = 1e-12
"""The relative difference below which two averages count as the same value."""

_PAIR = 2
"""The length of a month and a day, or of a first and a last year."""

_MONTH_AND_DAY = re.compile(r"(\d\d)-(\d\d)")
"""How ``also_read_on`` writes a day of the year."""


@dataclass(frozen=True)
class TaxYear:
    """When a country's tax year starts, and which of its days stands for all of it.

    ``TaxYear(starts=(4, 6), read_on=(4, 30))`` is a tax year from 6 April to 5
    April. A system that declares it with ``TaxBenefitSystem.tax_year`` gives each
    parameter, on 1 January of 2026, the value in force on 30 April 2026. A formula
    that reads the parameter for 2026, or for any day of 2026, then reads it. A
    reform is converted too: one given to the system when it is built, and one
    applied to the built system if the system declares
    ``recalculates_after_reforms``.

    Attributes:
        starts: The month and day the tax year starts on.
        read_on: The month and day whose value stands for the tax year: the first
            such day on or after the tax year's first day.
        named_after: Which calendar year gives a tax year its number: ``"start"``,
            the year it starts in, or ``"end"``, the year it ends in. Tax year 2026
            above runs from 6 April 2026 to 5 April 2027; named after its end, it
            would run from 6 April 2025 to 5 April 2026.
        folders: The paths of the folders whose parameters follow the tax year,
            such as ``("gov",)``. ``None``, the default, is every parameter. A folder
            that holds no parameter raises ``ValueError`` when the system is built.
        years: The first and the last year that always get a value of their own,
            whether or not the value changes in them, such as ``(2015, 2041)``. The
            years that a dated value affects are added, from the first year on, and
            the values before the first year stay as they are. ``None``, the
            default, writes only the years that a dated value affects.

    """

    starts: MonthDay
    read_on: MonthDay
    named_after: Literal["start", "end"] = "start"
    folders: tuple[str, ...] | None = None
    years: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        """Refuse a declaration that doesn't name a tax year, with ``ValueError``."""
        _check_month_day(self.starts, "starts")
        _check_month_day(self.read_on, "read_on")
        if self.named_after not in ("start", "end"):
            message = (
                f"TaxYear's named_after is 'start' or 'end', not {self.named_after!r}."
            )
            raise ValueError(message)
        if self.named_after == "end" and self.starts == (1, 1):
            message = (
                "TaxYear's named_after can't be 'end' when the tax year starts on 1 "
                "January, since it then ends in the year it starts in."
            )
            raise ValueError(message)
        if self.folders is not None and (
            not isinstance(self.folders, tuple)
            or not self.folders
            or not all(isinstance(folder, str) and folder for folder in self.folders)
        ):
            message = (
                "TaxYear's folders is a tuple of one or more folders' paths, such as "
                f"('gov',), not {self.folders!r}."
            )
            raise ValueError(message)
        if self.years is not None and not (
            _is_range_of_years(self.years)
            and _days_of(self, self.years[0]) is not None
            and _days_of(self, self.years[1]) is not None
        ):
            message = (
                "TaxYear's years is a tuple of the first and the last year, whose tax "
                "years are in the years 1 to 9999, such as (2015, 2041), not "
                f"{self.years!r}."
            )
            raise ValueError(message)

    def period(self, year: int) -> Period:
        """Return the days of tax year ``year``.

        Raises ``ValueError`` for a tax year with a day before 1 January of year 1
        or after 31 December 9999.
        """
        days = _days_of(self, year)
        if days is None:
            message = f"Tax year {year} has a day outside the years 1 to 9999."
            raise ValueError(message)
        first_day = datetime.date.fromordinal(days[0])
        start = Instant((first_day.year, first_day.month, first_day.day))
        return Period((DAY, start, days[1] - days[0]))

    def value_for(self, parameter: Parameter, year: int) -> object:
        """Return the value that stands for tax year ``year``.

        That is the average over the tax year's days for a parameter marked
        ``fiscal_year_blend``, and otherwise the value on its reading day. It is
        worked out from ``Parameter.values_before_steps``, the values from before the
        build steps that run again after changes. So it is the value that the step
        ``convert_to_tax_year`` writes on 1 January of ``year``, unless a country's
        step that runs again comes before that step and changes the parameter. The
        parameter's ``preserve_calendar_dates`` mark and this tax year's ``folders``
        aren't read. Raises ``ValueError`` for a tax year that needs a day outside
        the years 1 to 9999.
        """
        blend = bool((parameter.metadata or {}).get("fiscal_year_blend", False))
        _check_years(self, parameter.name, [year], blend=blend)
        return _year_value(self, parameter.values_before_steps, year, blend=blend)


# ----- The build step ----- #


def convert_parameters(
    system: TaxBenefitSystem, changed_paths: list[str] | None
) -> None:
    """Give each parameter of ``system`` its value for each tax year.

    This is the build step ``convert_to_tax_year``, which runs only for a system
    that declares ``tax_year``. ``changed_paths`` are the paths of the parameters
    whose values a reform changed, or ``None`` when the system is built, which
    converts every parameter. Each parameter's values are worked out before any is
    written, so a parameter that raises ``ValueError`` leaves all of them as they
    were: one whose tax years need a day after 9999-12-31, or whose
    ``also_read_on`` isn't a day of the year.
    """
    tax_year = system.tax_year
    if tax_year is None:
        return
    parameters = parameters_by_path(cast("ParameterNode", system.parameters))
    if changed_paths is None:
        _check_folders(tax_year, parameters)
    else:
        parameters = {
            path: parameters[path] for path in changed_paths if path in parameters
        }
    planned = []
    for path, parameter in parameters.items():
        if not _follows_tax_year(tax_year, path):
            continue
        values = _converted_values(
            tax_year, path, parameter, _reform_record.held_values(parameter)
        )
        if values is not None:
            planned.append((parameter, values))
    for parameter, values in planned:
        _reform_record.set_values(parameter, values)


def _check_folders(tax_year: TaxYear, parameters: Mapping[str, Parameter]) -> None:
    """Refuse a folder of the tax year that holds no parameter, as a misspelt one."""
    for folder in tax_year.folders or ():
        if not any(_in_folder(path, folder) for path in parameters):
            message = (
                f"TaxYear's folders has {folder!r}, which holds no parameter when "
                "the step convert_to_tax_year runs."
            )
            raise ValueError(message)


def _in_folder(path: str, folder: str) -> bool:
    return path == folder or path.startswith((f"{folder}.", f"{folder}["))


def _follows_tax_year(tax_year: TaxYear, path: str) -> bool:
    """Whether the parameter at ``path`` is in one of the tax year's folders."""
    if tax_year.folders is None:
        return True
    return any(_in_folder(path, folder) for folder in tax_year.folders)


def _converted_values(
    tax_year: TaxYear,
    path: str,
    parameter: Parameter,
    values: list[ParameterAtInstant],
) -> list[ParameterAtInstant] | None:
    """Return the dated values that give the parameter its tax years' values.

    ``values`` are its dated values, newest first, which stay as they are. The
    result keeps those before the first year it writes. ``None`` means the values
    stay: the parameter is marked ``preserve_calendar_dates``, or it has no year
    to write.
    """
    metadata = parameter.metadata or {}
    if metadata.get("preserve_calendar_dates", False):
        return None
    blend = bool(metadata.get("fiscal_year_blend", False))
    second_day = _second_reading_day(metadata, path)
    written = _written_values(
        tax_year, path, values, blend=blend, second_day=second_day
    )
    if not written:
        return None
    first_date = written[0][0]
    kept = [
        dated_value for dated_value in values if dated_value.instant_str < first_date
    ]
    return [
        _calculated_value(parameter.name, date, value)
        for date, value in reversed(written)
    ] + kept


def _written_values(
    tax_year: TaxYear,
    path: str,
    values: list[ParameterAtInstant],
    *,
    blend: bool,
    second_day: MonthDay | None,
) -> list[tuple[str, object]]:
    """Return the dates and the values to write, oldest first.

    Each year that the values affect gets its value on 1 January, and its second
    reading day's value on that day where it differs. The next year is then
    written too, where its value differs from that day's, so the second day's
    value holds only to the end of its year. No year after the last that the
    values affect is added: from then on, every year has the last value.
    """
    to_write = _years_to_write(tax_year, values, blend=blend, second_day=second_day)
    if not to_write:
        return []
    _check_years(tax_year, path, to_write, blend=blend)
    last_year = to_write[-1]
    written: list[tuple[str, object]] = []
    index = 0
    while index < len(to_write):
        year = to_write[index]
        value = _year_value(tax_year, values, year, blend=blend)
        written.append((f"{year:04d}-01-01", value))
        if second_day is not None:
            second_date = _date(year, second_day).isoformat()
            second_value = _value_on(values, second_date)
            if second_value != value:
                written.append((second_date, second_value))
                if year + 1 < last_year and to_write[index + 1] != year + 1:
                    next_value = _year_value(tax_year, values, year + 1, blend=blend)
                    if not _about_the_same(next_value, second_value, blend=blend):
                        to_write.insert(index + 1, year + 1)
        index += 1
    return written


def _about_the_same(first: object, second: object, *, blend: bool) -> bool:
    """Whether two values are equal, for a blend within an average's rounding.

    NaN counts as equal to NaN.
    """
    if _is_number(first) and _is_number(second):
        first_number, second_number = cast("float", first), cast("float", second)
        if math.isnan(first_number) or math.isnan(second_number):
            return math.isnan(first_number) and math.isnan(second_number)
        if blend:
            return math.isclose(first_number, second_number, rel_tol=_AVERAGE_ROUNDING)
    return first == second


def _calculated_value(name: str, date: str, value: object) -> ParameterAtInstant:
    dated_value = ParameterAtInstant(
        f"{name}[{date}]" if name else date, date, data={"value": value}
    )
    dated_value.source = ValueSource.CALCULATED
    return dated_value


# ----- The years to write ----- #


def _years_to_write(
    tax_year: TaxYear,
    values: Iterable[ParameterAtInstant],
    *,
    blend: bool,
    second_day: MonthDay | None,
) -> list[int]:
    """Return the years whose values the dated values can affect, in order.

    A value's date affects the first tax year read on or after it, or, for a blend,
    the tax year it is in and the next one, whose value it is until another comes.
    It also affects the first year whose second reading day is on or after it. A
    value dated in year 0 affects none, and no year before the first of the tax
    year's ``years`` is returned.
    """
    years: set[int] = set()
    if tax_year.years is None:
        first_year = 1
    else:
        first_year, last_year = tax_year.years
        years.update(range(first_year, last_year + 1))
    for dated_value in values:
        year, month_day = _year_and_day(dated_value.instant_str)
        if year < 1:
            continue
        if blend:
            containing = _tax_year_containing(tax_year, year, month_day)
            years.update((containing, containing + 1))
        else:
            years.add(_tax_year_read_from(tax_year, year, month_day))
        if second_day is not None:
            years.add(year if month_day <= second_day else year + 1)
    return sorted(year for year in years if year >= first_year)


def _check_years(
    tax_year: TaxYear, path: str, years: list[int], *, blend: bool
) -> None:
    """Refuse tax years whose values need a day outside the years 1 to 9999."""
    for year in (min(years), max(years)):
        if blend:
            needed = (_days_of(tax_year, year),)
        else:
            needed = (_reading_day(tax_year, year),)
        if not 1 <= year <= _LAST_YEAR or None in needed:
            message = (
                f"Parameter '{path}' can't be given its value for tax year {year}, "
                "since that needs a day outside the years 1 to 9999, the last of "
                "which ends on 9999-12-31."
            )
            raise ValueError(message)


# ----- A tax year's days ----- #


def _check_month_day(month_day: object, name: str) -> None:
    if not (
        _is_pair_of_whole_numbers(month_day)
        and _day_of_every_year(cast("MonthDay", month_day))
    ):
        message = (
            f"TaxYear's {name} is a tuple of a month and a day that every year has, "
            f"such as (4, 6) for 6 April, not {month_day!r}."
        )
        raise ValueError(message)


def _is_pair_of_whole_numbers(value: object) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == _PAIR
        and all(isinstance(part, int) and not isinstance(part, bool) for part in value)
    )


def _is_range_of_years(years: object) -> bool:
    if not _is_pair_of_whole_numbers(years):
        return False
    first, last = cast("tuple[int, int]", years)
    return 1 <= first <= last <= _LAST_YEAR


def _day_of_every_year(month_day: MonthDay) -> bool:
    """Whether a year that isn't a leap year has the day."""
    try:
        datetime.date(2001, *month_day)
    except ValueError:
        return False
    return True


def _start_year(tax_year: TaxYear, year: int) -> int:
    """Return the calendar year that tax year ``year`` starts in."""
    return year if tax_year.named_after == "start" else year - 1


def _date(year: int, month_day: MonthDay) -> datetime.date:
    return datetime.date(year, *month_day)


def _date_or_none(year: int, month_day: MonthDay) -> datetime.date | None:
    """Return the day, or ``None`` when it is outside the years 1 to 9999."""
    return _date(year, month_day) if 1 <= year <= _LAST_YEAR else None


def _first_day(tax_year: TaxYear, year: int) -> datetime.date | None:
    return _date_or_none(_start_year(tax_year, year), tax_year.starts)


def _days_of(tax_year: TaxYear, year: int) -> tuple[int, int] | None:
    """Return the ordinals of the tax year's first day and of the day after its last.

    ``None`` when a day of the tax year is outside the years 1 to 9999. A tax year
    that starts on 1 January can end on 31 December 9999.
    """
    first_day = _first_day(tax_year, year)
    if first_day is None:
        return None
    next_first_day = _first_day(tax_year, year + 1)
    if next_first_day is not None:
        return first_day.toordinal(), next_first_day.toordinal()
    if tax_year.starts == (1, 1) and _start_year(tax_year, year) == _LAST_YEAR:
        return first_day.toordinal(), datetime.date.max.toordinal() + 1
    return None


def _reading_day(tax_year: TaxYear, year: int) -> datetime.date | None:
    """Return the first ``read_on`` day on or after the tax year's first day."""
    start_year = _start_year(tax_year, year)
    in_start_year = tax_year.read_on >= tax_year.starts
    return _date_or_none(
        start_year if in_start_year else start_year + 1, tax_year.read_on
    )


def _tax_year_containing(tax_year: TaxYear, year: int, month_day: MonthDay) -> int:
    """Return the tax year that the day of calendar year ``year`` is in."""
    start_year = year if month_day >= tax_year.starts else year - 1
    return start_year if tax_year.named_after == "start" else start_year + 1


def _tax_year_read_from(tax_year: TaxYear, year: int, month_day: MonthDay) -> int:
    """Return the first tax year whose reading day is the day or a later one."""
    reading_year = year if month_day <= tax_year.read_on else year + 1
    # The reading day of tax year N is in calendar year N, or the year after or
    # before it.
    start_year = (
        reading_year if tax_year.read_on >= tax_year.starts else reading_year - 1
    )
    return start_year if tax_year.named_after == "start" else start_year + 1


def _year_and_day(date: str) -> tuple[int, MonthDay]:
    return int(date[:4]), (int(date[5:7]), int(date[8:10]))


def _second_reading_day(metadata: Mapping[str, object], path: str) -> MonthDay | None:
    """Return the day of ``also_read_on``, or ``None`` when there is none."""
    text = metadata.get("also_read_on")
    if text is None:
        return None
    month_day = None
    written = _MONTH_AND_DAY.fullmatch(text) if isinstance(text, str) else None
    if written is not None:
        month_day = (int(written[1]), int(written[2]))
    if month_day is None or not _day_of_every_year(month_day) or month_day == (1, 1):
        message = (
            f"Parameter '{path}' has also_read_on: {text!r}. It is a day of the year "
            "after 1 January, written as MM-DD, such as '10-06' for 6 October."
        )
        raise ValueError(message)
    return month_day


# ----- The value of a tax year ----- #


def _year_value(
    tax_year: TaxYear, values: list[ParameterAtInstant], year: int, *, blend: bool
) -> object:
    """Return the value that stands for tax year ``year``, from dated values."""
    if blend:
        average = _average(values, *cast("tuple[int, int]", _days_of(tax_year, year)))
        if average is not None:
            return average
    reading_day = cast("datetime.date", _reading_day(tax_year, year))
    return _value_on(values, reading_day.isoformat())


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _value_on(values: Iterable[ParameterAtInstant], date: str) -> object:
    """Return the value in force on ``date``, as ``Parameter`` reads it."""
    for dated_value in values:
        if dated_value.instant_str <= date:
            return dated_value.value
    return None


def _average(values: list[ParameterAtInstant], start: int, end: int) -> float | None:
    """Return the average from day ``start`` to the day before ``end``, by day.

    The days are ordinals, as ``datetime.date.toordinal`` gives them. ``None``
    where a value on one of those days is missing or isn't a number, and where a
    date in the values can't be read. A value dated in year 0 can be in force on
    those days, but changes nothing within them.
    """
    changes = []
    for dated_value in values:
        if dated_value.instant_str.startswith("0000"):
            continue
        try:
            day = datetime.date.fromisoformat(dated_value.instant_str).toordinal()
        except ValueError:
            return None
        if start < day < end:
            changes.append(day)
    boundaries = [start, *sorted(changes), end]
    total = 0.0
    for segment_start, segment_end in itertools.pairwise(boundaries):
        segment_day = datetime.date.fromordinal(segment_start).isoformat()
        value = _value_on(values, segment_day)
        if not _is_number(value):
            return None
        total += value * (segment_end - segment_start)
    return total / (end - start)
