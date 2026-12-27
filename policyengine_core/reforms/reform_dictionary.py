"""Reading a reform dictionary into ``ParameterChange`` records.

A reform dictionary maps a parameter's path to ``{date key: value}``, or to one
value with no date. ``parameter_changes_from_dict`` is the one conversion of it:
``Reform.from_dict`` applies what it returns, and a country package or an
application can pass ``read_period_key`` to read some keys its own way.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from policyengine_core.parameters import ParameterChange, UpratingRule
from policyengine_core.parameters.growth import (
    FIRST_OF_JANUARY,
    Base,
    PreviousRoundedValue,
    PreviousValue,
)
from policyengine_core.parameters.parameter_change import ALL_TIME_START
from policyengine_core.periods import Instant
from policyengine_core.periods import instant as instant_
from policyengine_core.periods import period as period_

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

_UNDATED_VALUE_DATES = ("2000-01-01", "2099-12-31")
"""The first and last day of a value given with no date key."""

_NO_END = "onward"
"""What a range names in place of its last day when the value has no end date."""

_NO_END_FROM = Instant((2100, 12, 31))
"""A last day on or after this one also means the value has no end date."""

_KEY_DATE = re.compile(r"[0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?")

_FIRST_DAY = datetime.date.min.isoformat()
"""The calendar's first day, ``0001-01-01``."""


class ReformDictionaryError(ValueError):
    """A reform dictionary that can't be read, or one of its date keys."""


def _key_instant(date: str) -> Instant:
    """Return the instant that a date in a key names."""
    named = instant_(date) if _KEY_DATE.fullmatch(date) else None
    if named is None:
        message = f"'{date}' is not a valid instant"
        raise ValueError(message)
    return named


def _first_and_last_instant(key: str) -> tuple[Instant, Instant | None]:
    """Return the first and the last instant of a key other than ``ETERNITY``."""
    if "." in key:
        first, _, last = key.partition(".")
        return _key_instant(first), None if last == _NO_END else _key_instant(last)
    if ":" in key:
        _key_instant(key.split(":")[1])
        period = period_(key)
        if period.size <= 0:
            message = "the size of a period must be positive"
            raise ValueError(message)
        return period.start, period.stop
    return _key_instant(key), None


def _first_and_last_day(key: str) -> tuple[str, str | None]:
    """Return the days that ``read_period_key`` does, for a key that is text."""
    if key == "ETERNITY":
        return ALL_TIME_START, None
    first, last = _first_and_last_instant(key)
    # An instant's text checks that the calendar has the day.
    start = str(first)
    end = None if last is None or last >= _NO_END_FROM else str(last)
    if end is not None and end < start:
        message = "it ends before it starts"
        raise ValueError(message)
    return start, end


def read_period_key(key: object, path: str) -> tuple[str, str | None]:
    """Return the first and the last day that a date key of a reform names.

    Each day is written ``YYYY-MM-DD``, and the last one is ``None`` for a value
    with no end date.

    ================================  ==========================================
    Key                               Days
    ================================  ==========================================
    ``2026-01-01.2027-12-31``         From the first to the last
    ``2026-01-01.onward``             From the first, with no end date
    ``2026-01-01``                    From that day, with no end date
    ``2026-01`` or ``2026``           From its first day, with no end date
    ``year:2026:5``                   The five years 2026 to 2030
    ``ETERNITY``                      All time: ``0000-01-01``, with no end date
    ================================  ==========================================

    A key whose last day is on or after 2100-12-31 has no end date. Months and
    days have two digits.

    Args:
        key: The key. Any key that isn't text is read as its text, except
            ``None``: it stands for a value given with no key, which applies from
            2000-01-01 to 2099-12-31.
        path: The path of the parameter it is a key of, for the error.

    Raises:
        ReformDictionaryError: Core reads no such key.

    """
    if key is None:
        return _UNDATED_VALUE_DATES
    try:
        return _first_and_last_day(str(key))
    except (ValueError, OverflowError) as error:
        message = (
            f"Failed to read the key '{key}' of '{path}': {error}. Write the days as "
            "YYYY-MM-DD.YYYY-MM-DD, or as YYYY-MM-DD.onward for a value with no end "
            "date."
        )
        raise ReformDictionaryError(message) from error


def _require_dictionary(reform: object) -> None:
    """Raise ``ReformDictionaryError`` unless ``reform`` is a dictionary."""
    if not isinstance(reform, Mapping):
        message = (
            "A reform must be a dictionary of parameter paths and their values. "
            f"Got: {reform!r}."
        )
        raise ReformDictionaryError(message)


def _value_and_indexing(path: str, value: object) -> tuple[object, UpratingRule | None]:
    """Read a reform dictionary's value, which can state how it is indexed."""
    if not isinstance(value, Mapping) or "value" not in value:
        return value, None
    unknown_keys = [str(key) for key in value if key not in ("value", "indexing")]
    if unknown_keys:
        message = (
            f"A value of '{path}' takes only `value` and `indexing`, not "
            + ", ".join(f"`{key}`" for key in unknown_keys)
            + "."
        )
        raise ReformDictionaryError(message)
    if value.get("indexing") is None:
        return value["value"], None
    try:
        return value["value"], UpratingRule.from_dict(value["indexing"])
    except ValueError as error:
        message = f"Failed to read the `indexing` of a value of '{path}': {error}"
        raise ReformDictionaryError(message) from error


def in_date_order(changes: Iterable[ParameterChange]) -> list[ParameterChange]:
    """Order changes by their first day, and those that start together as given."""
    # No day is before the first, so all time and the first day tie.
    return sorted(changes, key=lambda change: max(change.start, _FIRST_DAY))


def parameter_changes_from_dict(
    reform: Mapping,
    *,
    read_period_key: Callable[[str | None, str], tuple[str, str | None]] = (
        read_period_key
    ),
    by_start: bool = True,
) -> list[ParameterChange]:
    """Return the changes a reform dictionary makes, in the order they apply.

    ``Reform.from_dict`` applies exactly these. Where two changes to a parameter
    cover the same day, the later one in the list applies. The paths aren't
    looked up in a parameter tree.

    Args:
        reform: Each parameter's path, with its values by date key or with one
            value. ``read_period_key`` lists the keys.
        read_period_key: Called with each key, as text, and its path. It returns
            the first and the last day, as core's own ``read_period_key`` does,
            and can call that one for the keys it doesn't read itself. The key is
            ``None`` for a value given with no key.
        by_start: Order each parameter's changes by their first day, and those
            that start together as they were given. ``False`` leaves all of them
            as they were given.

    Raises:
        ReformDictionaryError: ``reform`` isn't a dictionary, a path isn't text
            or a key can't be read.

    """
    _require_dictionary(reform)
    changes: list[ParameterChange] = []
    for path, given in reform.items():
        if isinstance(given, Mapping):
            values = [(str(key), value) for key, value in given.items()]
        else:
            values = [(None, given)]
        path_changes = []
        for key, dated_value in values:
            start, end = read_period_key(key, path)
            value, indexing = _value_and_indexing(path, dated_value)
            try:
                change = ParameterChange(
                    path, start, end, value=value, indexing=indexing
                )
            except ValueError as error:
                raise ReformDictionaryError(str(error)) from error
            path_changes.append(change)
        if by_start:
            path_changes = in_date_order(path_changes)
        changes += path_changes
    return changes


def _next_to(date: str, days: int) -> str | None:
    """Return the day ``days`` after ``date``, or ``None`` outside the calendar."""
    if date == ALL_TIME_START:
        return _FIRST_DAY if days > 0 else None
    try:
        day = datetime.date.fromisoformat(date) + datetime.timedelta(days=days)
    except OverflowError:
        return None
    return day.isoformat()


def _whole_base(change: ParameterChange, rule: UpratingRule) -> Base | None:
    """Return the amount and the years that an indexed change grows from.

    They are the ones that growth uses where ``rule`` leaves them out. A value that
    grows from its own rounded values has none.
    """
    year = int(change.start[:4])
    stated = rule.grow_from or Base()
    if isinstance(stated, PreviousRoundedValue):
        return None
    if isinstance(stated, PreviousValue):
        # It grows from the change's start, which is in the year whose value started
        # on that day or last did.
        month, day = rule.index.values_start or FIRST_OF_JANUARY
        year -= change.start[5:] < f"{month:02}-{day:02}"
        stated = Base()
    return Base(
        period=year if stated.period is None else stated.period,
        value=cast("float", change.value),
        first_year=stated.first_year or year + 1,
    )


def _part(
    change: ParameterChange, first_day: str, last_day: str | None
) -> ParameterChange:
    """Return the part of ``change`` from ``first_day`` to ``last_day``.

    An indexed value grows from the change's start unless its rule says otherwise. So
    the rule of a part that starts later states the amount and the years that the
    whole one grows from.
    """
    rule = change.indexing
    if rule is None or first_day == change.start:
        return replace(change, start=first_day, end=last_day)
    base = _whole_base(change, rule)
    if base is None:
        message = (
            f"The value that a reform gives {change.path} from {change.start} grows "
            "with `grow_from: previous_rounded_value`, so it can't resume on "
            f"{first_day}. Index it with `grow_from.base` instead."
        )
        raise ValueError(message)
    indexing = replace(rule, grow_from=base)
    return replace(change, start=first_day, end=last_day, indexing=indexing)


def _days_outside(
    first_day: str, last_day: str | None, later: ParameterChange
) -> list[tuple[str, str | None]]:
    """Return the first and last days of what ``later`` leaves of a range."""
    if (last_day is not None and last_day < later.start) or (
        later.end is not None and later.end < first_day
    ):
        return [(first_day, last_day)]
    ranges: list[tuple[str, str | None]] = []
    if first_day < later.start:
        day_before = _next_to(later.start, -1)
        if day_before is not None:
            ranges.append((first_day, day_before))
    if later.end is not None and (last_day is None or later.end < last_day):
        day_after = _next_to(later.end, 1)
        if day_after is not None:
            ranges.append((day_after, last_day))
    return ranges


def separate_overlapping_changes(
    changes: Iterable[ParameterChange],
) -> list[ParameterChange]:
    """Return one parameter's changes as ranges that don't overlap, by first day.

    They give the parameter the same values as ``changes`` do in their order,
    in which a later change replaces an earlier one on the days they share. So
    100 from 2026 and then 200 for 2028 become 100 for 2026 to 2027, 200 for
    2028 and 100 from 2029.

    A part of an indexed value that starts later than the whole one goes on
    growing as if nothing had come before it. Its ``indexing`` states the amount and
    the years it grows from, and its ``value`` is that amount, not the value on its
    first day.

    No date key states a range that starts on ``0000-01-01``, as the first part of a
    value for all time does. To write one, give ``0001-01-01`` as its first day: the
    values are the same.

    The values can differ in two cases:

    - A function calculates the parameter from the changes to it, and goes by the days
      on which they start. One that goes by the value in force on a day gives the same.
    - The parameter has only a reform's values. Core copies the value of the first
      change to earlier days, back to the system's ``first_parameter_instant``. Of
      changes that start together, that is the first one given, which may not be among
      the ranges.

    Raises:
        ValueError: The changes name more than one path, or a value that grows from
            its own rounded values would resume.

    """
    given_changes = list(changes)
    paths = dict.fromkeys(change.path for change in given_changes)
    if len(paths) > 1:
        message = (
            "Only one parameter's changes can be separated at a time. Got changes to: "
            f"{', '.join(paths)}."
        )
        raise ValueError(message)
    ranges: list[tuple[str, str | None, ParameterChange]] = []
    for later in given_changes:
        ranges = [
            (*days, change)
            for first_day, last_day, change in ranges
            for days in _days_outside(first_day, last_day, later)
        ]
        ranges.append((later.start, later.end, later))
    ranges.sort(key=lambda dated_range: dated_range[0])
    return [
        _part(change, first_day, last_day) for first_day, last_day, change in ranges
    ]
