"""Whose a parameter's dated values are, once code has edited them directly.

Code can set a dated value in place or assign ``Parameter.values_list``, instead
of calling ``Parameter.update``. Comparing the list with what core last wrote
there, date by date, shows what was edited:

- A value of the law's that was set in place is the law's, and so is a new dated
  value. What is worked out from the law's values is then worked out again.
- A value that was calculated or copied to its date becomes a reform's change
  once it is set in place, and so does a new value in place of a reform's, or on
  a day that one of the reform's changes covers. The change lasts from its date
  to the next dated value.
- A list that lacks a date the parameter had replaces everything it held. Where a
  reform assigned it, every value in it is a change of the reform's, from its date
  to the next one. Growth and interpolation then don't replace any of them.

The law's values can have other dates than the list, which a build step that
runs again may have changed. Each of them belongs to the last date in the list
that isn't later: it goes when that date does, or gets a new value.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from itertools import pairwise
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

from policyengine_core.parameters._dated_values import day_before, is_stated
from policyengine_core.parameters.parameter_change import ParameterChange
from policyengine_core.parameters.value_sources import ValueSource

if TYPE_CHECKING:
    from collections.abc import Iterable

    from policyengine_core.parameters._dated_values import DatedValues, ValueRecord
    from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant

    LawValues = dict[str, ParameterAtInstant]

_Item = TypeVar("_Item")


class _Written(NamedTuple):
    """What core last wrote on one date."""

    value: Any
    source: ValueSource


def changes_in_a_list(
    parameter_name: str, values: DatedValues
) -> tuple[ParameterChange, ...]:
    """Return each dated value as a change that applies until the next one."""
    by_date = _first_of_each_date((value.instant_str, value.value) for value in values)
    next_date = dict(pairwise(sorted(by_date)))
    return tuple(
        ParameterChange(
            parameter_name, date, day_before(next_date.get(date)), value=by_date[date]
        )
        for date in sorted(by_date)
    )


def as_the_laws(values: DatedValues) -> DatedValues:
    """Return copies of the dated values that count as stated by the law."""
    copies = [value.clone() for value in values]
    for value in copies:
        value.source = ValueSource.LAW
    return copies


def law_and_changes(
    parameter_name: str, values: DatedValues, record: ValueRecord, *, by_reform: bool
) -> tuple[DatedValues, tuple[ParameterChange, ...]]:
    """Return the law's dated values and the reform's changes after an edit.

    A dated value that has become the reform's is marked as its. A list that a
    reform put in place of the law's is returned as both: growth, and the copy to
    earlier dates, start from it.

    :param parameter_name: The parameter's name.
    :param values: Its dated values now, newest first.
    :param record: What core last wrote there, and what that was made from.
    :param by_reform: Whether a reform made the edit.
    """
    now = _first_of_each_date((value.instant_str, value) for value in values)
    written = _first_of_each_date(
        (date, _Written(value, source)) for date, value, source in record.written
    )
    law = _first_of_each_date(
        (value.instant_str, value) for value in record.without_reform
    )
    is_replaced = not written.keys() <= now.keys()
    if is_replaced and by_reform:
        law_values = as_the_laws(values)
        for value in values:
            value.source = ValueSource.REFORM
        return law_values, changes_in_a_list(parameter_name, values)
    changes = [] if is_replaced else list(record.changes)
    new_law: LawValues = {}
    gone: set[str] = set()
    next_date = dict(pairwise(sorted(now)))
    for date, law_dates in _law_dates_of(now.keys() | written.keys(), law).items():
        value = now.get(date)
        if value is None:
            gone.update(law_dates)
            continue
        before = written.get(date)
        if not (
            _is_edited(value, before)
            or (is_replaced and value.source is ValueSource.REFORM)
        ):
            continue
        source_before = None if is_replaced or before is None else before.source
        # The law's values don't show on a day that a reform's change covers.
        if _covers(changes, date) or _is_change(value, source_before, law.get(date)):
            if before is not None and law.get(date) is value:
                # The law's list shares the object that was set in place.
                new_law[date] = _with_value(value, before)
            last_day = day_before(next_date.get(date))
            changes.append(
                ParameterChange(parameter_name, date, last_day, value=value.value)
            )
            value.source = ValueSource.REFORM
        else:
            # What was worked out from a law value follows its new value.
            gone.update(law_dates if is_replaced else set(law_dates) - {date})
            new_law[date] = _with_value_of(law.get(date), value)
    if gone:
        new_law.update(_values_without_a_law_value(now, written, law, gone))
    law = {date: value for date, value in law.items() if date not in gone} | new_law
    return [law[date] for date in sorted(law, reverse=True)], tuple(changes)


def _first_of_each_date(items: Iterable[tuple[str, _Item]]) -> dict[str, _Item]:
    """Return the first item of each date, which is the one a parameter reads."""
    first: dict[str, _Item] = {}
    for date, item in items:
        first.setdefault(date, item)
    return first


def _law_dates_of(dates: Iterable[str], law: Iterable[str]) -> dict[str, list[str]]:
    """Return each date, oldest first, with the law's dates that belong to it.

    A law date belongs to the last date that isn't later, or to the first date.
    """
    ordered = sorted(dates)
    law_dates: dict[str, list[str]] = {date: [] for date in ordered}
    for law_date in law if ordered else ():
        position = max(bisect_right(ordered, law_date) - 1, 0)
        law_dates[ordered[position]].append(law_date)
    return law_dates


def _is_edited(value: ParameterAtInstant, before: _Written | None) -> bool:
    """Whether a dated value is new, or isn't what core wrote on its date."""
    return (
        before is None
        or value.source is not before.source
        or not (value.value is before.value or value.value == before.value)
    )


def _is_change(
    value: ParameterAtInstant,
    source_before: ValueSource | None,
    law_value: ParameterAtInstant | None,
) -> bool:
    """Whether an edited value is the reform's, by what its date held before."""
    if value.source is ValueSource.REFORM:
        return True
    if is_stated(value):
        return source_before is ValueSource.REFORM
    if law_value is None:
        return source_before is not None
    return not is_stated(law_value)


def _covers(changes: Iterable[ParameterChange], date: str) -> bool:
    """Whether one of a reform's changes applies on ``date``."""
    return any(
        change.start <= date and (change.end is None or date <= change.end)
        for change in changes
    )


def _with_value(
    value: ParameterAtInstant, holder: ParameterAtInstant | _Written
) -> ParameterAtInstant:
    """Return a copy of ``value`` with the value that ``holder`` has."""
    copied = value.clone()
    copied.value = holder.value
    return copied


def _with_value_of(
    law_value: ParameterAtInstant | None, value: ParameterAtInstant
) -> ParameterAtInstant:
    """Return the law's dated value once it holds what ``value`` does."""
    if law_value is None or is_stated(value):
        return value
    # A build step calculated ``value`` from the law's.
    return _with_value(law_value, value)


def _values_without_a_law_value(
    now: LawValues, written: dict[str, _Written], law: LawValues, gone: set[str]
) -> LawValues:
    """Return the unedited dated values that came from a law value that is gone.

    Nothing else gives them now, so the law's list takes them as they are. Each
    counts as stated or as worked out like the law value it came from.
    """
    law_dates = sorted(law)
    written_dates = sorted(written)
    following = dict(pairwise(written_dates))
    left: LawValues = {}
    for date, value in now.items():
        if (
            date in law
            or value.source is ValueSource.REFORM
            or _is_edited(value, written.get(date))
        ):
            continue
        end = following.get(date)
        position = len(law_dates) if end is None else bisect_left(law_dates, end)
        came_from = law_dates[position - 1] if position else None
        if came_from in gone:
            left[date] = value.clone()
            left[date].source = law[came_from].source
    return left
