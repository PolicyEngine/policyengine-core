"""A parameter's dated values, with and without the changes a reform makes to them.

A list of dated values runs from the newest to the oldest, and each value
applies from its date until the next one's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from policyengine_core.parameters.helpers import _compose_name
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.parameters.parameter_change import ParameterChange
from policyengine_core.parameters.value_sources import ValueSource
from policyengine_core.periods.helpers import _instant_from_string

if TYPE_CHECKING:
    from collections.abc import Iterable

DatedValues = list[ParameterAtInstant]


def _dated_value(
    parameter_name: str, date: str, value: object, source: ValueSource
) -> ParameterAtInstant:
    name = _compose_name(parameter_name, item_name=date) or date
    dated_value = ParameterAtInstant(name, date, data={"value": value})
    if source is not ValueSource.LAW:
        dated_value.source = source
    return dated_value


@dataclass(slots=True)
class NewValue:
    """One value to write into a parameter's dated values.

    Attributes:
        parameter_name: The parameter's name.
        start: The first day the value applies.
        day_after: The first day it no longer applies, or ``None`` for a value
            with no end date.
        value: The value.
        source: Whose value it is.
        keeps_later_values: Whether what starts from ``day_after`` on stays.

    """

    parameter_name: str
    start: str
    day_after: str | None
    value: Any
    source: ValueSource
    keeps_later_values: bool = True

    def as_changes(self) -> tuple[ParameterChange, ...]:
        """Return the change to record, or none for a period of no days."""
        if self.day_after is None:
            last_day = None
        else:
            last_day = str(_instant_from_string(self.day_after).offset(-1, "day"))
            if last_day < self.start:
                return ()
        return (
            ParameterChange(
                self.parameter_name, self.start, last_day, value=self.value
            ),
        )


def values_after(values: DatedValues, new: NewValue) -> DatedValues:
    """Return the dated values once ``new`` applies from its start to its end.

    From ``new.day_after`` the value that applied there before applies again: a
    new dated value repeats it, unless one starts on that day already. When
    ``new`` doesn't keep the later values, they go and nothing is repeated.
    """
    changed: DatedValues = []
    position = 0
    if new.day_after is not None and new.keeps_later_values:
        while position < len(values) and values[position].instant_str >= new.day_after:
            changed.append(values[position])
            position += 1
        if not changed or changed[-1].instant_str != new.day_after:
            in_effect = values[position] if position < len(values) else None
            changed.append(
                _dated_value(
                    new.parameter_name,
                    new.day_after,
                    None if in_effect is None else in_effect.value,
                    # The law's own value again, unless a reform's applies there.
                    ValueSource.LAW
                    if new.source is ValueSource.LAW or in_effect is None
                    else in_effect.source,
                )
            )
    changed.append(_dated_value(new.parameter_name, new.start, new.value, new.source))
    changed.extend(earlier for earlier in values if earlier.instant_str < new.start)
    return changed


def day_after_end(change: ParameterChange) -> str | None:
    """Return the first day after a change, or ``None`` when it has no end date."""
    if change.end is None:
        return None
    return str(_instant_from_string(change.end).offset(1, "day"))


def values_after_reform(
    values: DatedValues, changes: Iterable[ParameterChange], *, parameter_name: str
) -> DatedValues:
    """Return the values once a reform's changes apply to them, in order.

    Where two changes cover the same day, the later one in ``changes`` applies.
    """
    for change in changes:
        new_value = NewValue(
            parameter_name=parameter_name,
            start=change.start,
            day_after=day_after_end(change),
            value=change.value,
            source=ValueSource.REFORM,
        )
        values = values_after(values, new_value)
    return values


def dates_and_values(values: DatedValues) -> tuple[tuple[str, Any], ...]:
    """Return each dated value's date and value."""
    return tuple((value.instant_str, value.value) for value in values)


def same_values(first: DatedValues, second: DatedValues) -> bool:
    """Whether two lists have the same dates and values."""
    if first is second:
        return True
    return len(first) == len(second) and all(
        one.instant_str == other.instant_str
        # A clone shares the value itself, so most need no comparison.
        and (one.value is other.value or one.value == other.value)
        for one, other in zip(first, second, strict=True)
    )


def is_calculated(value: ParameterAtInstant) -> bool:
    """Whether a dated value was worked out from other values."""
    return value.source is ValueSource.CALCULATED


def is_stated(value: ParameterAtInstant) -> bool:
    """Whether a dated value was neither worked out nor copied to its date."""
    return value.source not in (ValueSource.CALCULATED, ValueSource.BACKDATED)


def without_copied_values(values: DatedValues) -> DatedValues:
    """Return the dated values without those copied to an earlier date."""
    return [value for value in values if value.source is not ValueSource.BACKDATED]


def ends_with_copied_value(values: DatedValues) -> bool:
    """Whether the earliest dated value was copied to its date."""
    return bool(values) and values[-1].source is ValueSource.BACKDATED


class KeptValues:
    """A list of dated values, which gives them as they were when it was made.

    The dated values stay the same objects, unless something has changed one in
    place since. :meth:`as_they_were` gives a new one instead of it.
    """

    __slots__ = ("_details", "_values")

    def __init__(self, values: DatedValues) -> None:
        """Keep the values as they are now."""
        self._values = list(values)
        self._details = [self._details_of(value) for value in values]

    @staticmethod
    def _details_of(value: ParameterAtInstant) -> tuple[str, Any, ValueSource]:
        return value.instant_str, value.value, value.source

    def as_they_were(self) -> DatedValues:
        """Return the dated values, none of which shows a later change in place."""
        return [
            self._as_it_was(value, details)
            for value, details in zip(self._values, self._details, strict=True)
        ]

    @staticmethod
    def _as_it_was(
        value: ParameterAtInstant, details: tuple[str, Any, ValueSource]
    ) -> ParameterAtInstant:
        date, kept_value, source = details
        if (
            value.value is kept_value
            and value.instant_str == date
            and value.source is source
        ):
            return value
        earlier = value.clone()
        earlier.instant_str = date
        earlier.value = kept_value
        earlier.source = source
        return earlier


@dataclass(frozen=True)
class ReformedValues:
    """What a parameter keeps once a reform has changed it.

    Attributes:
        without_reform: The dated values with none of the reform's changes, from
            before the build steps that run again after changes, if there are any.
            Never changed in place.
        changes: The reform's changes, in the order they were applied.
        written: The dates and values core last wrote to the parameter's
            ``values_list``, which show when other code has changed that list.

    """

    without_reform: DatedValues
    changes: tuple[ParameterChange, ...]
    written: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class RecordedValues:
    """What a parameter held before a country's step ran, with or without a reform.

    Attributes:
        values: Its dated values.
        changes: The changes a reform had made.
        without_reform: Its dated values without those changes, if there are any.
        before_steps: Its values from before the steps that run again after
            changes, if one of them had changed it already.

    """

    values: KeptValues
    changes: tuple[ParameterChange, ...]
    without_reform: KeptValues | None
    before_steps: KeptValues | None
