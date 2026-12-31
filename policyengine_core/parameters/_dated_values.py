"""A parameter's dated values, with and without the changes a reform makes to them.

A list of dated values runs from the newest to the oldest, and each value
applies from its date until the next one's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, cast

from policyengine_core.parameters.helpers import _compose_name
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.parameters.parameter_change import (
    ParameterChange,
    indexed_values_of,
)
from policyengine_core.parameters.value_sources import ValueSource
from policyengine_core.periods.helpers import _instant_from_string

if TYPE_CHECKING:
    from collections.abc import Iterable

DatedValues = list[ParameterAtInstant]
WrittenValues = tuple[tuple[str, Any, ValueSource], ...]


def _dated_value(
    parameter_name: str, date: str, value: object, source: ValueSource
) -> ParameterAtInstant:
    name = _compose_name(parameter_name, item_name=date) or date
    dated_value = ParameterAtInstant(name, date, data={"value": value})
    if source is not ValueSource.LAW:
        dated_value.source = source
    return dated_value


def day_before(date: str | None) -> str | None:
    """Return the day before ``date``, or ``None`` for ``None``."""
    return None if date is None else str(_instant_from_string(date).offset(-1, "day"))


def day_after(date: str | None) -> str | None:
    """Return the day after ``date``, or ``None`` for ``None``."""
    return None if date is None else str(_instant_from_string(date).offset(1, "day"))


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
        last_day = day_before(self.day_after)
        if last_day is not None and last_day < self.start:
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


def values_after_reform(
    values: DatedValues, changes: Iterable[ParameterChange], *, parameter_name: str
) -> DatedValues:
    """Return the values once a reform's changes apply to them, in order.

    Where two changes cover the same day, the later one in ``changes`` applies. An
    indexed change also applies the values it was given for its later years.
    """
    for change in changes:
        for start, value in ((change.start, change.value), *indexed_values_of(change)):
            new_value = NewValue(
                parameter_name=parameter_name,
                start=start,
                day_after=day_after(change.end),
                value=value,
                source=ValueSource.REFORM,
            )
            values = values_after(values, new_value)
    return values


def as_written(values: DatedValues) -> WrittenValues:
    """Return each dated value's date, value and source."""
    return tuple((value.instant_str, value.value, value.source) for value in values)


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


class ReplacesRemoval(ParameterAtInstant):
    """A calculated value in the place of a law value of ``None``, which it keeps."""

    removal: ParameterAtInstant

    def clone(self) -> Self:
        """Return a copy that keeps a copy of the law's value too."""
        copied = cast("Self", super().clone())
        copied.removal = self.removal.clone()
        return copied

    @classmethod
    def with_value(cls, removal: ParameterAtInstant, value: object) -> Self:
        """Return the calculated ``value`` that takes the place of ``removal``."""
        replacement = cls(removal.name, removal.instant_str, data={"value": value})
        replacement.source = ValueSource.CALCULATED
        replacement.removal = removal
        return replacement


def law_entries(values: Iterable[ParameterAtInstant]) -> DatedValues:
    """Return the law's own values among ``values``, in their order.

    They leave out calculated values and a first value copied to an earlier date.
    """
    return [
        value.removal if isinstance(value, ReplacesRemoval) else value
        for value in values
        if isinstance(value, ReplacesRemoval) or is_stated(value)
    ]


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

    @property
    def dates(self) -> set[str]:
        """The dates that the list had a value for."""
        return {date for date, _value, _source in self._details}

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
class ValueRecord:
    """What a parameter's ``values_list`` was made from.

    A parameter has one once a reform, or a build step that runs again after
    changes, has changed it.

    Attributes:
        without_reform: The law's dated values: those with none of the reform's
            changes, from before such steps.
        changes: The reform's changes, in the order they were applied.
        after_steps: The dated values that such steps left before a later reform
            changed them, or ``None`` if none of them changed the parameter.
        written: The dated values core last wrote to ``values_list``, which show
            what other code has changed in that list.

    """

    without_reform: DatedValues
    changes: tuple[ParameterChange, ...]
    after_steps: WrittenValues | None
    written: WrittenValues

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Read a pickled record, also one that an earlier core made.

        Such a core kept only whether those steps had changed the parameter.
        """
        if "changed_by_steps" in state:
            changed_by_steps = state.pop("changed_by_steps")
            state["after_steps"] = state["written"] if changed_by_steps else None
        vars(self).update(state)

    @property
    def changed_by_steps(self) -> bool:
        """Whether such a step has changed the parameter."""
        return self.after_steps is not None


@dataclass(frozen=True)
class RecordedValues:
    """What a parameter held before a country's step ran, or before a recalculation.

    Attributes:
        values: Its dated values.
        without_reform: The law's dated values, from before the steps that run
            again after changes.
        changes: The changes a reform had made.
        after_steps: The dated values that those steps had left in it, or ``None`` if
            none had changed it.
        worked_out_from: The changes that other values followed from.
        interpolated: Whether it had been interpolated.
        shares_values: Whether it could hold another parameter's dated values.

    """

    values: KeptValues
    without_reform: KeptValues
    changes: tuple[ParameterChange, ...]
    after_steps: WrittenValues | None
    worked_out_from: tuple[ParameterChange, ...]
    interpolated: bool
    shares_values: bool
