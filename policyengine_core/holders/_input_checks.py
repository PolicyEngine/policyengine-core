"""Checks on an input's period, length and flags, before it changes a simulation."""

import os
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from policyengine_core import holders, periods
from policyengine_core.data_storage.storage_keys import check_storable
from policyengine_core.errors import PeriodMismatchError, SituationParsingError
from policyengine_core.periods import Period

if TYPE_CHECKING:
    from policyengine_core.variables import Variable


def _selected_input_period(variable: "Variable", period: Period) -> Period:
    """Return the whole period the helper writes, including for short selectors."""
    unit = variable.definition_period
    start = period.start
    end = start.offset(period.size, period.unit)
    # A date, or a span of months within a year, selects the period starting there.
    date = period.unit == periods.DAY and period.size == 1
    months = period.unit == periods.MONTH and end < start.offset(1, periods.YEAR)
    whole = end.day == 1 and (
        unit == periods.MONTH or months or end.month == start.month
    )
    known = unit in (periods.MONTH, periods.YEAR)
    if not known or period.size < 1 or start.day != 1 or not (date or whole):
        name = variable.name
        message = f"{name} needs whole {unit}s, got {period} starting on {start}."
        raise PeriodMismatchError(name, period, unit, message)
    if date or (months and unit == periods.YEAR):
        return start.period(unit)
    return period


def _input_period(variable: "Variable", date: str | int | Period) -> Period:
    """Validate the period before a builder or holder changes the simulation."""
    when = periods.period(date)
    if when is None:
        message = f"Missing period for {variable.name}."
        raise ValueError(message)
    if when.unit == periods.ETERNITY and variable.definition_period != periods.ETERNITY:
        message = (
            f"Unable to set a value for variable {variable.name} for periods.ETERNITY."
            f"{os.linesep}{variable.name} is only defined for "
            f"{variable.definition_period}s. Please adapt your input."
        )
        raise PeriodMismatchError(
            variable.name, when, variable.definition_period, message
        )
    if variable.is_neutralized or (
        variable.end is not None and when.start.date > variable.end
    ):
        return when
    # Builders must check the same period the holder will write before
    # replacing any populations. Custom handlers choose their own periods.
    if variable.set_input and when.unit != variable.definition_period:
        if variable.set_input in (
            holders.set_input_dispatch_by_period,
            holders.set_input_divide_by_period,
        ):
            _selected_input_period(variable, when)
    elif variable.definition_period != periods.ETERNITY:
        check_storable("default", when)
    return when


def _check_input_length(
    variable: "Variable", value: np.ndarray, count: int, period: Period | None = None
) -> None:
    """Check the number of values before an input can invalidate results."""
    length = len(value) if value.ndim else 1
    if length == count:
        return
    # Only a custom handler can expand compact inputs. _to_array checks
    # each array it stores without passing a period.
    if period is not None and period.unit != variable.definition_period:
        handler = variable.set_input
        if handler and handler not in (
            holders.set_input_dispatch_by_period,
            holders.set_input_divide_by_period,
        ):
            return
    message = (
        f'Unable to set value "{value}" for variable "{variable.name}", '
        f"as its length is {length} while there are {count} "
        f"{variable.entity.plural} in the simulation."
    )
    raise ValueError(message)


def boolean_from_text(text: str | bytes) -> bool | None:
    """Return the flag that ``text`` spells, or None if it spells neither."""
    word = text.decode(errors="replace") if isinstance(text, bytes) else text
    return {"true": True, "1": True, "false": False, "0": False}.get(
        word.strip().lower()
    )


def parse_boolean_input(
    variable: "Variable",
    period: Period | str | int,
    value: ArrayLike,
    path: list[object] | None = None,
) -> ArrayLike:
    """Use the variable's input checks and locate unreadable text in the situation."""
    if getattr(variable, "value_type", None) is not bool:
        return value
    try:
        parsed = variable.parse_boolean_input(value)
    except ValueError as error:
        # Preserve the missing-value error, including for masked text.
        if np.ma.is_masked(value):
            raise
        for item in np.asarray(value, dtype=object).flat:
            if (
                not isinstance(item, (str, bytes))
                or boolean_from_text(item) is not None
            ):
                continue
            raw = f" ({item!r})" if isinstance(item, bytes) else ""
            message = f"'{variable.name}' in {period}{raw}: {error} Use true or false."
            if path is not None:
                raise SituationParsingError(path, message) from error
            raise ValueError(message) from error
        raise
    return parsed.item() if parsed.ndim == 0 else parsed
