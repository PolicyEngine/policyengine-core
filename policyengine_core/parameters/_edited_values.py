"""Whose a parameter's dated values are, once code has edited them directly.

Code can set a dated value in place or assign ``Parameter.values_list``, instead
of calling ``Parameter.update``. Comparing the list with what core last wrote
there, date by date, shows what was edited:

- A value of the law's that was set in place is the law's, and so is a new dated
  value. What is worked out from the law's values is then worked out again.
- A value that was calculated or copied to its date becomes a reform's change
  once it is set in place, and so does a new value in place of a reform's. The
  change lasts from its date to the next dated value.
- A list that lacks a date the parameter had replaces everything it held.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from policyengine_core.parameters._dated_values import day_before, is_stated
from policyengine_core.parameters.parameter_change import ParameterChange
from policyengine_core.parameters.value_sources import ValueSource

if TYPE_CHECKING:
    from policyengine_core.parameters._dated_values import DatedValues, ValueRecord
    from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant


def law_and_changes(
    parameter_name: str, values: DatedValues, record: ValueRecord
) -> tuple[DatedValues, tuple[ParameterChange, ...]]:
    """Return the law's dated values and the reform's changes after an edit.

    :param parameter_name: The parameter's name.
    :param values: Its dated values now, newest first.
    :param record: What core last wrote there, and what that was made from.
    """
    written = {date: (value, source) for date, value, source in record.written}
    law_before = {value.instant_str: value for value in record.without_reform}
    is_replaced = not written.keys() <= {value.instant_str for value in values}
    law: dict[str, ParameterAtInstant] = {} if is_replaced else dict(law_before)
    changes = [] if is_replaced else list(record.changes)
    next_date: str | None = None
    for value in values:
        date = value.instant_str
        earlier: Any
        earlier, source = written.get(date, (None, None))
        law_value = law_before.get(date)
        is_edited = source is not value.source or not (
            earlier is value.value or earlier == value.value
        )
        if value.source is ValueSource.REFORM:
            is_change = is_edited or is_replaced
        else:
            is_change = is_edited and _is_change(
                value, None if is_replaced else source, law_value
            )
            if is_edited and not is_change:
                law_value = _with_value_of(law_value, value)
            elif law_value is None and is_replaced:
                # It ended a reform's change, and nothing else says what does.
                law_value = value
        if is_change:
            changes.append(
                ParameterChange(
                    parameter_name, date, day_before(next_date), value=value.value
                )
            )
            if law_value is value:
                # The law's list shares the object that was set in place.
                law_value = value.clone()
                law_value.value = earlier
        if law_value is not None:
            law[date] = law_value
        next_date = date
    return [law[date] for date in sorted(law, reverse=True)], tuple(changes)


def _is_change(
    value: ParameterAtInstant,
    source_before: ValueSource | None,
    law_value: ParameterAtInstant | None,
) -> bool:
    """Whether an edited or new value, not marked as a reform's, is its change."""
    if is_stated(value):
        return source_before is ValueSource.REFORM
    if law_value is None:
        return source_before is not None
    return not is_stated(law_value)


def _with_value_of(
    law_value: ParameterAtInstant | None, value: ParameterAtInstant
) -> ParameterAtInstant:
    """Return the law's dated value once it holds what ``value`` does."""
    if law_value is None or is_stated(value):
        return value
    # A build step calculated ``value`` from the law's.
    edited = law_value.clone()
    edited.value = value.value
    return edited
