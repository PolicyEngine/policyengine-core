"""Growth from a parameter's last value, on each date its index has a value."""

from typing import Any, cast

from policyengine_core.parameters._checked_values import instant_of
from policyengine_core.parameters._dated_values import law_entries
from policyengine_core.parameters._reform_record import held_values
from policyengine_core.parameters._uprating_rule import (
    grows_with_an_index,
    refuse_index_of_zero,
)
from policyengine_core.parameters.config import ALLOWED_PARAM_TYPES
from policyengine_core.parameters.operations._base_mode_uprating import _project
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_at_instant import (
    ParameterAtInstant,
)
from policyengine_core.parameters.value_sources import ValueSource


def dated_value(
    parameter: Parameter, date: str, value: object, source: ValueSource
) -> ParameterAtInstant:
    """Return a value of ``parameter`` that starts on ``date``, from ``source``."""
    # A dictionary is read as a parameter file's is, with checks that a value of an
    # allowed type always passes. An index's change gives half a million values.
    is_allowed = isinstance(value, ALLOWED_PARAM_TYPES)
    data: Any = cast("Any", value) if is_allowed else {"value": value}
    dated = ParameterAtInstant(parameter.name, date, data=data)
    dated.source = source
    return dated


def law_values(parameter: Parameter) -> list[ParameterAtInstant]:
    """Return the dated values that growth starts from, newest first.

    They leave out calculated values and a first value copied to an earlier date.
    """
    return law_entries(held_values(parameter))


def last_value_entries(
    parameter: Parameter, uprating_parameter: Parameter, meta: dict
) -> list[ParameterAtInstant]:
    """Return a projected value at each later instant of the index (chained mode).

    Raises:
        ValueError: The index has no value where growth starts, or is 0 on a date that
            a nonzero amount grows from or to.

    """
    history = law_values(parameter)
    last = next((v for v in history if v.value is not None), None)
    if last is None:
        return []
    # Start from the latest value
    last_instant = instant_of(meta.get("start_instant", last.instant_str))

    # Pre-compute values that don't change in the loop
    value_at_start = parameter(last_instant)
    uprater_at_start = uprating_parameter(last_instant)

    if uprater_at_start is None:
        msg = (
            f"Failed to uprate using {uprating_parameter.name} at "
            f"{last_instant} for {parameter.name} because the uprating "
            f"parameter is not defined at {last_instant}."
        )
        raise ValueError(msg)

    occupied = {v.instant_str for v in held_values(parameter)}
    projections: list[ParameterAtInstant] = []
    refuses_zero = value_at_start != 0 and grows_with_an_index(meta)

    # For each defined instant in the uprating parameter
    for entry in held_values(uprating_parameter)[::-1]:
        if history[0].value is None and entry.instant_str >= history[0].instant_str:
            break
        if entry.instant_str in occupied or entry.value is None:
            continue
        entry_instant = instant_of(entry.instant_str)
        # If the uprater instant is defined after the last parameter instant
        if entry_instant > last_instant:
            # Apply the uprater and add to the parameter
            uprater_at_entry = uprating_parameter(entry_instant)
            if refuses_zero and 0 in (uprater_at_start, uprater_at_entry):
                zero_date = last_instant if uprater_at_start == 0 else entry_instant
                refuse_index_of_zero(uprating_parameter.name, str(zero_date))
            uprated_value = _project(
                value_at_start, uprater_at_start, uprater_at_entry, meta
            )
            projections.append(
                dated_value(
                    parameter,
                    entry.instant_str,
                    uprated_value,
                    ValueSource.CALCULATED,
                )
            )
    return projections
