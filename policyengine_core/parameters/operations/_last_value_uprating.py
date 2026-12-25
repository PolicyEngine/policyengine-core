"""Growth from a parameter's last value, on each date its index has a value."""

from policyengine_core.parameters._checked_values import instant_of
from policyengine_core.parameters.operations._base_mode_uprating import _project
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_at_instant import (
    ParameterAtInstant,
)


class _Projection(ParameterAtInstant):
    """A generated index-date value, never a new anchor, even after cloning."""

    removal: ParameterAtInstant | None = None
    """The law value of ``None`` whose place this value takes, if there is one."""


def law_values(parameter: Parameter) -> list[ParameterAtInstant]:
    """Return the parameter's own dated values, newest first, without grown ones."""
    own_values = (
        value.removal if isinstance(value, _Projection) else value
        for value in parameter.values_list
    )
    return [value for value in own_values if value is not None]


def last_value_entries(
    parameter: Parameter, uprating_parameter: Parameter, meta: dict
) -> list[ParameterAtInstant]:
    """Return a projected value at each later instant of the index (chained mode)."""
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

    occupied = {v.instant_str for v in parameter.values_list}
    projections: list[ParameterAtInstant] = []

    # For each defined instant in the uprating parameter
    for entry in uprating_parameter.values_list[::-1]:
        if history[0].value is None and entry.instant_str >= history[0].instant_str:
            break
        if entry.instant_str in occupied or entry.value is None:
            continue
        entry_instant = instant_of(entry.instant_str)
        # If the uprater instant is defined after the last parameter instant
        if entry_instant > last_instant:
            # Apply the uprater and add to the parameter
            uprater_at_entry = uprating_parameter(entry_instant)
            uprated_value = _project(
                value_at_start, uprater_at_start, uprater_at_entry, meta
            )
            projections.append(
                _Projection(
                    parameter.name,
                    entry.instant_str,
                    data={"value": uprated_value},
                )
            )
    return projections
