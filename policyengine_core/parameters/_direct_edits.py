"""What a reform changed in a parameter without calling ``Parameter.update``.

A reform given to a system's constructor applies to a clone of parameters that
have been interpolated, grown and copied to earlier dates. It can still set a
dated value in place, assign ``values_list`` or change the metadata. These
functions let the steps after it see such a change:

- A value of the law's that the reform replaced stays the law's. What is worked
  out from the law's values is worked out again.
- A value that was calculated, or copied to its date, counts as the reform's
  once the reform sets it, from its date to the next dated value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from policyengine_core.parameters._dated_values import (
    is_stated,
    same_values,
    values_after_reform,
)
from policyengine_core.parameters._reform_record import (
    has_values_before_steps,
    keep_values_before_steps,
    leaving_out_reform_values,
    reformed_values,
    values_before_steps,
    values_without_reform,
    write_reform,
)
from policyengine_core.parameters.parameter_change import ParameterChange
from policyengine_core.periods.helpers import _instant_from_string

if TYPE_CHECKING:
    from policyengine_core.parameters._dated_values import DatedValues
    from policyengine_core.parameters.parameter import Parameter


def record_edits(parameter: Parameter, earlier: Parameter) -> None:
    """Count a value the reform set in place as the reform's, unless it is the law's.

    Where a country's build steps changed the parameter, each value set in place
    counts, and the change applies to the values from before those steps.

    :param parameter: The parameter after the reform.
    :param earlier: The parameter before the reform, in the law's tree.
    """
    if same_values(parameter.values_list, earlier.values_list):
        return
    reformed = reformed_values(parameter)
    after_steps = has_values_before_steps(parameter)
    if after_steps and reformed is not None:
        return
    edited_values = (
        parameter.values_list if after_steps else values_without_reform(parameter)
    )
    earlier_by_date = {value.instant_str: value for value in earlier.values_list}
    law: DatedValues = []
    edits: list[ParameterChange] = []
    day_before_next: str | None = None
    for value in edited_values:
        date = value.instant_str
        before = earlier_by_date.get(date)
        if (
            before is not None
            and before.source is value.source
            and (after_steps or not is_stated(value))
            and not same_values([before], [value])
        ):
            edits.append(
                ParameterChange(
                    parameter.name, date, day_before_next, value=value.value
                )
            )
            law.append(before.clone())
        else:
            law.append(value)
        day_before_next = str(_instant_from_string(date).offset(-1, "day"))
    if not edits:
        return
    changes = (*reversed(edits), *(() if reformed is None else reformed.changes))
    if after_steps:
        law = values_before_steps(parameter)
        keep_values_before_steps(
            parameter, values_after_reform(law, changes, parameter_name=parameter.name)
        )
    write_reform(
        parameter,
        values_after_reform(
            earlier.values_list if after_steps else law,
            changes,
            parameter_name=parameter.name,
        ),
        law,
        changes,
    )


def drop_outdated_values(parameter: Parameter, earlier: Parameter) -> None:
    """Take out what was worked out from law values or settings the reform changed.

    Interpolation, growth and the copy to the first instant then add their
    values again, as far as the changed metadata still asks for them.

    :param parameter: The parameter after the reform.
    :param earlier: The parameter before the reform, in the law's tree.
    """
    law = values_without_reform(parameter)
    if same_values(law, values_without_reform(earlier)) and all(
        parameter.metadata.get(setting) == earlier.metadata.get(setting)
        for setting in ("interpolation", "uprating")
    ):
        return
    parameter.interpolated = False
    if all(is_stated(value) for value in law):
        return
    with leaving_out_reform_values(parameter):
        parameter.values_list = [
            value for value in parameter.values_list if is_stated(value)
        ]
