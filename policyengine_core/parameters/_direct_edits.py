"""What a reform changed in a parameter without calling ``Parameter.update``.

A reform given to a system's constructor applies to a clone of parameters that
have been interpolated, grown and copied to earlier dates. It can still set a
dated value in place, assign ``values_list`` or change the metadata. These
functions let the steps after it see such a change. ``_edited_values.py`` says
which edits count as the law's and which as the reform's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from policyengine_core.parameters._dated_values import (
    ValueRecord,
    as_written,
    is_stated,
    same_values,
    values_after_reform,
)
from policyengine_core.parameters._edited_values import law_and_changes
from policyengine_core.parameters._reform_record import (
    leaving_out_reform_values,
    record_of,
    values_without_reform,
    write_reform,
)

if TYPE_CHECKING:
    from policyengine_core.parameters.parameter import Parameter

GROWTH_SETTINGS = ("interpolation", "uprating")
"""The metadata that says how values are worked out from the law's."""


def record_edits(parameter: Parameter, earlier: Parameter) -> None:
    """Tell the law's values from the reform's, where the reform set them directly.

    An edit made after ``Parameter.update`` is in the parameter's record. One
    made before it, or without it, shows in the law's values.

    :param parameter: The parameter after the reform.
    :param earlier: The parameter before the reform, in the law's tree.
    """
    record = record_of(parameter)
    law = values_without_reform(parameter)
    earlier_law = values_without_reform(earlier)
    if same_values(law, earlier_law):
        return
    law, edits = law_and_changes(
        parameter.name,
        law,
        ValueRecord(
            without_reform=[value.clone() for value in earlier_law],
            changes=(),
            changed_by_steps=False,
            written=as_written(earlier_law),
        ),
    )
    changes = edits if record is None else (*edits, *record.changes)
    if changes:
        write_reform(
            parameter,
            values_after_reform(law, changes, parameter_name=parameter.name),
            law,
            changes,
            changed_by_steps=record is not None and record.changed_by_steps,
        )


def drop_outdated_values(parameter: Parameter, earlier: Parameter) -> None:
    """Take out what was worked out from law values or settings the reform changed.

    Interpolation, growth and the copy to the first instant then add their
    values again, as far as the changed metadata still asks for them.

    :param parameter: The parameter after the reform.
    :param earlier: The parameter before the reform, in the law's tree.
    """
    law = values_without_reform(parameter)
    if same_values(law, values_without_reform(earlier)) and not settings_differ(
        parameter, earlier
    ):
        return
    parameter.interpolated = False
    if all(is_stated(value) for value in law):
        return
    with leaving_out_reform_values(parameter):
        parameter.values_list = [
            value for value in parameter.values_list if is_stated(value)
        ]


def settings_differ(parameter: Parameter, earlier: Parameter) -> bool:
    """Whether the metadata asks for other growth or interpolation than before."""
    return any(
        parameter.metadata.get(setting) != earlier.metadata.get(setting)
        for setting in GROWTH_SETTINGS
    )
