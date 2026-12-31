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
    law_entries,
    same_values,
    values_after_reform,
)
from policyengine_core.parameters._edited_values import law_and_changes
from policyengine_core.parameters._reform_record import (
    has_assigned_list,
    held_values,
    leaving_out_reform_values,
    record_of,
    set_values,
    take_own_values,
    values_without_reform,
    write_reform,
)

if TYPE_CHECKING:
    from policyengine_core.parameters.parameter import Parameter
    from policyengine_core.parameters.parameter_node import ParameterNode
    from policyengine_core.parameters.parameter_scale import ParameterScale

    TreeMember = Parameter | ParameterNode | ParameterScale

GROWTH_SETTINGS = ("calculated", "interpolation", "uprating")
"""The metadata that says how values are worked out from the law's."""

_OWN_SETTINGS = "_own_growth_settings"
"""The attribute, on a member of the tree, with the growth settings it had before
a node above it first passed a growth setting on."""


def record_edits(
    parameter: Parameter, earlier: Parameter, *, is_the_laws: bool
) -> None:
    """Tell the law's values from the reform's, where the reform set them directly.

    An edit made after ``Parameter.update`` is in the parameter's record. One
    made before it, or without it, shows in the law's values.

    :param parameter: The parameter after the reform.
    :param earlier: The parameter before the reform, in the law's tree.
    :param is_the_laws: Whether it is the law's own parameter, edited, and not
        another one that the reform put in its place. The values that another one
        is made with count as stated by the law.
    """
    record = record_of(parameter)
    law = values_without_reform(parameter)
    earlier_law = values_without_reform(earlier)
    if same_values(law, earlier_law) or has_assigned_list(parameter):
        return
    # A dated value that has become the reform's is marked as its.
    take_own_values(parameter)
    law, edits = law_and_changes(
        parameter.name,
        values_without_reform(parameter),
        ValueRecord(
            without_reform=[value.clone() for value in earlier_law],
            changes=(),
            changed_by_steps=False,
            written=as_written(earlier_law),
        ),
        by_reform=is_the_laws,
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
        set_values(parameter, law_entries(held_values(parameter)))


def keep_own_settings(member: TreeMember) -> None:
    """Keep the member's growth settings, before a node's metadata replaces them."""
    vars(member).setdefault(
        _OWN_SETTINGS,
        {
            setting: member.metadata[setting]
            for setting in GROWTH_SETTINGS
            if setting in member.metadata
        },
    )


def take_back_setting(member: TreeMember, setting: str, passed_on: object) -> None:
    """Give the member its own growth setting again, or none, if it has a node's.

    :param member: A member of the node.
    :param setting: The setting's key in the metadata.
    :param passed_on: What the node passed on.
    """
    own_settings = vars(member).get(_OWN_SETTINGS)
    if own_settings is None or member.metadata.get(setting) != passed_on:
        return
    if setting in own_settings:
        member.metadata[setting] = own_settings[setting]
    else:
        del member.metadata[setting]


def settings_differ(parameter: Parameter, earlier: Parameter) -> bool:
    """Whether the metadata asks for other growth or interpolation than before."""
    return any(
        parameter.metadata.get(setting) != earlier.metadata.get(setting)
        for setting in GROWTH_SETTINGS
    )
