"""What a parameter keeps of a reform's changes, and of the build steps after them.

A parameter's ``values_list`` holds what it reads: the law's values with a
reform's changes in them. The parameter also keeps the changes, and the dated
values without them, so growth, interpolation and backdating can start from the
law's values and the changes apply on top again.

These functions belong to :class:`.Parameter`, the build steps and growth. A
country package reads ``Parameter.stated_values``, ``reform_values`` and
``values_before_steps`` instead.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
from typing import TYPE_CHECKING

from policyengine_core.parameters._dated_values import (
    KeptValues,
    RecordedValues,
    ValueRecord,
    as_written,
    ends_with_copied_value,
    same_values,
    values_after_reform,
    without_copied_values,
)
from policyengine_core.parameters._edited_values import (
    as_the_laws,
    changes_in_a_list,
    law_and_changes,
)
from policyengine_core.parameters._tree_state import (
    raise_own_tree_version,
    raise_tree_version,
    top_of_tree,
)
from policyengine_core.parameters.parameter_at_instant import ParameterAtInstant
from policyengine_core.parameters.value_sources import ValueSource

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from policyengine_core.parameters._dated_values import DatedValues
    from policyengine_core.parameters.at_instant_like import AtInstantLike
    from policyengine_core.parameters.parameter import Parameter
    from policyengine_core.parameters.parameter_change import ParameterChange

RECORDS_REFORM = "_records_reform_changes"
"""The attribute, on a tree's top node, that says writes are a reform's."""

_RECORD = "_value_record"
"""The attribute, on a parameter, that holds its :class:`.ValueRecord`."""

_WORKED_OUT_FROM = "_worked_out_from"
"""The attribute, on a parameter, that holds the reform's changes that core last
worked out other values from."""

_LAW_VALUES = "_values_before_later_reforms"
"""The attribute, on a parameter, that holds a :class:`.RecordedValues`: what it held
before its growth first followed a reform given to a system that was built already."""

_BEFORE_ASSIGNMENT = "_values_before_assignment"
"""The attribute, on a parameter, that holds a :class:`.RecordedValues`: what it held
before a reform first assigned ``values_list``, until core reads that list."""


# ----- Whose writes a tree records ----- #


def record_writes_as_reform(tree: AtInstantLike | None) -> None:
    """Let ``Parameter.update`` record what it writes in ``tree`` as a reform's.

    ``tree`` is the tree's top node, or ``None`` for a system without
    parameters. Its clones and copies record as it does.
    """
    if tree is not None:
        vars(tree)[RECORDS_REFORM] = True


def writes_are_reform(member: AtInstantLike) -> bool:
    """Whether what ``Parameter.update`` writes in this tree is a reform's."""
    return bool(vars(top_of_tree(member)).get(RECORDS_REFORM, False))


# ----- A reform's changes ----- #


def record_of(parameter: Parameter) -> ValueRecord | None:
    """Return what ``values_list`` was made from, or ``None`` if it is the law's.

    Where other code has changed that list since core wrote it, the record is
    brought up to date with the change first.
    """
    record = vars(parameter).get(_RECORD)
    if record is None or record.written == as_written(parameter.values_list):
        return record
    law, changes = law_and_changes(
        parameter.name,
        parameter.values_list,
        record,
        by_reform=writes_are_reform(parameter),
    )
    _keep_record(parameter, law, changes, changed_by_steps=record.changed_by_steps)
    return vars(parameter).get(_RECORD)


def _keep_record(
    parameter: Parameter,
    without_reform: DatedValues,
    changes: tuple[ParameterChange, ...],
    *,
    changed_by_steps: bool,
) -> None:
    """Keep what ``values_list`` was made from, unless it is the law's as it is."""
    if changes or changed_by_steps:
        vars(parameter)[_RECORD] = ValueRecord(
            without_reform=without_reform,
            changes=changes,
            changed_by_steps=changed_by_steps,
            written=as_written(parameter.values_list),
        )
    else:
        vars(parameter).pop(_RECORD, None)


def values_without_reform(parameter: Parameter) -> DatedValues:
    """Return the law's dated values, from before the steps that run again."""
    record = record_of(parameter)
    return parameter.values_list if record is None else record.without_reform


def write_values(parameter: Parameter, values: DatedValues) -> None:
    """Set ``values_list`` without raising the tree's version."""
    vars(parameter)["values_list"] = values


def set_values(parameter: Parameter, values: DatedValues) -> None:
    """Set ``values_list`` in a build step of core's own."""
    write_values(parameter, values)
    raise_own_tree_version(parameter)


def write_reform(
    parameter: Parameter,
    values: DatedValues,
    without_reform: DatedValues,
    changes: tuple[ParameterChange, ...],
    *,
    changed_by_steps: bool = False,
) -> None:
    """Store the values a reform leaves, and what they were made from."""
    write_values(parameter, values)
    _keep_record(parameter, without_reform, changes, changed_by_steps=changed_by_steps)


def go_back_to_the_law(parameter: Parameter) -> None:
    """Go back to the dated values from before a reform's changes, and their effects."""
    kept = vars(parameter).pop(_LAW_VALUES, None)
    if kept is not None:
        put_back(parameter, kept)
        give_own_values(parameter)
    record = record_of(parameter)
    if record is not None and record.changes:
        set_values(parameter, record.without_reform)
        vars(parameter).pop(_RECORD)


def keep_law_values(parameter: Parameter, held_before: RecordedValues) -> None:
    """Keep what the parameter held before its growth first followed a later reform.

    A system built without a reform has no other copy of its law's values. The first
    ones that are kept stay.
    """
    vars(parameter).setdefault(_LAW_VALUES, held_before)


def law_values(parameter: Parameter) -> DatedValues:
    """Return the law's dated values, from before growth followed a later reform.

    They are those from before the steps that run again.
    """
    kept = vars(parameter).get(_LAW_VALUES)
    if kept is None:
        return values_without_reform(parameter)
    return kept.without_reform.as_they_were()


# ----- Lists that a reform assigns ----- #


def assign_values(parameter: Parameter, values: DatedValues) -> None:
    """Set ``values_list`` for code outside core, and keep what a reform replaces.

    The parameter itself reads the same either way. A system that declares
    ``recalculates_after_reforms`` looks at what was kept.
    """
    if _BEFORE_ASSIGNMENT not in vars(parameter) and writes_are_reform(parameter):
        vars(parameter)[_BEFORE_ASSIGNMENT] = recorded_values(parameter)
        # The parameter itself can lack the state whose version ``set_values`` raises.
        raise_tree_version(parameter)
    set_values(parameter, values)


def has_assigned_list(parameter: Parameter) -> bool:
    """Whether the reform's changes start with a list in place of the law's values."""
    record = record_of(parameter)
    if record is None:
        return False
    changes = changes_in_a_list(parameter.name, record.without_reform)
    return bool(changes) and record.changes[: len(changes)] == changes


def forget_assignment(parameter: Parameter) -> RecordedValues | None:
    """Return what ``assign_values`` kept, if anything, and keep it no longer."""
    return vars(parameter).pop(_BEFORE_ASSIGNMENT, None)


def record_assigned_list(
    parameter: Parameter, held_before: RecordedValues, *, keeps_the_law: bool
) -> bool:
    """Count a list that a reform assigned after the build as the reform's.

    That is one that lacks a date the parameter had. Without this, growth would
    start from it as from the law's. Returns whether it is one.

    :param parameter: The parameter.
    :param held_before: What it held before.
    :param keeps_the_law: Whether nothing else holds the law's values.
    """
    record = record_of(parameter)
    assigned = parameter.values_list if record is None else record.without_reform
    dates = {value.instant_str for value in assigned}
    if all(value.instant_str in dates for value in held_before.values.as_they_were()):
        return False
    if keeps_the_law:
        keep_law_values(parameter, held_before)
    parameter.interpolated = False
    if not assigned or has_assigned_list(parameter):
        return True
    law = as_the_laws(assigned)
    changes = (
        *changes_in_a_list(parameter.name, law),
        *(() if record is None else record.changes),
    )
    write_reform(
        parameter,
        values_after_reform(law, changes, parameter_name=parameter.name),
        law,
        changes,
        changed_by_steps=record is not None and record.changed_by_steps,
    )
    return True


# ----- What others were worked out from ----- #


def take_values_of(parameter: Parameter, original: Parameter) -> None:
    """Give ``parameter`` a copy of ``original``'s dated values, as the law's.

    It then has no reform's change, but keeps what was worked out from it
    (:func:`worked_out_from`).
    """
    set_values(parameter, _clones(original.values_list))
    vars(parameter).pop(_RECORD, None)


def note_worked_out_from(parameters: Iterable[Parameter]) -> None:
    """Note that other values now follow from these parameters' changes.

    Values that grow or are calculated from a parameter follow what a reform
    changes in it afterwards, on a system that is already built, only if the
    system declares ``recalculates_after_reforms``. The changes are noted again
    then.
    """
    for parameter in parameters:
        changes = parameter.reform_values
        if changes:
            vars(parameter)[_WORKED_OUT_FROM] = changes
        else:
            vars(parameter).pop(_WORKED_OUT_FROM, None)


def has_new_changes(parameter: Parameter) -> bool:
    """Whether a reform changed ``parameter`` since others were worked out from it.

    A first change that sets the values that the parameter has already isn't one, as
    when a system is built. After a step that runs again it counts as one, since the
    record doesn't have the law's values from after that step.
    """
    attributes = vars(parameter)
    if _RECORD not in attributes and _WORKED_OUT_FROM not in attributes:
        return False
    earlier_changes = worked_out_from(parameter)
    if parameter.reform_values == earlier_changes:
        return False
    record = record_of(parameter)
    return (
        bool(earlier_changes)
        or record is None
        or record.changed_by_steps
        or not same_values(parameter.values_list, record.without_reform)
    )


def worked_out_from(parameter: Parameter) -> tuple[ParameterChange, ...]:
    """Return the changes to ``parameter`` that other values follow from.

    They stay when a reform later replaces the parameter's values.
    """
    return vars(parameter).get(_WORKED_OUT_FROM, ())


@contextlib.contextmanager
def leaving_out_reform_values(parameter: Parameter) -> Iterator[None]:
    """Leave a reform's changes out of ``values_list`` for the block's length.

    What the block adds to the list belongs to the law. The changes apply on
    top of it again afterwards. After a build step that runs again has changed
    the list, the reform's changes stay in it, since only the step can tell
    them apart: see :func:`go_back_before_steps`.
    """
    record = record_of(parameter)
    if record is None or not record.changes or record.changed_by_steps:
        yield
        return
    write_reform(parameter, list(record.without_reform), record.without_reform, ())
    try:
        yield
    finally:
        law = parameter.values_list
        changed = values_after_reform(
            law, record.changes, parameter_name=parameter.name
        )
        write_reform(parameter, changed, law, record.changes)


# ----- The build steps that run again after changes ----- #


def values_before_steps(parameter: Parameter) -> DatedValues:
    """Return the dated values from before those steps, or ``values_list``."""
    record = record_of(parameter)
    if record is None or not record.changed_by_steps:
        return parameter.values_list
    return values_after_reform(
        record.without_reform, record.changes, parameter_name=parameter.name
    )


def values_on_the_laws_dates(parameter: Parameter) -> DatedValues:
    """Return the values that growth reads, with one on each of the law's dates.

    A reform's change removes the law's values from the days it covers. Here the
    value in effect is stated on each of their dates too, so a parameter that grows
    or is calculated from this one still has a value on every date that it has
    without the reform. As when the system is built, the values are those from before
    the build steps that run again after changes, without a first value copied to an
    earlier date: where a reform's change ends on such a day, the value is ``None``.
    """
    values = values_before_steps(parameter)
    law = values_without_reform(parameter)
    if law is values and not ends_with_copied_value(values):
        return values
    values_by_date = {entry.instant_str: entry for entry in values}
    law_dates = {entry.instant_str for entry in without_copied_values(law)}
    entries: DatedValues = []
    for date in sorted(law_dates.union(values_by_date)):
        entry = values_by_date.get(date)
        if entry is None and entries:
            entry = entries[-1].clone()
            entry.instant_str = date
        elif entry is not None and entry.source is ValueSource.BACKDATED:
            ended = ParameterAtInstant(parameter.name, date, {"value": None})
            entry = ended if entries else None
        if entry is not None:
            entries.append(entry)
    return entries[::-1]


def copy_with_values(parameter: Parameter, values: DatedValues) -> Parameter:
    """Return a shallow copy of the parameter that has only ``values``, as its law's."""
    copied = copy.copy(parameter)
    write_reform(copied, values, values, ())
    return copied


def is_changed_by_steps(parameter: Parameter) -> bool:
    """Whether those steps changed the parameter."""
    record = vars(parameter).get(_RECORD)
    return record is not None and record.changed_by_steps


def go_back_before_steps(parameter: Parameter) -> DatedValues | None:
    """Let the parameter read as before those steps, and return the later values.

    ``None``, and no change, for a parameter those steps left as it was.
    """
    record = record_of(parameter)
    if record is None or not record.changed_by_steps:
        return None
    after_steps = parameter.values_list
    write_reform(
        parameter,
        values_before_steps(parameter),
        record.without_reform,
        record.changes,
    )
    return after_steps


def go_forward_after_steps(parameter: Parameter, after_steps: DatedValues) -> None:
    """Undo ``go_back_before_steps``, with the values it returned."""
    write_reform(
        parameter,
        after_steps,
        values_without_reform(parameter),
        parameter.reform_values,
        changed_by_steps=True,
    )


def recorded_values(parameter: Parameter) -> RecordedValues:
    """Return what the parameter holds, for ``record_step_values`` and ``put_back``."""
    record = record_of(parameter)
    values = KeptValues(parameter.values_list)
    return RecordedValues(
        values,
        values if record is None else KeptValues(record.without_reform),
        changes=() if record is None else record.changes,
        changed_by_steps=record is not None and record.changed_by_steps,
        worked_out_from=worked_out_from(parameter),
        interpolated=parameter.interpolated,
    )


def put_back(parameter: Parameter, recorded: RecordedValues) -> None:
    """Give the parameter what it held when ``recorded_values`` was called."""
    write_reform(
        parameter,
        recorded.values.as_they_were(),
        recorded.without_reform.as_they_were(),
        recorded.changes,
        changed_by_steps=recorded.changed_by_steps,
    )
    vars(parameter)[_WORKED_OUT_FROM] = recorded.worked_out_from
    vars(parameter)["interpolated"] = recorded.interpolated


def record_step_values(parameter: Parameter, before: RecordedValues) -> None:
    """Mark what a step wrote as calculated, and keep what it was made from.

    A step can assign a new list, change dated values in place, or call
    ``Parameter.update``, which counts as a reform's change until it is taken
    back here.
    """
    earlier_values = before.values.as_they_were()
    earlier_by_date = {value.instant_str: value for value in earlier_values}
    for value in parameter.values_list:
        earlier = earlier_by_date.get(value.instant_str)
        source = ValueSource.CALCULATED
        if earlier is not None and same_values([earlier], [value]):
            source = earlier.source
        if value.source is not source:
            value.source = source
    _keep_record(
        parameter,
        before.without_reform.as_they_were(),
        before.changes,
        changed_by_steps=before.changed_by_steps
        or not same_values(parameter.values_list, earlier_values),
    )


# ----- Copies ----- #


def _clones(values: DatedValues) -> DatedValues:
    return [value.clone() for value in values]


def give_own_values(clone: Parameter) -> None:
    """Clone the dated values that ``clone`` shares with the parameter it copies."""
    attributes = vars(clone)
    attributes["values_list"] = _clones(clone.values_list)
    record = attributes.get(_RECORD)
    if record is not None:
        attributes[_RECORD] = dataclasses.replace(
            record, without_reform=_clones(record.without_reform)
        )
