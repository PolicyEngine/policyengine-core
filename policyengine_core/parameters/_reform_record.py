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
import dataclasses
from typing import TYPE_CHECKING

from policyengine_core.parameters._dated_values import (
    RecordedValues,
    ReformedValues,
    dates_and_values,
    same_values,
    values_after_reform,
)
from policyengine_core.parameters._tree_state import top_of_tree
from policyengine_core.parameters.value_sources import ValueSource

if TYPE_CHECKING:
    from collections.abc import Iterator

    from policyengine_core.parameters._dated_values import DatedValues
    from policyengine_core.parameters.at_instant_like import AtInstantLike
    from policyengine_core.parameters.parameter import Parameter
    from policyengine_core.parameters.parameter_change import ParameterChange

RECORDS_REFORM = "_records_reform_changes"
"""The attribute, on a tree's top node, that says writes are a reform's."""

_REFORMED_VALUES = "_reformed_values"
"""The attribute, on a parameter, that holds its :class:`.ReformedValues`."""

_VALUES_BEFORE_STEPS = "_values_before_steps"
"""The attribute that holds the dated values from before the build steps that
run again after changes, for a parameter those steps changed."""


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


def has_record(parameter: Parameter) -> bool:
    """Whether the parameter keeps values besides ``values_list``."""
    attributes = vars(parameter)
    return _REFORMED_VALUES in attributes or _VALUES_BEFORE_STEPS in attributes


def forget_reform(parameter: Parameter) -> None:
    """Let ``values_list`` as it is count as the law's."""
    vars(parameter).pop(_REFORMED_VALUES, None)
    vars(parameter).pop(_VALUES_BEFORE_STEPS, None)


def reformed_values(parameter: Parameter) -> ReformedValues | None:
    """Return what a reform left, unless ``values_list`` was changed since."""
    reformed = vars(parameter).get(_REFORMED_VALUES)
    if reformed is not None and reformed.written != dates_and_values(
        parameter.values_list
    ):
        forget_reform(parameter)
        return None
    return reformed


def values_without_reform(parameter: Parameter) -> DatedValues:
    """Return the dated values with none of a reform's changes."""
    reformed = reformed_values(parameter)
    if reformed is None:
        return values_before_steps(parameter)
    return reformed.without_reform


def write_values(parameter: Parameter, values: DatedValues) -> None:
    """Set ``values_list`` without the effects of assigning the attribute."""
    vars(parameter)["values_list"] = values


def write_reform(
    parameter: Parameter,
    values: DatedValues,
    without_reform: DatedValues,
    changes: tuple[ParameterChange, ...],
) -> None:
    """Store the values a reform leaves, and what they were made from."""
    write_values(parameter, values)
    vars(parameter)[_REFORMED_VALUES] = ReformedValues(
        without_reform=without_reform,
        changes=changes,
        written=dates_and_values(values),
    )


def drop_reform_values(parameter: Parameter) -> None:
    """Go back to the dated values from before a reform's changes."""
    reformed = reformed_values(parameter)
    if reformed is not None:
        parameter.values_list = reformed.without_reform


@contextlib.contextmanager
def leaving_out_reform_values(parameter: Parameter) -> Iterator[None]:
    """Leave a reform's changes out of ``values_list`` for the block's length.

    What the block adds to the list belongs to the law. The changes apply on
    top of it again afterwards.
    """
    changes = parameter.reform_values
    if not changes:
        yield
        return
    write_values(parameter, list(values_without_reform(parameter)))
    forget_reform(parameter)
    try:
        yield
    finally:
        law = parameter.values_list
        changed = values_after_reform(law, changes, parameter_name=parameter.name)
        write_reform(parameter, changed, law, changes)


# ----- The build steps that run again after changes ----- #


def values_before_steps(parameter: Parameter) -> DatedValues:
    """Return the dated values from before those steps, or ``values_list``."""
    return vars(parameter).get(_VALUES_BEFORE_STEPS, parameter.values_list)


def has_values_before_steps(parameter: Parameter) -> bool:
    """Whether those steps changed the parameter."""
    return _VALUES_BEFORE_STEPS in vars(parameter)


def keep_values_before_steps(parameter: Parameter, values: DatedValues) -> None:
    """Keep ``values``, from before those steps."""
    vars(parameter)[_VALUES_BEFORE_STEPS] = values


def go_back_before_steps(parameter: Parameter) -> DatedValues | None:
    """Let the parameter read as before those steps, and return the later values.

    ``None``, and no change, for a parameter those steps left as it was.
    """
    reformed = reformed_values(parameter)
    before_steps = vars(parameter).pop(_VALUES_BEFORE_STEPS, None)
    if before_steps is None:
        return None
    after_steps = parameter.values_list
    write_values(parameter, before_steps)
    if reformed is not None:
        write_reform(parameter, before_steps, reformed.without_reform, reformed.changes)
    return after_steps


def go_forward_after_steps(parameter: Parameter, after_steps: DatedValues) -> None:
    """Undo ``go_back_before_steps``, with the values it returned."""
    reformed = reformed_values(parameter)
    keep_values_before_steps(parameter, parameter.values_list)
    write_values(parameter, after_steps)
    if reformed is not None:
        write_reform(parameter, after_steps, reformed.without_reform, reformed.changes)


def recorded_values(parameter: Parameter) -> RecordedValues:
    """Return what the parameter holds, to compare after a step runs again."""
    return RecordedValues(
        values=list(parameter.values_list),
        reformed=reformed_values(parameter),
        before_steps=vars(parameter).get(_VALUES_BEFORE_STEPS),
    )


def record_step_values(parameter: Parameter, before: RecordedValues) -> None:
    """Mark what a step wrote as calculated, and keep what it was made from."""
    before_steps = before.before_steps
    if not same_values(parameter.values_list, before.values):
        earlier_by_date = {value.instant_str: value for value in before.values}
        for value in parameter.values_list:
            earlier = earlier_by_date.get(value.instant_str)
            value.source = (
                earlier.source
                if earlier is not None and same_values([earlier], [value])
                else ValueSource.CALCULATED
            )
        if before_steps is None:
            before_steps = before.values
    if before.reformed is not None:
        write_reform(
            parameter,
            parameter.values_list,
            before.reformed.without_reform,
            before.reformed.changes,
        )
    if before_steps is not None:
        keep_values_before_steps(parameter, before_steps)


# ----- Copies ----- #


def _clones(values: DatedValues) -> DatedValues:
    return [value.clone() for value in values]


def give_own_values(clone: Parameter) -> None:
    """Clone the dated values that ``clone`` shares with the parameter it copies."""
    attributes = vars(clone)
    attributes["values_list"] = _clones(clone.values_list)
    before_steps = attributes.get(_VALUES_BEFORE_STEPS)
    if before_steps is not None:
        attributes[_VALUES_BEFORE_STEPS] = _clones(before_steps)
    reformed = attributes.get(_REFORMED_VALUES)
    if reformed is not None:
        attributes[_REFORMED_VALUES] = dataclasses.replace(
            reformed, without_reform=_clones(reformed.without_reform)
        )
