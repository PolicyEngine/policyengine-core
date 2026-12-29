"""The later values of a reform's changes that state how they are indexed."""

from __future__ import annotations

import dataclasses
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING

from policyengine_core.parameters._dated_values import values_after_reform
from policyengine_core.parameters._reform_record import (
    copy_with_values,
    held_values,
    record_of,
    take_own_values,
    values_on_the_laws_dates,
    values_without_reform,
    write_reform,
)
from policyengine_core.parameters._uprating_rule import (
    CURRENT_LAW,
    FIRST_OF_JANUARY,
    refuse,
)
from policyengine_core.parameters.calculated import DatedValue
from policyengine_core.parameters.growth import (
    grow_reform_value,
    with_the_laws_dates,
)
from policyengine_core.parameters.operations._parameter_paths import (
    get_uprating_parameter,
)
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_node import LAW_TREE
from policyengine_core.parameters.parameter_paths import find_in_tree

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from policyengine_core.parameters._uprating_rule import HasIndexReadingDay
    from policyengine_core.parameters.parameter_change import ParameterChange
    from policyengine_core.parameters.parameter_node import ParameterNode


def in_index_order(
    changes: Iterable[ParameterChange],
    parameters: Mapping[str, Parameter],
    root: ParameterNode,
    parameter_paths: dict[int, str],
) -> list[ParameterChange]:
    """Return the changes with those to an index before those indexed with it.

    The changes to one parameter keep their order. ``parameters`` holds the parameter
    that each change's path names, and the rest is as in :func:`with_indexed_values`.

    Raises:
        ValueError: An index isn't a parameter, or changes are indexed with each other,
            or one with itself.

    """
    changes_by_path: dict[str, list[ParameterChange]] = {}
    for change in changes:
        changes_by_path.setdefault(change.path, []).append(change)
    indexes = {
        path: [
            parameter_paths.get(id(index), index.name)
            for change in path_changes
            if (index := _named_index(change, parameters[path], root, parameter_paths))
            is not None
        ]
        for path, path_changes in changes_by_path.items()
    }
    try:
        ordered_paths = list(TopologicalSorter(indexes).static_order())
    except CycleError as error:
        refuse(
            "A reform's values are indexed with each other: "
            + " -> ".join(error.args[1])
            + "."
        )
    return [
        change for path in ordered_paths for change in changes_by_path.get(path, ())
    ]


def with_indexed_values(
    change: ParameterChange,
    parameter: Parameter,
    root: ParameterNode,
    parameter_paths: dict[int, str],
    system: HasIndexReadingDay | None,
) -> ParameterChange:
    """Return ``change`` with the values that its ``indexing`` gives after its start.

    Args:
        change: The change, as it is when it has no ``indexing``.
        parameter: The parameter that it changes.
        root: The tree's top node, where the index is looked up. The index's values
            include those that the reform sets.
        parameter_paths: The parameters' paths, which scope the lookup in a cloned
            subtree, as they do for the index that a file names.
        system: The system the tree belongs to, for its ``index_reading_day``.

    Raises:
        ValueError: The index isn't a parameter, or gives the change no values.

    """
    if change.indexing is None:
        return change
    index = _named_index(change, parameter, root, parameter_paths)
    if index is None:
        index = _current_law(parameter, root, change.path)
    else:
        index = with_the_laws_dates(index)
    values = grow_reform_value(
        change.indexing,
        parameter,
        index,
        DatedValue(change.start, change.value),
        FIRST_OF_JANUARY if system is None else system.index_reading_day,
    )
    return dataclasses.replace(
        change,
        _indexed_values=tuple(
            (date, value)
            for date, value in values.items()
            if change.end is None or date <= change.end
        ),
    )


def apply_indexed_change(
    change: ParameterChange,
    parameter: Parameter,
    root: ParameterNode,
    parameter_paths: dict[int, str],
    system: HasIndexReadingDay | None,
) -> None:
    """Apply a reform's change with the later values that its indexing gives.

    :func:`with_indexed_values` says what it takes and refuses.
    """
    change = with_indexed_values(change, parameter, root, parameter_paths, system)
    record = record_of(parameter)
    values = values_after_reform(
        held_values(parameter), [change], parameter_name=parameter.name
    )
    write_reform(
        parameter,
        values,
        held_values(parameter) if record is None else record.without_reform,
        (*parameter.reform_values, change),
        changed_by_steps=record is not None and record.changed_by_steps,
    )
    parameter.mark_as_modified()


def index_changes_again(
    parameter: Parameter,
    root: ParameterNode,
    parameter_paths: dict[int, str],
    system: HasIndexReadingDay | None,
) -> None:
    """Calculate the later values of a parameter's indexed changes again."""
    if all(change.indexing is None for change in parameter.reform_values):
        return
    # As ``Parameter.update`` does. One dated value can be in ``values_list`` and in the
    # law's values from here on, and copies made later would be two.
    take_own_values(parameter)
    changes = tuple(
        with_indexed_values(change, parameter, root, parameter_paths, system)
        for change in parameter.reform_values
    )
    law = values_without_reform(parameter)
    values = values_after_reform(law, changes, parameter_name=parameter.name)
    write_reform(parameter, values, law, changes)
    parameter.mark_as_modified()


def _named_index(
    change: ParameterChange,
    parameter: Parameter,
    root: ParameterNode,
    parameter_paths: dict[int, str],
) -> Parameter | None:
    """Return the index that a change's ``indexing`` names, if it names one."""
    if change.indexing is None or change.indexing.index.parameter == CURRENT_LAW:
        return None
    name = change.indexing.index.parameter
    index = get_uprating_parameter(root, parameter, name, parameter_paths)
    if not isinstance(index, Parameter):
        refuse(f"{change.path} is indexed with '{name}', which is not a parameter.")
    return index


def _current_law(parameter: Parameter, root: ParameterNode, path: str) -> Parameter:
    """Return a parameter with the values that ``parameter`` has in current law."""
    law_tree = root.__dict__.get(LAW_TREE)
    # Not ``get_child``: a reform can add the parameter, at an old path too.
    law = None if law_tree is None else find_in_tree(law_tree, path)
    if isinstance(law, Parameter):
        return copy_with_values(parameter, values_on_the_laws_dates(law))
    without_reform = copy_with_values(parameter, values_without_reform(parameter))
    return with_the_laws_dates(without_reform)
