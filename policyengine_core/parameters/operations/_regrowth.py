"""Growing parameters again after a reform has changed the values they grow from."""

from __future__ import annotations

from typing import TYPE_CHECKING

from policyengine_core.parameters._dated_values import (
    ends_with_copied_value,
    is_stated,
    same_values,
    without_copied_values,
)
from policyengine_core.parameters._reform_record import (
    leaving_out_reform_values,
    values_without_reform,
)
from policyengine_core.parameters.operations.interpolate_parameters import fill_gaps
from policyengine_core.parameters.operations.uprate_parameters import (
    get_parameter_paths,
    get_scoped_uprating_dependency_names,
    get_uprating_dependency_name,
    get_uprating_parameter,
    sort_parameters_by_uprating_dependencies,
    uprate_parameter,
)
from policyengine_core.parameters.parameter import Parameter

if TYPE_CHECKING:
    from policyengine_core.parameters.parameter_node import ParameterNode


def grow_again(
    root: ParameterNode, law_edited: set[str], value_changed: set[str]
) -> tuple[set[str], set[str]]:
    """Grow the parameters whose law values or whose index a reform changed.

    A change to a grown parameter itself needs no new growth: outside the
    change's dates the parameter keeps the law's grown values.

    :param root: The tree's top node.
    :param law_edited: The paths of the parameters whose own law values or
        growth metadata the reform changed, or which it added.
    :param value_changed: The paths of the parameters with a changed value.
    :returns: The paths of the parameters whose grown values changed, and of
        those whose first value has to be copied to the first instant again.
    """
    paths = get_parameter_paths(root)
    growing = [
        parameter
        for parameter in root.get_descendants()
        if isinstance(parameter, Parameter)
        and parameter.metadata.get("uprating") is not None
    ]
    if not any(
        paths.get(id(parameter)) in law_edited
        or value_changed.intersection(_index_names(parameter, paths))
        for parameter in growing
    ):
        return set(), set()
    to_copy_back = _drop_copied_values(root, growing, paths)
    value_changed = set(value_changed)
    grown: set[str] = set()
    # An index comes before the parameters that grow with it.
    for parameter in sort_parameters_by_uprating_dependencies(growing, paths):
        path = paths.get(id(parameter), parameter.name)
        if path not in law_edited and not _index_changed(
            root, parameter, paths, value_changed
        ):
            continue
        earlier_values = list(parameter.values_list)
        with leaving_out_reform_values(parameter):
            _drop_calculated_values(parameter)
            uprate_parameter(parameter, root, paths)
        if not same_values(parameter.values_list, earlier_values):
            value_changed.add(path)
            grown.add(path)
    return grown, to_copy_back


def _index_names(parameter: Parameter, paths: dict[int, str]) -> list[str]:
    index_name = get_uprating_dependency_name(parameter)
    if index_name is None:
        return []
    return get_scoped_uprating_dependency_names(parameter, index_name, paths)


def _index_changed(
    root: ParameterNode,
    parameter: Parameter,
    paths: dict[int, str],
    value_changed: set[str],
) -> bool:
    index_name = get_uprating_dependency_name(parameter)
    if index_name is None:
        return False
    index = get_uprating_parameter(root, parameter, index_name, paths)
    return paths.get(id(index)) in value_changed


def _drop_calculated_values(parameter: Parameter) -> None:
    """Go back to what the parameter held before it first grew."""
    parameter.values_list = [
        value for value in parameter.values_list if is_stated(value)
    ]
    if parameter.interpolated:
        fill_gaps(parameter)


def _drop_copied_values(
    root: ParameterNode, growing: list[Parameter], paths: dict[int, str]
) -> set[str]:
    """Take out the values copied to the first instant, and return their paths.

    The law's parameters grew before their first values were copied, so growth
    starts without the copies again: those of the growing parameters, and those
    of their indexes.
    """
    indexes = [
        get_uprating_parameter(root, parameter, index_name, paths)
        for parameter in growing
        if (index_name := get_uprating_dependency_name(parameter)) is not None
    ]
    changed_paths = set()
    for parameter in (*growing, *indexes):
        if ends_with_copied_value(values_without_reform(parameter)):
            with leaving_out_reform_values(parameter):
                parameter.values_list = without_copied_values(parameter.values_list)
            changed_paths.add(paths.get(id(parameter), parameter.name))
    return changed_paths
