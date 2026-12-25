"""Growing parameters again after a reform has changed the values they grow from."""

from __future__ import annotations

from typing import TYPE_CHECKING

from policyengine_core.parameters._dated_values import is_calculated, same_values
from policyengine_core.parameters._reform_record import leaving_out_reform_values
from policyengine_core.parameters.operations.uprate_parameters import (
    get_parameter_paths,
    get_scoped_uprating_dependency_names,
    get_uprating_dependency_name,
    get_uprating_parameter,
    normalize_uprating_metadata,
    sort_parameters_by_uprating_dependencies,
    uprate_parameter,
)
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.periods import instant

if TYPE_CHECKING:
    from policyengine_core.parameters.parameter_node import ParameterNode


def grow_again(
    root: ParameterNode, law_edited: set[str], value_changed: set[str]
) -> set[str]:
    """Grow the parameters whose law values or whose index a reform changed.

    A change to a grown parameter itself needs no new growth: outside the
    change's dates the parameter keeps the law's grown values.

    :param root: The tree's top node.
    :param law_edited: The paths of the parameters whose own law values or
        growth metadata the reform changed, or which it added.
    :param value_changed: The paths of the parameters with a changed value.
    :returns: The paths of the parameters whose grown values changed.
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
        return set()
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
            parameter.values_list = _values_growth_starts_from(parameter)
            uprate_parameter(parameter, root, paths)
        if not same_values(parameter.values_list, earlier_values):
            value_changed.add(path)
            grown.add(path)
    return grown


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


def _values_growth_starts_from(parameter: Parameter) -> list:
    """Return the parameter's dated values without those that growth added."""
    stated = [value for value in parameter.values_list if not is_calculated(value)]
    last_date = max(
        (value.instant_str for value in stated if value.value is not None),
        default="",
    )
    if not parameter.interpolated:
        # These two settings can place growth between two law values, where an
        # interpolated parameter has its interpolated values.
        meta = normalize_uprating_metadata(parameter.metadata["uprating"])
        cadence = meta.get("at_defined_interval") or {}
        for setting in (meta.get("start_instant"), cadence.get("effective")):
            if setting is not None:
                last_date = min(last_date, str(instant(setting)))
    return [
        value
        for value in parameter.values_list
        if not is_calculated(value) or value.instant_str <= last_date
    ]
