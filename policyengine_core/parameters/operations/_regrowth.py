"""Growing parameters again after a reform has changed the values they grow from."""

from __future__ import annotations

from typing import TYPE_CHECKING

from policyengine_core.parameters._dated_values import (
    ends_with_copied_value,
    same_values,
    without_copied_values,
)
from policyengine_core.parameters._reform_record import (
    held_values,
    leaving_out_reform_values,
    set_values,
    values_without_reform,
)
from policyengine_core.parameters.growth import (
    dependency_names,
    follows_own_changes,
    has_calculated_values,
    sort_parameters_by_uprating_dependencies,
)
from policyengine_core.parameters.operations._parameter_paths import (
    get_parameter_paths,
    get_scoped_uprating_dependency_names,
    get_uprating_parameter,
)
from policyengine_core.parameters.operations.uprate_parameters import grow_parameter
from policyengine_core.parameters.parameter import Parameter

if TYPE_CHECKING:
    from collections.abc import Iterable

    from policyengine_core.parameters._uprating_rule import HasIndexReadingDay
    from policyengine_core.parameters.parameter_node import ParameterNode


def grow_again(
    root: ParameterNode,
    law_edited: set[str],
    value_changed: set[str],
    system: HasIndexReadingDay | None = None,
    *,
    passes_on_covered_growth: bool = False,
) -> tuple[set[str], set[str]]:
    """Give the values that growth, a function or indexing gives after a reform.

    These parameters get them again: those whose own law values or growth metadata the
    reform changed, those that use a parameter with a changed value, and, with a
    changed value of their own, those that a function calculates or whose change is
    indexed. For any other parameter a change needs no new growth: outside the
    change's dates it keeps the law's grown values.

    :param root: The tree's top node.
    :param law_edited: The paths of the parameters whose own law values or
        growth metadata the reform changed, or which it added.
    :param value_changed: The paths of the parameters with a changed value.
    :param system: The system the tree belongs to, for its ``index_reading_day``.
    :param passes_on_covered_growth: Whether a parameter also counts as changed when
        a reform's own change covers all of its new growth. What grows from it then
        gets that growth's dates, as it does where the reform's values aren't the
        law's own (see ``values_on_the_laws_dates``).
    :returns: The paths of the parameters whose values this changed, and of those
        whose first value has to be copied to the first instant again.
    """
    paths = get_parameter_paths(root)
    members = [m for m in root.get_descendants() if isinstance(m, Parameter)]
    growing = growing_parameters_reached(members, law_edited, value_changed, paths)
    if not growing:
        return set(), set()
    value_changed = set(value_changed)
    grown: set[str] = set()
    to_copy_back: set[str] = set()
    # What a parameter uses comes before it.
    for parameter in sort_parameters_by_uprating_dependencies(growing, paths):
        path = paths.get(id(parameter), parameter.name)
        if not (
            path in law_edited
            or value_changed.intersection(_paths_used(root, parameter, paths))
            or (path in value_changed and follows_own_changes(parameter))
        ):
            continue
        # The law's parameters grew before their first values were copied.
        if ends_with_copied_value(values_without_reform(parameter)):
            with leaving_out_reform_values(parameter):
                set_values(parameter, without_copied_values(held_values(parameter)))
            to_copy_back.add(path)
        earlier_values = list(held_values(parameter))
        earlier_law = list(values_without_reform(parameter))
        grow_parameter(parameter, root, paths, system, again=True)
        if not same_values(held_values(parameter), earlier_values) or (
            passes_on_covered_growth
            and not same_values(values_without_reform(parameter), earlier_law)
        ):
            value_changed.add(path)
            grown.add(path)
    return grown, to_copy_back


def growing_parameters_reached(
    parameters: Iterable[Parameter],
    law_edited: set[str],
    value_changed: set[str],
    paths: dict[int, str],
) -> list[Parameter]:
    """Return every growing, calculated or indexed parameter, if a change reaches any.

    The list is empty if none of them has to get its values again. ``parameters``
    are all of the tree's, ``paths`` gives each one's path by its ``id``, and the
    other arguments are :func:`grow_again`'s.
    """
    growing = [
        parameter for parameter in parameters if has_calculated_values(parameter)
    ]
    is_reached = any(
        paths.get(id(parameter)) in law_edited
        or value_changed.intersection(_names_used(parameter, paths))
        or (
            paths.get(id(parameter)) in value_changed and follows_own_changes(parameter)
        )
        for parameter in growing
    )
    return growing if is_reached else []


def _names_used(parameter: Parameter, paths: dict[int, str]) -> list[str]:
    """Return each name that what the parameter uses can be found by."""
    return [
        scoped_name
        for name in dependency_names(parameter)
        for scoped_name in get_scoped_uprating_dependency_names(parameter, name, paths)
    ]


def _paths_used(
    root: ParameterNode, parameter: Parameter, paths: dict[int, str]
) -> list[str | None]:
    """Return the paths of the parameters that the parameter uses."""
    return [
        paths.get(id(get_uprating_parameter(root, parameter, name, paths)))
        for name in dependency_names(parameter)
    ]
