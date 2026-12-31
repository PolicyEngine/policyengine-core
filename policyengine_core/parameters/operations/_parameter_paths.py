"""The paths of the parameters in a tree, and the lookup of an index by its path.

A parameter's path differs from its name in a subtree cloned to another place. An
index is then looked up in the cloned subtree first.
"""

from policyengine_core.parameters.operations.get_parameter import get_parameter
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_node import ParameterNode
from policyengine_core.parameters.parameter_paths import current_path_for


def get_parameter_paths(root: ParameterNode) -> dict[int, str]:
    """Return the dotted path from ``root`` of each parameter under it.

    The dictionary's keys are the parameters' ``id`` values. The paths of a scale's
    bracket's parameters start ``<scale path>[<index>]``. A parameter's path differs
    from its ``name`` when its subtree was cloned to another place, as in a
    ``baseline`` copy that a country package adds to its parameters.
    """
    return {id(parameter): path for path, parameter in list_parameters(root)}


def list_parameters(root: ParameterNode) -> list[tuple[str, Parameter]]:
    """Return each parameter under ``root``, after its path from there."""
    found: list[tuple[str, Parameter]] = []

    def visit_parameter_node(node: ParameterNode, path: str) -> None:
        for child_name, child in node.children.items():
            child_path = f"{path}.{child_name}" if path else child_name
            visit_child(child, child_path)

    def visit_child(child: object, path: str) -> None:
        if isinstance(child, Parameter):
            found.append((path, child))
        elif isinstance(child, ParameterNode):
            visit_parameter_node(child, path)
        else:
            brackets = getattr(child, "brackets", None)
            if brackets is not None:
                for index, bracket in enumerate(brackets):
                    visit_parameter_node(bracket, f"{path}[{index}]")

    visit_parameter_node(root, "")
    return found


def parameters_by_path(root: ParameterNode) -> dict[str, Parameter]:
    """Return each parameter that the tree lists as a descendant, by its path."""
    paths = get_parameter_paths(root)
    return {
        paths[id(parameter)]: parameter
        for parameter in root.get_descendants()
        if isinstance(parameter, Parameter) and id(parameter) in paths
    }


def join_parameter_path(prefix: str, suffix: str) -> str:
    """Join two dotted paths with a dot, or return one of them if the other is empty."""
    if not prefix:
        return suffix
    if not suffix:
        return prefix
    return f"{prefix}.{suffix}"


def get_parameter_scope_prefixes(
    parameter: Parameter,
    parameter_paths: dict[int, str],
) -> tuple[str, str] | None:
    """Return the different starts of a parameter's name and of its path.

    The parameter's ``name`` and its path in ``parameter_paths`` lose their
    longest common ending: a parameter named ``a.b.rate`` at the path ``x.b.rate``
    gives ``("a", "x")``. Returns ``None`` when the parameter has no path, its path
    is its name, or the two have different last parts.
    """
    parameter_path = parameter_paths.get(id(parameter))
    if parameter_path is None or parameter_path == parameter.name:
        return None
    parameter_name_parts = parameter.name.split(".")
    parameter_path_parts = parameter_path.split(".")
    common_suffix_length = 0
    max_common_suffix_length = min(
        len(parameter_name_parts),
        len(parameter_path_parts),
    )
    while (
        common_suffix_length < max_common_suffix_length
        and parameter_name_parts[-common_suffix_length - 1]
        == parameter_path_parts[-common_suffix_length - 1]
    ):
        common_suffix_length += 1
    if common_suffix_length == 0:
        return None
    original_prefix = ".".join(parameter_name_parts[:-common_suffix_length])
    current_prefix = ".".join(parameter_path_parts[:-common_suffix_length])
    return original_prefix, current_prefix


def map_original_parameter_path(
    parameter_path: str,
    original_prefix: str,
    current_prefix: str,
) -> str | None:
    """Move ``parameter_path`` from under ``original_prefix`` to ``current_prefix``.

    Returns ``None`` when the path is neither ``original_prefix`` nor under it. An
    empty ``original_prefix`` puts ``current_prefix`` in front of any path.
    """
    if not original_prefix:
        return join_parameter_path(current_prefix, parameter_path)
    if parameter_path == original_prefix:
        return current_prefix
    original_prefix_with_separator = f"{original_prefix}."
    if parameter_path.startswith(original_prefix_with_separator):
        return join_parameter_path(
            current_prefix,
            parameter_path[len(original_prefix_with_separator) :],
        )
    return None


def get_scoped_uprating_dependency_names(
    parameter: Parameter,
    dependency_name: str,
    parameter_paths: dict[int, str],
) -> list[str]:
    """Return the names to look the index ``dependency_name`` up by, in order.

    For a parameter whose path differs from its name, as in a cloned subtree, the
    first name is ``dependency_name`` moved the way the parameter's name was (see
    ``get_parameter_scope_prefixes``), when that applies. The last name is
    ``dependency_name`` itself, or its current path when it is an old one that
    the country declares.
    """
    dependency_name = current_path_for(parameter, dependency_name)
    parameter_path = parameter_paths.get(id(parameter))
    if parameter_path is None or parameter_path == parameter.name:
        return [dependency_name]

    dependency_names = []

    def add_dependency_name(candidate: str | None) -> None:
        if candidate and candidate not in dependency_names:
            dependency_names.append(candidate)

    scope_prefixes = get_parameter_scope_prefixes(parameter, parameter_paths)
    if scope_prefixes is not None:
        original_prefix, current_prefix = scope_prefixes
        add_dependency_name(
            map_original_parameter_path(
                dependency_name,
                original_prefix,
                current_prefix,
            )
        )

    add_dependency_name(dependency_name)
    return dependency_names


def get_parameter_lookup_names(
    parameter: Parameter,
    parameter_paths: dict[int, str],
) -> set[str]:
    """Return the set of names that ``parameter`` is found by as another's index.

    The set holds one name: the parameter's path in ``parameter_paths``, or its
    ``name`` when it has no path.
    """
    parameter_path = parameter_paths.get(id(parameter))
    if parameter_path is None:
        return {parameter.name}
    return {parameter_path}


def get_uprating_parameter(
    root: ParameterNode,
    parameter: Parameter,
    dependency_name: str,
    parameter_paths: dict[int, str],
) -> Parameter:
    """Return the index parameter that ``parameter`` is uprated by.

    Tries the names ``get_scoped_uprating_dependency_names`` gives, in order. If
    none is found, looks ``dependency_name`` up once more, so that ``get_parameter``
    raises its ``ValueError``.
    """
    for scoped_dependency_name in get_scoped_uprating_dependency_names(
        parameter,
        dependency_name,
        parameter_paths,
    ):
        try:
            return get_parameter(root, scoped_dependency_name)
        except ValueError:
            continue
    return get_parameter(root, dependency_name)
