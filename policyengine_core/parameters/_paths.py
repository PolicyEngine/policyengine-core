"""Resolve unusual parameter path segments off the ordinary lookup path."""

from dataclasses import dataclass
from difflib import get_close_matches
from typing import TYPE_CHECKING, Any

from policyengine_core import parameters
from policyengine_core.errors import ParameterPathError

if TYPE_CHECKING:
    from .parameter_node import ParameterNode


def _missing(node: "ParameterNode", path: str, segment: str) -> ParameterPathError:
    children = getattr(node, "children", {})
    matches = get_close_matches(segment.partition("[")[0], children, n=1, cutoff=0.75)
    return ParameterPathError(path, segment, suggestion=matches[0] if matches else None)


def _bracket(node: "ParameterNode", path: str, segment: str) -> "ParameterNode":
    if not segment.endswith("]"):
        raise ParameterPathError(path, segment)
    name, _, token = segment[:-1].partition("[")
    try:
        index = int(token)
    except ValueError:
        detail = f"Expected an integer bracket index in '{segment}'."
    else:
        child = getattr(node, "children", {}).get(name)
        if child is None and name in vars(node).get("_parameter_paths", ()):
            child = _declared(node, name)
        if child is None:
            raise _missing(node, path, segment) from _bracket_cause()
        if not isinstance(child, parameters.ParameterScale):
            detail = f"'{name}' is not a scale."
        else:
            try:
                return child.brackets[index]
            except IndexError:
                detail = f"Bracket index {index} out of range for '{name}'."
    raise ParameterPathError(path, segment, detail=detail) from _bracket_cause()


def _bracket_cause() -> ValueError:
    # Keep the historical cause for consumers that inspect the exception chain.
    return ValueError("Invalid bracket syntax (should be e.g. tax.brackets[3].rate")


class _RemovedParameterError(ValueError, AttributeError):
    """A country has retired the requested parameter."""


@dataclass(frozen=True)
class _Path:
    depth: int
    target: str | None
    message: str | None


def _install_paths(
    root: "ParameterNode",
    aliases: dict[str, str],
    removed: dict[str, str],
    node_type: type["ParameterNode"],
) -> None:
    """Store relative routes so a cloned tree always uses its own parameters."""
    for target in aliases.values():
        root.get_child(target)
    for path in (*aliases, *removed):
        node: Any = root
        parts = path.split(".")
        for depth, part in enumerate(parts):
            # Keep every existing reference and parent link. Ordinary trees
            # retain ParameterNode's native attribute lookup and item behavior.
            if type(node) is parameters.ParameterNode:
                node.__class__ = node_type
            if part in node.children and depth < len(parts) - 1:
                node = node.children[part]
                continue
            routes = vars(node).setdefault("_parameter_paths", {})
            for prefix in parts[depth:-1]:
                routes = routes.setdefault(prefix, {})
            if parts[-1] in routes or (
                depth == len(parts) - 1 and part in node.children
            ):
                message = f"Conflicting parameter path '{path}'."
                raise ValueError(message)
            routes[parts[-1]] = _Path(
                len(parts) - 1, aliases.get(path), removed.get(path)
            )
            break


def _declared(node: "ParameterNode", name: str, instant: str | None = None) -> object:
    """Follow a route only after a real child lookup misses."""
    route = node.__dict__["_parameter_paths"][name]
    if isinstance(route, dict):
        # A former folder no longer exists. Give it a view with no children.
        branch = type(node)(name, data={})
        branch.parent = node
        vars(branch)["_parameter_paths"] = route
        return branch if instant is None else branch(instant)
    if route.message is not None:
        raise _RemovedParameterError(route.message)
    root: Any = node
    for _ in range(route.depth):
        root = root.parent
    if instant is None:
        return root.get_child(route.target)
    # Read through the usual instant cache, including the scale object.
    value: Any = root(instant)
    for part in route.target.split("."):
        key, bracket, index = part.partition("[")
        value = value[key]
        if bracket:
            value = value.brackets[int(index[:-1])]
    return value
