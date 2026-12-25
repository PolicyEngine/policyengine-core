"""Resolve unusual parameter path segments off the ordinary lookup path."""

from difflib import get_close_matches
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .parameter_node import ParameterNode

from policyengine_core.errors import ParameterPathError


def _missing(node: "ParameterNode", path: str, segment: str) -> ParameterPathError:
    children = getattr(node, "children", {})
    matches = get_close_matches(segment, children, n=1, cutoff=0.75)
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
        try:
            child = node.children[name]
        except (KeyError, AttributeError):
            detail = f"No child named '{name}'."
        else:
            try:
                return vars(child)["brackets"][index]
            except KeyError:
                detail = f"'{name}' is not a scale."
            except IndexError:
                detail = f"Bracket index {index} out of range for '{name}'."
    # Keep the historical cause for consumers that inspect the exception chain.
    cause = ValueError("Invalid bracket syntax (should be e.g. tax.brackets[3].rate")
    raise ParameterPathError(path, segment, detail=detail) from cause
