"""Copying a parameter node's metadata to its descendants, when the node asks."""

from typing import TYPE_CHECKING, Any

from policyengine_core._step_timings import _returned_tree, _timed_step
from policyengine_core.parameters._direct_edits import (
    GROWTH_SETTINGS,
    keep_own_settings,
)
from policyengine_core.parameters.calculated import NOT_WITH_CALCULATED
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_node import ParameterNode

if TYPE_CHECKING:
    from collections.abc import Iterable

    from policyengine_core.parameters._direct_edits import TreeMember

_KEPT_BY_A_NODE = ("breakdown", "label", "name", "description")


def _passed_on_metadata(member: "TreeMember") -> dict[str, Any]:
    """Return the metadata that a member passes on, which is empty if it passes none."""
    if not member.metadata.get("propagate_metadata_to_children"):
        return {}
    return {
        key: value
        for key, value in member.metadata.items()
        if key not in _KEPT_BY_A_NODE
    }


def is_same_metadata(first: object, second: object) -> bool:
    """Whether two metadata values, or dictionaries of them, are one object or equal.

    A country's step can set an array, which has no single truth value when it is
    compared. Two of them count as different.
    """
    if first is second:
        return True
    try:
        return bool(first == second)
    except ValueError:
        return False


def passed_its_metadata_on(
    node: "TreeMember", members_below: "Iterable[TreeMember]"
) -> bool:
    """Whether the members directly below a node have the metadata it passes on.

    A node passes the key that asks for it on too. So if this holds for every node of
    a tree, :func:`propagate_parameter_metadata` would change nothing in it.
    """
    passed_on = _passed_on_metadata(node)
    if not passed_on:
        return True
    return all(
        key in member.metadata and is_same_metadata(member.metadata[key], value)
        for member in members_below
        for key, value in passed_on.items()
        if not (key in NOT_WITH_CALCULATED and "calculated" in member.metadata)
    )


@_timed_step(counted_tree=_returned_tree)
def propagate_parameter_metadata(root: ParameterNode) -> ParameterNode:
    """Pass parameter metadata to descendents where this is specified.

    A node passes its metadata on when it has a true
    ``propagate_metadata_to_children`` key. Only ``root``'s descendants are
    checked: ``root`` itself never passes its metadata on. The ``breakdown``,
    ``label``, ``name`` and ``description`` metadata are not passed on. Nor are
    ``uprating`` and ``interpolation`` to a parameter with ``calculated`` metadata,
    whose function gives it its values. A node's ``calculated`` metadata takes the
    place of those that a node around it passed on.

    Args:
        root (ParameterNode): The root node.

    Returns:
        ParameterNode: The edited parameter root.

    """
    received_keys: dict[int, set[str]] = {}

    for parameter in root.get_descendants():
        passed_on = _passed_on_metadata(parameter)
        if passed_on:
            changes_growth = any(setting in passed_on for setting in GROWTH_SETTINGS)
            for descendant in parameter.get_descendants():
                if changes_growth:
                    keep_own_settings(descendant)
                kept = (
                    NOT_WITH_CALCULATED if "calculated" in descendant.metadata else ()
                )
                received = received_keys.setdefault(id(descendant), set())
                if "calculated" in passed_on:
                    for key in received.intersection(NOT_WITH_CALCULATED):
                        descendant.metadata.pop(key, None)
                for key, value in passed_on.items():
                    if key not in kept:
                        descendant.metadata[key] = value
                        received.add(key)

    return root
