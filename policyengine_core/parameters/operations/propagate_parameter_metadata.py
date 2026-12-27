"""Copying a parameter node's metadata to its descendants, when the node asks."""

from policyengine_core._step_timings import _returned_tree, _timed_step
from policyengine_core.parameters._direct_edits import (
    GROWTH_SETTINGS,
    keep_own_settings,
)
from policyengine_core.parameters.calculated import NOT_WITH_CALCULATED
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_node import ParameterNode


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
    unpropagated_metadata = ["breakdown", "label", "name", "description"]
    received_keys: dict[int, set[str]] = {}

    for parameter in root.get_descendants():
        if parameter.metadata.get("propagate_metadata_to_children"):
            passed_on = {
                key: value
                for key, value in parameter.metadata.items()
                if key not in unpropagated_metadata
            }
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
