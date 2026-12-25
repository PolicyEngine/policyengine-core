"""Copying a parameter node's metadata to its descendants, when the node asks."""

from policyengine_core._step_timings import _returned_tree, _timed_step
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
    passed_on: dict[int, set[str]] = {}

    for parameter in root.get_descendants():
        if parameter.metadata.get("propagate_metadata_to_children"):
            for descendant in parameter.get_descendants():
                kept = (
                    NOT_WITH_CALCULATED if "calculated" in descendant.metadata else ()
                )
                passed = {
                    key: value
                    for key, value in parameter.metadata.items()
                    if key not in unpropagated_metadata and key not in kept
                }
                received = passed_on.setdefault(id(descendant), set())
                if "calculated" in passed:
                    for key in received.intersection(NOT_WITH_CALCULATED):
                        descendant.metadata.pop(key, None)
                descendant.metadata.update(passed)
                received.update(passed)

    return root
