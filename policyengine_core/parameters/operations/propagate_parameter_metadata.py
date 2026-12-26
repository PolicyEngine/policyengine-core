"""Copying a parameter node's metadata to its descendants, when the node asks."""

from policyengine_core._step_timings import _returned_tree, _timed_step
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_node import ParameterNode

_LOCAL_KEYS = frozenset(
    {"breakdown", "label", "name", "description", "propagate_metadata_exclude"}
)


def _inherited_metadata(metadata: dict) -> dict:
    excluded = _LOCAL_KEYS.union(metadata.get("propagate_metadata_exclude", ()))
    return {key: value for key, value in metadata.items() if key not in excluded}


@_timed_step(counted_tree=_returned_tree)
def propagate_parameter_metadata(root: ParameterNode) -> ParameterNode:
    """Pass parameter metadata to descendents where this is specified.

    A node passes its metadata on when it has a true
    ``propagate_metadata_to_children`` key. Only ``root``'s descendants are
    checked: ``root`` itself never passes its metadata on. The ``breakdown``,
    ``label``, ``name`` and ``description`` metadata stay local, as do keys in
    ``propagate_metadata_exclude`` and the list itself.

    Args:
        root (ParameterNode): The root node.

    Returns:
        ParameterNode: The edited parameter root.

    """
    for parameter in root.get_descendants():
        if parameter.metadata.get("propagate_metadata_to_children"):
            inherited = None
            for descendant in parameter.get_descendants():
                if inherited is None:
                    inherited = _inherited_metadata(parameter.metadata)
                descendant.metadata.update(inherited)

    return root
