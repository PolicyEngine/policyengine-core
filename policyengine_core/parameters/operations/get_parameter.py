"""Looking up a parameter in a parameter tree by its dotted name."""

from typing import Any

from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_node import ParameterNode


def get_parameter(root: ParameterNode, parameter: str) -> Parameter:
    """Get a parameter from the tree by name.

    Args:
        root (ParameterNode): The root of the parameter tree.
        parameter (str): The name of the parameter to get.

    Returns:
        Parameter: The parameter.

    """
    # Keep ordinary lookups to one dictionary read per segment. Calling the
    # wrapper's get_child instead would change which path a trace records.
    node: Any = root
    try:
        for name in parameter.split("."):
            if "[" in name:
                break
            node = node.children[name]
        else:
            return node
    except (KeyError, AttributeError):
        pass
    result: Any = ParameterNode.get_child(root, parameter)
    return result
