"""Looking up a parameter in a parameter tree by its dotted name."""

from typing import cast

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
    return cast("Parameter", root.get_child(parameter))
