"""Looking up a parameter in a parameter tree by its dotted name."""

from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_node import ParameterNode
from policyengine_core.parameters.parameter_paths import find_descendant


def get_parameter(root: ParameterNode, parameter: str) -> Parameter:
    """Get a parameter from the tree by name.

    Args:
        root (ParameterNode): The root of the parameter tree. Given a traced
            formula's ``parameters``, an old path gives the parameter as that
            formula sees it, so that its reads are recorded.
        parameter (str): The name of the parameter to get. An old path that the
            country declares gives the parameter's current one.

    Returns:
        Parameter: The parameter.

    Raises:
        ValueError: The tree has no such parameter. It is a
            ``RemovedParameterError``, with the country's message, when the
            country removed it.

    """
    return find_descendant(root, parameter)[0]
