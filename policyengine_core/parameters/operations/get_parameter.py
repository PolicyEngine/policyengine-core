"""Looking up a parameter in a parameter tree by its dotted name."""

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
    node = root
    for segment in parameter.split("."):
        # The error below names the text before a bracket once it is split off.
        name = segment
        try:
            if "[" not in name:
                node = node.children[name]
            else:
                try:
                    name, index = name.split("[")
                    index = int(index[:-1])
                    node = node.children[name].brackets[index]
                except Exception as error:
                    msg = "Invalid bracket syntax (should be e.g. tax.brackets[3].rate"
                    raise ValueError(msg) from error
        except Exception as error:
            msg = f"Could not find the parameter {parameter} (failed at {name})."
            raise ValueError(msg) from error
    return node
