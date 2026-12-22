"""Adding linearly interpolated values between the dated values of parameters.

Only parameters with ``interpolation`` metadata get values, at each step of its
``interval`` between two dated values.
"""

from policyengine_core._step_timings import _returned_tree, _timed_step
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_at_instant import (
    ParameterAtInstant,
)
from policyengine_core.parameters.parameter_node import ParameterNode
from policyengine_core.periods import instant


@_timed_step(counted_tree=_returned_tree)
def interpolate_parameters(root: ParameterNode) -> ParameterNode:
    """Interpolates parameters according to their metadata.

    Each parameter interpolates once, however many times this runs. To
    interpolate one again, set its ``interpolated`` attribute to ``False`` and
    give it ``interpolation`` metadata without a true ``completed`` key.

    Args:
        root (ParameterNode): The root of the parameter tree.

    Returns:
        ParameterNode: The same root, with interpolation applied to descendants.

    """
    for parameter in root.get_descendants():
        if isinstance(parameter, Parameter):
            if (
                "interpolation" in parameter.metadata
                and not parameter.interpolated
                # Core no longer writes this key, but a tree pickled by an
                # older Core has it, and so can metadata written by hand.
                and not parameter.metadata["interpolation"].get("completed", False)
            ):
                interpolated_entries = []
                for i in range(len(parameter.values_list) - 1):
                    # For each gap in parameter values
                    # A null value ends the parameter, so there is nothing to
                    # interpolate into or out of it.
                    if (
                        parameter.values_list[::-1][i].value is None
                        or parameter.values_list[::-1][i + 1].value is None
                    ):
                        continue
                    start = instant(parameter.values_list[::-1][i].instant_str)
                    num_intervals = 1
                    # Find the number of intervals to fill, up to the next value
                    interval_size = parameter.metadata["interpolation"]["interval"]
                    end_date = parameter.values_list[::-1][i + 1].instant_str
                    while str(start.offset(num_intervals, interval_size)) < end_date:
                        num_intervals += 1
                    # Interpolate in each interval
                    for j in range(1, num_intervals):
                        start_str = str(
                            start.offset(
                                j,
                                parameter.metadata["interpolation"]["interval"],
                            )
                        )
                        start_value = parameter.values_list[::-1][i].value
                        end_value = parameter.values_list[::-1][i + 1].value
                        new_value = (
                            start_value + (end_value - start_value) * j / num_intervals
                        )
                        interpolated_entries += [
                            ParameterAtInstant(
                                parameter.name, start_str, data=new_value
                            )
                        ]
                for entry in interpolated_entries:
                    parameter.values_list.append(entry)
                parameter.values_list.sort(key=lambda x: x.instant_str, reverse=True)
                # Mark the parameter, not its ``interpolation`` dict. Its clones
                # and every parameter under a propagating node share that dict,
                # and propagating metadata again replaces this parameter's.
                parameter.interpolated = True
    return root
