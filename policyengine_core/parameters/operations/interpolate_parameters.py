"""Adding linearly interpolated values between the dated values of parameters.

Only parameters with ``interpolation`` metadata get values, at each step of its
``interval`` between two dated values.
"""

import itertools

from policyengine_core._step_timings import _returned_tree, _timed_step
from policyengine_core.parameters._reform_record import (
    held_values,
    leaving_out_reform_values,
)
from policyengine_core.parameters._tree_state import raise_tree_version
from policyengine_core.parameters.parameter import Parameter
from policyengine_core.parameters.parameter_at_instant import (
    ParameterAtInstant,
)
from policyengine_core.parameters.parameter_node import ParameterNode
from policyengine_core.parameters.value_sources import ValueSource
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
        if isinstance(parameter, Parameter) and waits_for_interpolation(parameter):
            # A reform's values are neither ends nor points of a gap: its
            # changes apply on top of the law's interpolated values.
            with leaving_out_reform_values(parameter):
                fill_gaps(parameter)
            # Mark the parameter, not its ``interpolation`` dict. Its clones
            # and every parameter under a propagating node share that dict,
            # and propagating metadata again replaces this parameter's.
            parameter.interpolated = True
    # The values were added to the lists in place.
    raise_tree_version(root)
    return root


def waits_for_interpolation(parameter: Parameter) -> bool:
    """Whether the metadata asks for values that the parameter hasn't been given."""
    return (
        "interpolation" in parameter.metadata
        and not parameter.interpolated
        # Core no longer writes this key, but a tree pickled by an
        # older Core has it, and so can metadata written by hand.
        and not parameter.metadata["interpolation"].get("completed", False)
    )


def fill_gaps(parameter: Parameter) -> None:
    """Add a value at each step of the interval between two dated values."""
    interval_size = parameter.metadata["interpolation"]["interval"]
    values = held_values(parameter)
    oldest_first = values[::-1]
    interpolated_entries = []
    for earlier, later in itertools.pairwise(oldest_first):
        # A null value ends the parameter, so there is nothing to interpolate
        # into or out of it.
        if earlier.value is None or later.value is None:
            continue
        start = instant(earlier.instant_str)
        num_intervals = 1
        # Find the number of intervals to fill, up to the next value
        while str(start.offset(num_intervals, interval_size)) < later.instant_str:
            num_intervals += 1
        # Interpolate in each interval
        for interval in range(1, num_intervals):
            new_value = (
                earlier.value + (later.value - earlier.value) * interval / num_intervals
            )
            entry = ParameterAtInstant(
                parameter.name,
                str(start.offset(interval, interval_size)),
                data=new_value,
            )
            entry.source = ValueSource.CALCULATED
            interpolated_entries.append(entry)
    values.extend(interpolated_entries)
    values.sort(key=lambda x: x.instant_str, reverse=True)
