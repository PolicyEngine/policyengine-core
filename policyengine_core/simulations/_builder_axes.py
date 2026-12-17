"""The part of ``SimulationBuilder`` that expands a situation along its axes."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from policyengine_core import periods
from policyengine_core.errors import SituationParsingError
from policyengine_core.simulations._builder_entities import _BuilderState
from policyengine_core.variables import Variable


def _axis_flags(variable: Variable, values: ArrayLike) -> np.ndarray:
    try:
        return variable.parse_boolean_input(values)
    except ValueError as error:
        raise SituationParsingError(["axes", variable.name], str(error)) from error


def _axis_values(
    variable: Variable, axis: dict, count: int, mesh: np.ndarray | None = None
) -> np.ndarray:
    """Validate flags before the axis buffer can cast them to bool."""
    start = axis["min"]
    stop = axis.get("max", start) if count == 1 else axis["max"]
    if variable.value_type is bool:
        # Preserve numeric endpoints: an axis from -1 to 1 crosses zero.
        flags = _axis_flags(variable, [start, stop])
        start, stop = (
            x[()] if isinstance(x, np.ndarray) and x.ndim == 0 else x
            for x in (start, stop)
        )
        if isinstance(start, (str, bytes, np.bool_)):
            start = int(flags[0])
        if isinstance(stop, (str, bytes, np.bool_)):
            stop = int(flags[1])
    if mesh is None:
        values = np.linspace(start, stop, num=count)
    elif count == 1:
        values = np.asarray(start)
    else:
        values = start + mesh.ravel() * (stop - start) / (count - 1)
    return _axis_flags(variable, values) if variable.value_type is bool else values


class _AxisExpansion(_BuilderState):
    """Add axes, and repeat the situation's entities and inputs along them."""

    def add_parallel_axis(self, axis):
        # All parallel axes have the same count and entity.
        # Search for a compatible axis, if none exists, error out
        self.axes[0].append(axis)

    def add_perpendicular_axis(self, axis):
        # This adds an axis perpendicular to all previous dimensions
        self.axes.append([axis])

    def _axis_target(self, axis: dict[str, Any]) -> tuple[str, str, int]:
        period = axis.get("period")
        if period is None:
            period = self.default_period
        return axis["name"], str(periods.period(period)), axis.get("index", 0)

    def expand_axes(self):
        # This method should be idempotent & allow change in axes
        perpendicular_dimensions = self.axes

        seen: dict[tuple[str, str, int], str] = {}
        cell_count = 1
        for group, parallel_axes in enumerate(perpendicular_dimensions):
            cell_count *= parallel_axes[0]["count"]
            for position, axis in enumerate(parallel_axes):
                target = self._axis_target(axis)
                location = f"group {group}, position {position}"
                if target in seen:
                    name, period, index = target
                    message = (
                        f"Duplicate axes for {name}, period {period}, index {index} "
                        f"at {seen[target]} and {location}."
                    )
                    raise ValueError(message)
                seen[target] = location

        # Scale the "prototype" situation, repeating it cell_count times
        for entity_name in self.entity_counts.keys():
            # Adjust counts
            self.axes_entity_counts[entity_name] = (
                self.get_count(entity_name) * cell_count
            )
            # Adjust ids
            original_ids = self.get_ids(entity_name) * cell_count
            # indices should be [0, 0, 0, 1, 1, 1, 2, 2, 2, ...] where each number is repeated axis_entity_count times
            indices = np.repeat(
                np.arange(0, cell_count), self.entity_counts[entity_name]
            )
            adjusted_ids = [id + str(ix) for id, ix in zip(original_ids, indices)]
            self.axes_entity_ids[entity_name] = adjusted_ids
            # Adjust roles
            original_roles = self.get_roles(entity_name)
            adjusted_roles = np.repeat(original_roles, cell_count)
            self.axes_roles[entity_name] = adjusted_roles
            # Adjust memberships, for group entities only
            if entity_name != self.persons_plural:
                original_memberships = self.get_memberships(entity_name)
                # repeat membership, e.g. [1, 0] -> [1, 0, 1, 0, ...]
                repeated_memberships = np.tile(original_memberships, cell_count)
                indices = (
                    np.repeat(np.arange(0, cell_count), len(original_memberships))
                    * self.entity_counts[entity_name]
                )
                adjusted_memberships = (
                    np.array(repeated_memberships) + indices
                ).tolist()
                self.axes_memberships[entity_name] = adjusted_memberships

        # Now generate input values along the specified axes
        # TODO - factor out the common logic here
        if len(self.axes) == 1 and len(self.axes[0]):
            parallel_axes = self.axes[0]
            first_axis = parallel_axes[0]
            axis_count: int = first_axis["count"]
            axis_entity = self.get_variable_entity(first_axis["name"])
            axis_entity_step_size = self.entity_counts[axis_entity.plural]
            # Distribute values along axes
            for axis in parallel_axes:
                axis_name, axis_period, axis_index = self._axis_target(axis)
                variable = axis_entity.get_variable(axis_name)
                array = self.get_input(axis_name, axis_period)
                if array is None:
                    array = variable.default_array(axis_count * axis_entity_step_size)
                elif array.size == axis_entity_step_size:
                    array = np.tile(array, axis_count)
                array[axis_index::axis_entity_step_size] = _axis_values(
                    variable, axis, axis_count
                )
                # Set input
                self.input_buffer[axis_name][axis_period] = array
        else:
            first_axes_count: list[int] = (
                parallel_axes[0]["count"] for parallel_axes in self.axes
            )
            axes_linspaces = [
                np.linspace(0, axis_count - 1, num=axis_count)
                for axis_count in first_axes_count
            ]
            axes_meshes = np.meshgrid(*axes_linspaces)
            for parallel_axes, mesh in zip(self.axes, axes_meshes):
                first_axis = parallel_axes[0]
                axis_count = first_axis["count"]
                axis_entity = self.get_variable_entity(first_axis["name"])
                axis_entity_step_size = self.entity_counts[axis_entity.plural]
                # Distribute values along the grid
                for axis in parallel_axes:
                    axis_name, axis_period, axis_index = self._axis_target(axis)
                    variable = axis_entity.get_variable(axis_name)
                    array = self.get_input(axis_name, axis_period)
                    if array is None:
                        array = variable.default_array(
                            cell_count * axis_entity_step_size
                        )
                    elif array.size == axis_entity_step_size:
                        array = np.tile(array, cell_count)
                    array[axis_index::axis_entity_step_size] = _axis_values(
                        variable, axis, axis_count, mesh
                    )
                    self.input_buffer[axis_name][axis_period] = array

        self.has_axes = True
