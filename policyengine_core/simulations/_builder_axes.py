"""The part of ``SimulationBuilder`` that expands a situation along its axes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from policyengine_core.errors import SituationParsingError
from policyengine_core.simulations._builder_entities import (
    _buffer_input,
    _BuilderState,
    _input_key,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.variables import Variable


def _axis_flags(variable: Variable, values: ArrayLike) -> np.ndarray:
    try:
        return variable.parse_boolean_input(values)
    except ValueError as error:
        raise SituationParsingError(["axes", variable.name], str(error)) from error


def _axis_bounds(
    variable: Variable, axis: dict, count: int, period: str
) -> tuple[Any, Any]:
    """Validate both bounds before expanding any population or input."""
    start = axis["min"]
    stop = axis.get("max", start) if count == 1 else axis["max"]
    if variable.value_type is bool:
        # Preserve numeric endpoints: an axis from -1 to 1 crosses zero.
        flags = []
        for bound, value in (("min", start), ("max", stop)):
            try:
                # Wrapping a masked array in a list can expose its data.
                flags.append(variable.parse_boolean_input(value))
            except ValueError as error:
                message = f"{bound} in {period}: {error} Use true or false."
                raise SituationParsingError(["axes", variable.name], message) from error
        start, stop = (
            x[()] if isinstance(x, np.ndarray) and x.ndim == 0 else x
            for x in (start, stop)
        )
        if isinstance(start, (str, bytes, np.bool_)):
            start = int(flags[0])
        if isinstance(stop, (str, bytes, np.bool_)):
            stop = int(flags[1])
    return start, stop


def _axis_values(
    variable: Variable, axis: dict, count: int, mesh: np.ndarray | None = None
) -> np.ndarray:
    start, stop = axis["min"], axis["max"]
    if mesh is None:
        values = np.linspace(start, stop, num=count)
    elif count == 1:
        values = np.asarray(start)
    else:
        values = start + mesh.ravel() * (stop - start) / (count - 1)
    return _axis_flags(variable, values) if variable.value_type is bool else values


def _axis_row(index: int | None, size: int, count: int) -> int | None:
    """Return the record that an axis changes in every cell, if there is one.

    An index such as -1 changes only the last cell, or none.
    """
    first = slice(index, None).indices(size)[0]
    return first if first < count else None


class _AxisExpansion(_BuilderState):
    """Add axes, and repeat the situation's entities and inputs along them."""

    def add_parallel_axis(self, axis: dict[str, Any]) -> None:
        """Append ``axis`` to the first group of axes, which change in step.

        Axes in one group share the count of the group's first axis.
        """
        # Parallel axes move in step, so they share a count. Each one changes a
        # variable of its own entity.
        self.axes[0].append(axis)

    def add_perpendicular_axis(self, axis: dict[str, Any]) -> None:
        """Add ``axis`` as a new group of axes, a dimension of its own."""
        # This adds an axis perpendicular to all previous dimensions
        self.axes.append([axis])

    def _axis_target(self, axis: dict[str, Any]) -> tuple[str, str, int]:
        period = axis.get("period")
        if period is None:
            period = self.default_period
        return axis["name"], _input_key(period), axis.get("index", 0)

    @staticmethod
    def _ids_in_cells(ids: list, cell_count: int) -> list:
        """Repeat ``ids`` in each cell of the axes, with the cell's number added."""
        for separator in ("", "_"):
            in_cells = [
                f"{entity_id}{separator}{cell}"
                for cell in range(cell_count)
                for entity_id in ids
            ]
            # "1" in cell 10 and "11" in cell 0 would both be "110".
            if len(set(in_cells)) == len(in_cells):
                break
        return in_cells

    def expand_axes(self) -> None:
        """Repeat the situation once per cell of the axes, and set the axis inputs.

        The number of cells is the product of the groups' counts. Each
        entity's count, IDs, roles and memberships are repeated once per cell
        (into ``axes_entity_counts``, ``axes_entity_ids``, ``axes_roles`` and
        ``axes_memberships``). Each axis's variable gets an input array with
        values spaced evenly from the axis's ``min`` to its ``max``, at the
        axis's ``index`` within each cell; with several groups, the cells form
        a grid and each group's values change along its own dimension. Sets
        ``has_axes``.

        Raise ``ValueError`` if two axes set the same variable, period and
        index, and ``SituationParsingError`` if a bound of a boolean axis
        can't be read as a boolean.
        """
        # This method should be idempotent & allow change in axes
        axes = [[axis.copy() for axis in group] for group in self.axes]
        cell_count = self._check_axes(axes)

        # Scale the "prototype" situation, repeating it cell_count times
        self._repeat_entities_in_cells(cell_count)

        # Now generate input values along the specified axes
        # The one-axis and several-axes branches below repeat some of their logic.
        if len(axes) == 1 and len(axes[0]):
            self._set_one_group_axis_inputs(axes[0])
        else:
            self._set_axis_grid_inputs(axes, cell_count)

        self.has_axes = True

    def _check_axes(self, axes: list[list[dict[str, Any]]]) -> int:
        """Check the axes and set their bounds; return how many cells they make."""
        seen: dict[tuple[str, str, int], str] = {}
        cell_count = 1
        for group, parallel_axes in enumerate(axes):
            count = parallel_axes[0]["count"]
            cell_count *= count
            first_entity = self.get_variable_entity(parallel_axes[0]["name"])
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
                variable = first_entity.get_variable(target[0])
                axis["min"], axis["max"] = _axis_bounds(
                    variable, axis, count, target[1]
                )
        return cell_count

    def _repeat_entities_in_cells(self, cell_count: int) -> None:
        """Repeat each entity's count, IDs, roles and memberships per cell."""
        for entity_name in self.entity_counts:
            # Adjust counts
            self.axes_entity_counts[entity_name] = (
                self.get_count(entity_name) * cell_count
            )
            # Adjust ids
            self.axes_entity_ids[entity_name] = self._ids_in_cells(
                self.get_ids(entity_name), cell_count
            )
            # Adjust roles
            original_roles = self.get_roles(entity_name)
            adjusted_roles = list(original_roles) * cell_count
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

    def _set_one_group_axis_inputs(self, parallel_axes: list[dict[str, Any]]) -> None:
        """Set the inputs of the axes of the only group along their values."""
        first_axis = parallel_axes[0]
        axis_count: int = first_axis["count"]
        # Any entity can look up a variable of another.
        first_entity = self.get_variable_entity(first_axis["name"])
        # Distribute values along axes
        for axis in parallel_axes:
            axis_name, axis_period, axis_index = self._axis_target(axis)
            variable = first_entity.get_variable(axis_name)
            axis_entity_step_size = self.entity_counts[variable.entity.plural]
            key, array = self._input_array(
                variable, axis_period, axis_count * axis_entity_step_size
            )
            if array.size == axis_entity_step_size:
                array = np.tile(array, axis_count)
            array[axis_index::axis_entity_step_size] = _axis_values(
                variable, axis, axis_count
            )
            # Set input
            row = _axis_row(axis_index, array.size, axis_entity_step_size)
            _buffer_input(self, axis_name, key, row, array)
            # The axis gives its record a value, over a ``null``.
            self._record_supplied(
                variable.entity, variable, axis_index, key, given=True
            )

    def _set_axis_grid_inputs(
        self, axes: list[list[dict[str, Any]]], cell_count: int
    ) -> None:
        """Set the inputs of each group of axes along the grid of all groups."""
        first_axes_count: list[int] = [
            parallel_axes[0]["count"] for parallel_axes in axes
        ]
        axes_linspaces = [
            np.linspace(0, axis_count - 1, num=axis_count)
            for axis_count in first_axes_count
        ]
        axes_meshes = np.meshgrid(*axes_linspaces)
        for parallel_axes, mesh in zip(axes, axes_meshes, strict=False):
            first_axis = parallel_axes[0]
            axis_count = first_axis["count"]
            first_entity = self.get_variable_entity(first_axis["name"])
            # Distribute values along the grid
            for axis in parallel_axes:
                axis_name, axis_period, axis_index = self._axis_target(axis)
                variable = first_entity.get_variable(axis_name)
                axis_entity_step_size = self.entity_counts[variable.entity.plural]
                key, array = self._input_array(
                    variable, axis_period, cell_count * axis_entity_step_size
                )
                if array.size == axis_entity_step_size:
                    array = np.tile(array, cell_count)
                array[axis_index::axis_entity_step_size] = _axis_values(
                    variable, axis, axis_count, mesh
                )
                row = _axis_row(axis_index, array.size, axis_entity_step_size)
                _buffer_input(self, axis_name, key, row, array)
                # The axis gives its record a value, over a ``null``.
                self._record_supplied(
                    variable.entity, variable, axis_index, key, given=True
                )
