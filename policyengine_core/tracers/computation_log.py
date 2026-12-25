"""Write the calculations a full tracer recorded as an indented text log."""

from __future__ import annotations

import typing
from typing import Any, List, Optional

import numpy as np

from policyengine_core.enums import EnumArray

if typing.TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from policyengine_core import tracers

    Array = EnumArray | ArrayLike


class ComputationLog:
    """The text log of the calculations a ``FullTracer`` recorded.

    The log has one text line per calculation, indented by its depth in the
    tracer's trees, with the variable's name, period, branch and value.
    """

    _full_tracer: tracers.FullTracer

    def __init__(self, full_tracer: tracers.FullTracer) -> None:
        """Create the log of what ``full_tracer`` recorded."""
        self._full_tracer = full_tracer

    def display(
        self,
        value: Array | None,
    ) -> str:
        """Return ``value`` as one line of text.

        An ``EnumArray`` shows the names of its values (``decode_to_str``).
        """
        if isinstance(value, EnumArray):
            value = value.decode_to_str()

        # A traced value is the array a calculation gave.
        return np.array2string(
            typing.cast("NDArray[Any]", value), max_line_width=float("inf")
        )

    def lines(
        self,
        aggregate: bool = False,
        max_depth: int | None = None,
    ) -> list[str]:
        """Return the log as a list of text lines, one per calculation.

        Each calculation is indented two spaces per level of depth, from one
        level for a tree's root. With ``aggregate``, the average, maximum and
        minimum of each value replace the value. With ``max_depth``,
        calculations deeper than ``max_depth`` are left out.
        """
        depth = 1

        lines_by_tree = [
            self._get_node_log(node, depth, aggregate=aggregate, max_depth=max_depth)
            for node in self._full_tracer.trees
        ]

        return self._flatten(lines_by_tree)

    def print_log(self, aggregate=False, max_depth: int | None = 100) -> None:
        """Print the computation log of a simulation.

        If ``aggregate`` is ``False`` (default), print the value of each
        computed vector.

        If ``aggregate`` is ``True``, only print the minimum, maximum, and
        average value of each computed vector.

        This mode is more suited for simulations on a large population.

        If ``max_depth`` is ``None`` (default), print the entire computation.

        If ``max_depth`` is set, for example to ``3``, only print computed
        vectors up to a depth of ``max_depth``.
        """
        for line in self.lines(aggregate, max_depth):
            print(line)  # noqa: T201  # print_log prints the computation log, as its callers ask

    def _get_node_log(
        self,
        node: tracers.TraceNode,
        depth: int,
        *,
        aggregate: bool,
        max_depth: int | None,
    ) -> list[str]:
        if max_depth is not None and depth > max_depth:
            return []

        node_log = [self._print_line(depth, node, aggregate=aggregate)]

        children_logs = [
            self._get_node_log(
                child, depth + 1, aggregate=aggregate, max_depth=max_depth
            )
            for child in node.children
        ]

        return node_log + self._flatten(children_logs)

    def _print_line(
        self,
        depth: int,
        node: tracers.TraceNode,
        *,
        aggregate: bool,
    ) -> str:
        indent = "  " * depth
        value = node.value

        if value is None:
            formatted_value = "{'avg': '?', 'max': '?', 'min': '?'}"

        elif aggregate:
            try:
                formatted_value = str(
                    {
                        "avg": np.mean(value),
                        "max": np.max(value),
                        "min": np.min(value),
                    }
                )

            except TypeError:
                formatted_value = "{'avg': '?', 'max': '?', 'min': '?'}"

        else:
            formatted_value = self.display(value)

        return (
            f"{indent}{node.name}<{node.period}, ({node.branch_name})> = "
            f"{formatted_value}"
        )

    def _flatten(
        self,
        lists: list[list[str]],
    ) -> list[str]:
        return [item for list_ in lists for item in list_]
