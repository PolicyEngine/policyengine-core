"""Record each calculation of a simulation, with what it read, as trees."""

from __future__ import annotations

import time
import typing
from typing import Dict, List, Optional, Union

from policyengine_core import tracers

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import ArrayLike

    from policyengine_core.periods import Period

    Stack = list[dict[str, str | Period]]


class FullTracer:
    """Record every calculation of a simulation as a tree of ``TraceNode``.

    A calculation's node holds the calculations it read as children, the
    parameters it read, its value, and its start and end times. A
    ``SimpleTracer`` keeps the stack of calculations running. The logs, the
    graphs and the flat trace are made from the trees.
    """

    _simple_tracer: tracers.SimpleTracer
    _trees: list
    _current_node: tracers.TraceNode | None

    def __init__(self) -> None:
        """Create a tracer with no calculation recorded."""
        self._simple_tracer = tracers.SimpleTracer()
        self._trees = []
        self._current_node = None

    def record_calculation_start(
        self,
        variable: str,
        period: str,
        branch_name: str = "default",
    ) -> None:
        """Start recording a calculation of ``variable`` at ``period``.

        The calculation, on ``branch_name``, is pushed on the stack, and its
        node becomes a child of the calculation running now, or the root of
        a new tree if none is running. Its start time is recorded.
        """
        self._simple_tracer.record_calculation_start(variable, period, branch_name)
        self._enter_calculation(variable, period, branch_name)
        self._record_start_time()

    def _enter_calculation(
        self,
        variable: str,
        period: str,
        branch_name: str = "default",
    ) -> None:
        new_node = tracers.TraceNode(
            name=variable,
            period=period,
            parent=self._current_node,
            branch_name=branch_name,
        )

        if self._current_node is None:
            self._trees.append(new_node)

        else:
            self._current_node.append_child(new_node)

        self._current_node = new_node

    def record_parameter_access(
        self,
        parameter: str,
        period: str,
        branch_name: str,
        value: ArrayLike,
    ) -> None:
        """Record that the calculation running now read ``parameter``.

        The read, at ``period`` on ``branch_name``, is recorded with ``value``.
        A read made outside any calculation is not recorded.
        """
        if self._current_node is not None:
            self._current_node.parameters.append(
                tracers.TraceNode(
                    name=parameter,
                    period=period,
                    branch_name=branch_name,
                    value=value,
                ),
            )

    def record_current_law_parameter_access(self, read: tracers.TraceNode) -> None:
        """Record that the calculation running now read a parameter of current law's.

        The formula read it with ``parameters.current_law(period)``. It is
        kept apart from the reads ``record_parameter_access`` records, in the
        calculation's ``current_law_parameters``. A read made outside any
        calculation is not recorded.
        """
        if self._current_node is not None:
            self._current_node.current_law_parameters.append(read)

    def record_formula_run(self) -> None:
        """Note that the calculation running now ran its formula.

        Nothing is noted outside a calculation.
        """
        if self._current_node is not None:
            self._current_node.formula_ran = True

    def record_current_law_call(
        self,
        call: str,
        variable: str | None,
        period: Period | None,
        branch_name: str,
    ) -> None:
        """Note a declared current-law call on the calculation running now.

        The call is one the calculation's formula made (see
        ``tracers.CurrentLawCall``). A call made outside any calculation is
        not recorded.
        """
        if self._current_node is not None:
            self._current_node.current_law_calls.append(
                tracers.CurrentLawCall(
                    call=call,
                    variable=variable,
                    period=period,
                    branch_name=branch_name,
                )
            )

    def _record_start_time(
        self,
        time_in_s: float | None = None,
    ) -> None:
        if time_in_s is None:
            time_in_s = self._get_time_in_sec()

        if self._current_node is not None:
            self._current_node.start = time_in_s

    def record_calculation_result(self, value: ArrayLike) -> None:
        """Record ``value`` as the result of the calculation running now."""
        if self._current_node is not None:
            self._current_node.value = value

    def record_calculation_end(self) -> None:
        """End the calculation running now.

        Pop it from the stack, record its end time, and make the calculation
        that read it the one running now.
        """
        self._simple_tracer.record_calculation_end()
        self._record_end_time()
        self._exit_calculation()

    def _record_end_time(
        self,
        time_in_s: float | None = None,
    ) -> None:
        if time_in_s is None:
            time_in_s = self._get_time_in_sec()

        if self._current_node is not None:
            self._current_node.end = time_in_s

    def _exit_calculation(self) -> None:
        if self._current_node is not None:
            self._current_node = self._current_node.parent

    @property
    def stack(self) -> Stack:
        """The calculations running now, outermost first (see ``SimpleTracer``)."""
        return self._simple_tracer.stack

    @property
    def trees(self) -> list[tracers.TraceNode]:
        """The node of each calculation started while no other was running."""
        return self._trees

    @property
    def computation_log(self) -> tracers.ComputationLog:
        """A new ``ComputationLog`` of the recorded calculations."""
        return tracers.ComputationLog(self)

    @property
    def performance_log(self) -> tracers.PerformanceLog:
        """A new ``PerformanceLog`` of the recorded calculations' times."""
        return tracers.PerformanceLog(self)

    @property
    def variable_graph(self) -> tracers.VariableGraph:
        """A new ``VariableGraph`` of the recorded calculations."""
        return tracers.VariableGraph(self)

    @property
    def flat_trace(self) -> tracers.FlatTrace:
        """A new ``FlatTrace`` of the recorded calculations."""
        return tracers.FlatTrace(self)

    def _get_time_in_sec(self) -> float:
        # A monotonic clock, which nothing can set back or forward while a
        # calculation runs, unlike the calendar clock (``time.time_ns``). It
        # counts from an arbitrary point, so only differences between its
        # readings mean anything.
        return time.perf_counter_ns() / (10**9)

    def print_computation_log(
        self, aggregate=False, max_depth: int | None = None
    ) -> None:
        """Print the computation log (see ``ComputationLog.print_log``)."""
        self.computation_log.print_log(aggregate, max_depth)

    def generate_performance_graph(self, dir_path: str) -> None:
        """Write the HTML graph of calculation times to ``dir_path``.

        See ``PerformanceLog.generate_graph``.
        """
        self.performance_log.generate_graph(dir_path)

    def generate_performance_tables(self, dir_path: str) -> None:
        """Write the CSV tables of calculation times to ``dir_path``.

        See ``PerformanceLog.generate_performance_tables``.
        """
        self.performance_log.generate_performance_tables(dir_path)

    def generate_variable_graph(self, name: str, output_vars: list[str]) -> None:
        """Write the graph of the variables read, named ``name``, as an HTML page.

        The variables in ``output_vars`` get the root color. The working
        folder is changed to ``_variable_graphs`` (created if missing), the
        page is written there as ``<name in snake case>.html`` and opened in a
        web browser, and the working folder is then changed to ``..``. See
        ``VariableGraph.visualize``.
        """
        self.variable_graph.visualize(
            name, aggregate=False, max_depth=None, output_vars=output_vars
        )

    def _get_nb_requests(self, tree: tracers.TraceNode, variable: str) -> int:
        tree_call = tree.name == variable
        children_calls = sum(
            self._get_nb_requests(child, variable) for child in tree.children
        )

        return tree_call + children_calls

    def get_nb_requests(self, variable: str) -> int:
        """Return how many recorded calculations, in all trees, are of ``variable``."""
        return sum(self._get_nb_requests(tree, variable) for tree in self.trees)

    def get_flat_trace(self) -> dict:
        """Return the flat trace of the calculations (see ``FlatTrace.get_trace``)."""
        return self.flat_trace.get_trace()

    def get_serialized_flat_trace(self) -> dict:
        """Return the flat trace with serialized values.

        See ``FlatTrace.get_serialized_trace``.
        """
        return self.flat_trace.get_serialized_trace()

    def browse_trace(self) -> Iterator[tracers.TraceNode]:
        """Yield every recorded calculation's node, depth first.

        Each tree's root comes first, then the subtree of each of its children
        in order.
        """

        def _browse_node(node: tracers.TraceNode) -> Iterator[tracers.TraceNode]:
            yield node

            for child in node.children:
                yield from _browse_node(child)

        for node in self._trees:
            yield from _browse_node(node)
