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
    _simple_tracer: tracers.SimpleTracer
    _trees: list
    _current_node: tracers.TraceNode | None

    def __init__(self) -> None:
        self._simple_tracer = tracers.SimpleTracer()
        self._trees = []
        self._current_node = None

    def record_calculation_start(
        self,
        variable: str,
        period: str,
        branch_name: str = "default",
    ) -> None:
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
        if self._current_node is not None:
            self._current_node.parameters.append(
                tracers.TraceNode(
                    name=parameter,
                    period=period,
                    branch_name=branch_name,
                    value=value,
                ),
            )

    def record_formula_run(self) -> None:
        if self._current_node is not None:
            self._current_node.formula_ran = True

    def record_current_law_call(
        self,
        call: str,
        variable: str | None,
        period: Period | None,
        branch_name: str,
    ) -> None:
        """Note on the calculation running now a declared current-law call
        its formula made (see ``tracers.CurrentLawCall``). A call made outside
        any calculation is not recorded.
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
        if self._current_node is not None:
            self._current_node.value = value

    def record_calculation_end(self) -> None:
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
        return self._simple_tracer.stack

    @property
    def trees(self) -> list[tracers.TraceNode]:
        return self._trees

    @property
    def computation_log(self) -> tracers.ComputationLog:
        return tracers.ComputationLog(self)

    @property
    def performance_log(self) -> tracers.PerformanceLog:
        return tracers.PerformanceLog(self)

    @property
    def variable_graph(self) -> tracers.VariableGraph:
        return tracers.VariableGraph(self)

    @property
    def flat_trace(self) -> tracers.FlatTrace:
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
        self.computation_log.print_log(aggregate, max_depth)

    def generate_performance_graph(self, dir_path: str) -> None:
        self.performance_log.generate_graph(dir_path)

    def generate_performance_tables(self, dir_path: str) -> None:
        self.performance_log.generate_performance_tables(dir_path)

    def generate_variable_graph(self, name: str, output_vars: list[str]) -> None:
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
        return sum(self._get_nb_requests(tree, variable) for tree in self.trees)

    def get_flat_trace(self) -> dict:
        return self.flat_trace.get_trace()

    def get_serialized_flat_trace(self) -> dict:
        return self.flat_trace.get_serialized_trace()

    def browse_trace(self) -> Iterator[tracers.TraceNode]:
        def _browse_node(node: tracers.TraceNode) -> Iterator[tracers.TraceNode]:
            yield node

            for child in node.children:
                yield from _browse_node(child)

        for node in self._trees:
            yield from _browse_node(node)
