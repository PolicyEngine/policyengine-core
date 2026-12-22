"""Write the calculation times a full tracer recorded as an HTML graph or CSV tables."""

from __future__ import annotations

import csv
import importlib.resources
import json
import os
import typing

from policyengine_core import tracers

if typing.TYPE_CHECKING:
    Trace = dict[str, dict]


class PerformanceLog:
    """The calculation times a ``FullTracer`` recorded, as a graph or tables."""

    def __init__(self, full_tracer: tracers.FullTracer) -> None:
        """Create the log of the times ``full_tracer`` recorded."""
        self._full_tracer = full_tracer

    def generate_graph(self, dir_path: str) -> None:
        """Write ``performance_graph.html``, a graph of the times, to ``dir_path``.

        The page is the ``index.html`` template of
        ``policyengine_core.scripts.assets``, with the tracer's trees of
        calculation times, as JSON, in place of ``{{data}}``.
        """
        with open(os.path.join(dir_path, "performance_graph.html"), "w") as f:
            template = importlib.resources.read_text(
                "policyengine_core.scripts.assets",
                "index.html",
            )

            perf_graph_html = template.replace(
                "{{data}}",
                json.dumps(self._json()),
            )

            f.write(perf_graph_html)

    def generate_performance_tables(self, dir_path: str) -> None:
        """Write two CSV files of the traced calculations' times to ``dir_path``.

        ``performance_table.csv`` has one row per calculation of a variable
        at a period in a branch, named ``variable<period, (branch)>``.
        ``aggregated_performance_table.csv`` has one row per variable and
        branch, in separate ``name`` and ``branch`` columns, with the counts
        and totals ``aggregate_calculation_times`` describes.
        Both files contain their headers even if no calculations were traced.
        """
        flat_trace = self._full_tracer.get_flat_trace()

        csv_rows = [
            {
                "name": key,
                "calculation_time": trace["calculation_time"],
                "formula_time": trace["formula_time"],
            }
            for key, trace in flat_trace.items()
        ]

        self._write_csv(
            os.path.join(dir_path, "performance_table.csv"),
            csv_rows,
            fieldnames=["name", "calculation_time", "formula_time"],
        )

        aggregated_times = self.aggregate_calculation_times(flat_trace)
        aggregated_csv_rows = [
            {"name": variable_name, "branch": branch_name, **totals}
            for (variable_name, branch_name), totals in aggregated_times.items()
        ]

        self._write_csv(
            os.path.join(dir_path, "aggregated_performance_table.csv"),
            aggregated_csv_rows,
            fieldnames=[
                "name",
                "branch",
                "calculation_count",
                "calculation_time",
                "formula_time",
                "avg_calculation_time",
                "avg_formula_time",
            ],
        )

    def aggregate_calculation_times(
        self,
        flat_trace: Trace,
    ) -> dict[tuple[str, str], dict]:
        """Add up the calculations of each variable in each branch.

        ``flat_trace`` is this log's tracer's flat trace
        (``FullTracer.get_flat_trace()``), or part of it. The result has one
        entry per ``(variable name, branch name)``, sorted by variable name
        and then branch name, with:

        - ``calculation_count``: how many of the variable's periods
          ``flat_trace`` holds for that branch. The flat trace describes each
          period's first request, which may also read an input or a value
          stored before tracing started; a repeated request is not counted
          again.
        - ``formula_time``: the total ``formula_time`` of those calculations.
        - ``calculation_time``: the total ``calculation_time`` of those
          calculations that no other calculation of the same variable in the
          same branch in ``flat_trace`` encloses. A calculation's time
          includes the calculations it reads, so a variable that reads itself
          for an earlier period, directly or through other variables, counts
          that time once.
        - ``avg_calculation_time`` and ``avg_formula_time``: those totals
          divided by ``calculation_count``.

        Raises ``ValueError`` if ``flat_trace`` holds a calculation this log's
        tracer did not record.
        """
        flat_trace_reader = tracers.FlatTrace(self._full_tracer)
        kept_nodes = flat_trace_reader._get_kept_nodes()

        unknown_keys = [key for key in flat_trace if key not in kept_nodes]
        if unknown_keys:
            msg = (
                f"The flat trace holds {len(unknown_keys)} calculations this "
                "performance log's tracer did not record, for example "
                f"{', '.join(unknown_keys[:5])}."
            )
            raise ValueError(msg)

        def _is_enclosed(node: tracers.TraceNode) -> bool:
            enclosing_node = node.parent

            while enclosing_node is not None:
                if (
                    enclosing_node.name == node.name
                    and enclosing_node.branch_name == node.branch_name
                ):
                    enclosing_key = flat_trace_reader.key(enclosing_node)

                    if (
                        enclosing_key in flat_trace
                        and kept_nodes[enclosing_key] is enclosing_node
                    ):
                        return True

                enclosing_node = enclosing_node.parent

            return False

        def _aggregate_calculations(group_totals: dict) -> dict:
            calculation_count = group_totals["calculation_count"]
            calculation_time = group_totals["calculation_time"]
            formula_time = group_totals["formula_time"]

            return {
                "calculation_count": calculation_count,
                "calculation_time": tracers.TraceNode.round(calculation_time),
                "formula_time": tracers.TraceNode.round(formula_time),
                "avg_calculation_time": tracers.TraceNode.round(
                    calculation_time / calculation_count
                ),
                "avg_formula_time": tracers.TraceNode.round(
                    formula_time / calculation_count
                ),
            }

        totals: dict[tuple[str, str], dict] = {}

        for key, calculation in flat_trace.items():
            node = kept_nodes[key]
            group_totals = totals.setdefault(
                (node.name, node.branch_name),
                {"calculation_count": 0, "calculation_time": 0, "formula_time": 0},
            )
            group_totals["calculation_count"] += 1
            group_totals["formula_time"] += calculation["formula_time"]

            if not _is_enclosed(node):
                group_totals["calculation_time"] += calculation["calculation_time"]

        return {
            variable_and_branch: _aggregate_calculations(group_totals)
            for variable_and_branch, group_totals in sorted(totals.items())
        }

    def _json(self) -> dict:
        children = [self._json_tree(tree) for tree in self._full_tracer.trees]
        calculations_total_time = sum(child["value"] for child in children)

        return {
            "name": "All calculations",
            "value": calculations_total_time,
            "children": children,
        }

    def _json_tree(self, tree: tracers.TraceNode) -> dict:
        calculation_total_time = tree.calculation_time()
        children = [self._json_tree(child) for child in tree.children]

        return {
            "name": f"{tree.name}<{tree.period}, ({tree.branch_name})>",
            "value": calculation_total_time,
            "children": children,
        }

    def _write_csv(self, path: str, rows: list[dict], fieldnames: list[str]) -> None:
        with open(path, "w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
