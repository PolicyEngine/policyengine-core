"""Draw the variables a full tracer's calculations read as an HTML graph."""

from __future__ import annotations

import contextlib
import os
import typing
from pathlib import Path
from typing import Optional

import numpy as np

from policyengine_core.enums import EnumArray

if typing.TYPE_CHECKING:
    from typing import Any

    from numpy.typing import ArrayLike, NDArray
    from pyvis.network import Network

    from policyengine_core import tracers

    Array = EnumArray | ArrayLike


class VariableGraph:
    """The graph of the variables a ``FullTracer``'s calculations read.

    ``visualize`` writes it as an HTML page with pyvis. Each variable is a
    graph node, and each edge points from a variable read to the variable
    whose calculation read it. A node's hover text lists, by period, the
    values of all its traced calculations. Each calculation contributes
    its dependencies, even when the variable already has a node.
    """

    _full_tracer: tracers.FullTracer

    NETWORK_OPTIONS = """
        const options = {
            "physics": {
                "repulsion": {
                    "theta": 1,
                    "centralGravity": 0,
                    "springLength": 255,
                    "springConstant": 0.06,
                    "damping": 1,
                    "avoidOverlap": 1
                },
                "minVelocity": 0.75,
                "solver": "repulsion"
            }
        }
    """

    def __init__(self, full_tracer: tracers.FullTracer) -> None:
        """Create the graph of what ``full_tracer`` recorded."""
        self._full_tracer = full_tracer

    def tree(
        self,
        aggregate: bool = False,
        max_depth: int | None = None,
        output_vars: list[str] | None = None,
    ) -> list[VisualizeNode]:
        """Return a list of ``VisualizeNode``, one for each of the tracer's trees.

        Each node holds the nodes of the calculations it read, down to
        ``max_depth`` levels, counting the root as level one. Deeper nodes
        are omitted. With ``aggregate``, each node's value text gives the
        average, maximum and minimum of the value. A node whose variable is in
        ``output_vars`` gets the root color.
        """
        if output_vars is None:
            output_vars = []
        if max_depth is not None and max_depth < 1:
            return []
        depth = 1

        return [
            self._get_node(
                node,
                depth,
                aggregate=aggregate,
                max_depth=max_depth,
                output_vars=output_vars,
            )
            for node in self._full_tracer.trees
        ]

    def visualize(
        self,
        name: str,
        output_vars: list[str] | None = None,
        aggregate=False,
        max_depth: int | None = None,
        dir: str = "_variable_graphs",
    ) -> None:
        """Visualize the computation log of a simulation as a relationship graph.

        The graph opens in the web browser.
        """
        if output_vars is None:
            output_vars = []
        with contextlib.suppress(FileExistsError):
            Path(dir).mkdir()
        os.chdir(dir)

        try:
            net = self._network()

            edges: set[tuple[str, str]] = set()
            for root_node in self.tree(aggregate, max_depth, output_vars):
                self._add_nodes_and_edges(net, root_node, edges)

            file_name = f"{self._to_snake_case(name)}.html"

            # Send what net.show prints (the file name) nowhere.
            with (
                Path(os.devnull).open("w") as devnull,
                contextlib.redirect_stdout(devnull),
            ):
                net.show(file_name, notebook=False)
        finally:
            os.chdir("..")

    def _network(self) -> Network:
        from pyvis.network import Network

        net = Network(
            height="100vh",
            directed=True,
            select_menu=True,
            neighborhood_highlight=True,
        )
        Network.set_options(net, self.NETWORK_OPTIONS)

        return net

    def _add_nodes_and_edges(
        self,
        net: Network,
        root_node: VisualizeNode,
        edges: set[tuple[str, str]] | None = None,
    ) -> None:
        if edges is None:
            edges = {(edge["to"], edge["from"]) for edge in net.get_edges()}
        pending = []
        stack = [root_node]

        while len(stack) > 0:
            node = stack.pop()
            node_id = node.name

            net_node = self._get_network_node(net, node_id)
            if net_node is not None:
                if node.value not in net_node["title"]:
                    net_node["title"] += "\n" + node.value

            else:
                net.add_node(
                    node_id, color=node.color(), title=node.value, label=node.name
                )

            for child in node.children:
                edge = (node_id, child.name)
                if edge not in edges:
                    edges.add(edge)
                    pending.append(edge)
                stack.append(child)

        for parent, child in pending:
            net.add_edge(child, parent)

    def _get_network_node(self, net: Network, node_id: str) -> dict[str, Any] | None:
        try:
            return net.get_node(node_id)
        except KeyError:
            return None

    def _get_node(
        self,
        node: tracers.TraceNode,
        depth: int,
        *,
        aggregate: bool,
        max_depth: int | None,
        output_vars: list[str],
    ) -> VisualizeNode:
        at_limit = max_depth is not None and depth >= max_depth
        children = [
            self._get_node(
                child,
                depth + 1,
                aggregate=aggregate,
                max_depth=max_depth,
                output_vars=output_vars,
            )
            for child in (() if at_limit else node.children)
        ]

        is_leaf = len(node.children) == 0
        return VisualizeNode(
            node,
            children,
            is_leaf=is_leaf,
            aggregate=aggregate,
            output_vars=output_vars,
        )

    def _to_snake_case(self, string: str) -> str:
        return string.replace(" ", "_").lower()


class VisualizeNode:
    """One traced calculation as a node of the variable graph.

    It holds the variable's ``name``, the nodes of the calculations it read
    (``children``), its value as text (``period: value``), and whether it is
    a leaf (it read no other calculation) or a root (its variable is in
    ``output_vars``).
    """

    DEFAULT_COLOR = "#BFD0DF"
    LEAF_COLOR = "#0099FF"
    ROOT_COLOR = "#7B61FF"

    def __init__(
        self,
        node: tracers.TraceNode,
        children: list[VisualizeNode],
        is_leaf=False,
        aggregate=False,
        output_vars: list[str] | None = None,
    ) -> None:
        """Make the graph node of ``node``'s calculation, with ``children``.

        With ``aggregate``, the value text gives the average, maximum and
        minimum of the value instead of the value.
        """
        if output_vars is None:
            output_vars = []
        self.node = node
        self.name = node.name
        self.children = children
        self.is_leaf = is_leaf
        self.is_root = self.name in output_vars
        self.value = self._value(aggregate=aggregate)

    def _display(
        self,
        value: Array | None,
    ) -> str:
        if isinstance(value, EnumArray):
            value = value.decode_to_str()

        # A traced value is the array a calculation gave.
        return np.array2string(
            typing.cast("NDArray[Any]", value), max_line_width=float("inf")
        )

    def _value(self, *, aggregate: bool) -> str:
        value = self.node.value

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
            formatted_value = self._display(value)

        return f"{self.node.period}: {formatted_value}"

    def color(self) -> str:
        """Return the node's color, by whether it is a root or a leaf.

        That is ``ROOT_COLOR`` for a root, else ``LEAF_COLOR`` for a leaf, else
        ``DEFAULT_COLOR``.
        """
        if self.is_root:
            return self.ROOT_COLOR
        if self.is_leaf:
            return self.LEAF_COLOR

        return self.DEFAULT_COLOR
