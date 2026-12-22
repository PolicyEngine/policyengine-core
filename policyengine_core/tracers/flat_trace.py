"""List a full tracer's calculations in one dictionary, keyed by calculation."""

from __future__ import annotations

import typing
from typing import Dict, Optional, Union

import numpy

from policyengine_core.enums import EnumArray

if typing.TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core import tracers

    Array = Union[EnumArray, ArrayLike]
    Trace = dict[str, dict]


class FlatTrace:
    """The calculations a ``FullTracer`` recorded, in one flat dictionary.

    Each key, ``variable<period, (branch)>``, names a calculation. Its entry
    lists the calculations it read (``dependencies``), the parameters it read
    with their values, its value, and its ``calculation_time`` and
    ``formula_time``. A calculation requested more than once is described by
    its first request.
    """

    _full_tracer: tracers.FullTracer

    def __init__(self, full_tracer: tracers.FullTracer) -> None:
        """Create the flat trace of what ``full_tracer`` recorded."""
        self._full_tracer = full_tracer

    def key(self, node: tracers.TraceNode) -> str:
        """Return ``node``'s key: ``name<period, (branch_name)>``."""
        name = node.name
        period = node.period
        return f"{name}<{period}, ({node.branch_name})>"

    def get_trace(self) -> dict:
        """Return the flat trace, with each calculation's value as recorded.

        The parameters' values are serialized (see ``serialize``), but not the
        calculations' values: ``get_serialized_trace`` serializes those too.
        """
        trace = {}

        for node in self._get_kept_nodes().values():
            trace.update(self._get_flat_trace(node))

        return trace

    def _get_kept_nodes(self) -> dict[str, tracers.TraceNode]:
        """Return the trace node that ``get_trace`` describes for each key.

        That is the first node ``browse_trace`` reaches for the key, and the
        keys are in the order ``browse_trace`` first reaches each key.
        """
        kept_nodes = {}

        for node in self._full_tracer.browse_trace():
            # We don't want cache read to overwrite data about the initial
            # calculation.
            #
            # We therefore keep the first node for each key.
            kept_nodes.setdefault(self.key(node), node)

        return kept_nodes

    def get_serialized_trace(self) -> dict:
        """Return the flat trace with each calculation's value serialized.

        See ``serialize`` for how a value is serialized.
        """
        return {
            key: {**flat_trace, "value": self.serialize(flat_trace["value"])}
            for key, flat_trace in self.get_trace().items()
        }

    def serialize(
        self,
        value: Array | None,
    ) -> Array | list | None:
        """Return ``value`` as a list of plain Python values if it is an array.

        An ``EnumArray`` gives the names of its values, and an array of bytes
        gives strings. Any other value is returned as it is.
        """
        if isinstance(value, EnumArray):
            value = value.decode_to_str()

        if isinstance(value, numpy.ndarray) and numpy.issubdtype(
            value.dtype, numpy.dtype(bytes)
        ):
            value = value.astype(numpy.dtype(str))

        if isinstance(value, numpy.ndarray):
            value = value.tolist()

        return value

    def _get_flat_trace(
        self,
        node: tracers.TraceNode,
    ) -> Trace:
        key = self.key(node)

        node_trace = {
            key: {
                "dependencies": [self.key(child) for child in node.children],
                "parameters": {
                    self.key(parameter): self.serialize(parameter.value)
                    for parameter in node.parameters
                },
                "value": node.value,
                "calculation_time": node.calculation_time(),
                "formula_time": node.formula_time(),
            },
        }

        return node_trace
