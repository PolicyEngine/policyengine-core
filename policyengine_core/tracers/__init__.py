"""Record what a simulation calculates, and report it as traces and logs.

``DependencyRecorder``, ``RecordingTracer`` and ``order_only_check`` are
imported from ``dependency_recorder`` on first use.
"""

from typing import Any

from .computation_log import ComputationLog
from .flat_trace import FlatTrace
from .full_tracer import FullTracer
from .performance_log import PerformanceLog
from .simple_tracer import SimpleTracer
from .trace_node import CurrentLawCall, TraceNode
from .tracing_parameter_node_at_instant import (
    TracingChildren,
    TracingParameterNode,
    TracingParameterNodeAtInstant,
    describe_tax_scale,
)
from .variable_graph import VariableGraph


def __getattr__(name: str) -> Any:  # noqa: ANN401  # a recorder class or function
    # Imported on first use: the recorder's module imports
    # ``policyengine_core.simulations``, which imports this package.
    if name in ("DependencyRecorder", "RecordingTracer", "order_only_check"):
        from . import dependency_recorder

        return getattr(dependency_recorder, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
