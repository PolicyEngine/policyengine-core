"""Record what a simulation calculates, and report it as traces and logs.

``DependencyRecorder``, ``RecordingTracer`` and ``order_only_check`` are read
from ``dependency_recorder`` when asked for, so ``dir()`` and star imports
leave them out.
"""

from typing import Any

from . import dependency_recorder
from .computation_log import ComputationLog
from .flat_trace import FlatTrace
from .full_tracer import FullTracer
from .performance_log import PerformanceLog
from .simple_tracer import SimpleTracer
from .trace_node import CurrentLawCall, TraceNode
from .tracing_parameter_node_at_instant import (
    CurrentLawParameterReads as CurrentLawParameterReads,
)
from .tracing_parameter_node_at_instant import (
    TracingChildren,
    TracingParameterNode,
    TracingParameterNodeAtInstant,
    describe_tax_scale,
)
from .variable_graph import VariableGraph


def __getattr__(name: str) -> Any:  # noqa: ANN401  # a recorder class or function
    # Read from the recorder's module when asked for: these names are not set
    # in this package's namespace, so ``dir()`` and star imports leave them out.
    if name in ("DependencyRecorder", "RecordingTracer", "order_only_check"):
        return getattr(dependency_recorder, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
