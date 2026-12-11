from .computation_log import ComputationLog
from .flat_trace import FlatTrace
from .full_tracer import FullTracer
from .performance_log import PerformanceLog
from .variable_graph import VariableGraph
from .simple_tracer import SimpleTracer
from .trace_node import CurrentLawCall, TraceNode
from .tracing_parameter_node_at_instant import (
    TracingChildren,
    TracingParameterNode,
    TracingParameterNodeAtInstant,
    describe_tax_scale,
)


def __getattr__(name):
    # Imported on first use: the recorder's module imports
    # ``policyengine_core.simulations``, which imports this package.
    if name in ("DependencyRecorder", "RecordingTracer", "order_only_check"):
        from . import dependency_recorder

        return getattr(dependency_recorder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
