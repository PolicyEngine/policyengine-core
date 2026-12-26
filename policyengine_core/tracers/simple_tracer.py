"""Keep the stack of a simulation's calculations running, and record nothing else."""

from __future__ import annotations

import typing
from typing import Dict, List, Optional, Union

if typing.TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.periods import Period
    from policyengine_core.tracers.trace_node import TraceNode

    Stack = list[dict[str, str | Period]]


class SimpleTracer:
    """The tracer of a simulation run without tracing.

    It keeps only the stack of calculations running now, each as a dict of
    the variable's ``name``, the ``period`` and the ``branch_name``. Its other
    ``record_`` methods do nothing. A ``FullTracer`` keeps its stack in one.
    """

    _stack: Stack

    def __init__(self) -> None:
        """Create a tracer with no calculation running."""
        self._stack = []

    def record_calculation_start(
        self, variable: str, period: str, branch_name: str = "default"
    ) -> None:
        """Push the calculation of ``variable`` at ``period`` on the stack.

        The entry also names ``branch_name``.
        """
        self.stack.append(
            {"name": variable, "period": period, "branch_name": branch_name}
        )

    def record_calculation_result(self, value: ArrayLike) -> None:
        """Do nothing: this tracer does not record results."""
        # ignore calculation result

    def record_parameter_access(
        self, parameter: str, period: str, branch_name: str, value: object
    ) -> None:
        """Do nothing: this tracer does not record parameter reads."""

    def record_current_law_parameter_access(self, read: TraceNode) -> None:
        """Do nothing: this tracer does not record parameter reads."""

    def record_formula_run(self) -> None:
        """Do nothing: this tracer does not note formula runs."""

    def record_current_law_call(
        self,
        call: str,
        variable: str | None,
        period: Period | None,
        branch_name: str,
    ) -> None:
        """Do nothing: this tracer does not record current-law calls."""
        # ignore declared current-law calls

    def record_calculation_end(self) -> None:
        """Pop the calculation that ended from the stack."""
        self.stack.pop()

    @property
    def stack(self) -> Stack:
        """The calculations running now, outermost first."""
        return self._stack
