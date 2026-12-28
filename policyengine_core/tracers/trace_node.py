"""The records a full tracer keeps of calculations and of current-law calls."""

from __future__ import annotations

import dataclasses
import typing

if typing.TYPE_CHECKING:
    import numpy as np

    from policyengine_core.enums import EnumArray
    from policyengine_core.periods import Period

    Array = EnumArray | np.typing.ArrayLike
    Time = float | int


@dataclasses.dataclass(frozen=True)
class CurrentLawCall:
    """A declared current-law call a formula made while it was calculated.

    ``call`` names it: ``current_law``, ``compares_with_current_law``,
    ``current_law_system`` or ``current_law_simulation``, or ``baseline`` for
    a read of the deprecated alias. ``variable`` and ``period`` are the value
    a ``current_law`` call read, and ``None`` for the other calls.
    ``branch_name`` is the branch of the simulation that made the call.
    """

    call: str
    variable: str | None = None
    period: Period | None = None
    branch_name: str = "default"


@dataclasses.dataclass
class TraceNode:
    """The record of one traced calculation, or of one parameter read.

    A calculation's node holds the variable's ``name``, the ``period`` and
    the ``branch_name``, its ``parent``, the calculations it read
    (``children``), the parameters it read (``parameters``, as nodes with a
    ``value``), its ``value``, and its ``start`` and ``end`` times.
    """

    name: str
    period: str
    branch_name: str = "default"
    parent: TraceNode | None = None
    children: list[TraceNode] = dataclasses.field(default_factory=list)
    parameters: list[TraceNode] = dataclasses.field(default_factory=list)
    value: Array | None = None
    # Readings of the tracer's monotonic clock, in seconds from an arbitrary
    # starting point: only differences between them mean anything.
    start: float = 0
    end: float = 0
    # Whether this calculation ran the variable's formula, or its ``adds`` and
    # ``subtracts``. It stays False for a value that was stored, cached or
    # defaulted, including one masked by ``defined_for``.
    formula_ran: bool = False
    # The declared current-law calls the formula made (``CurrentLawCall``),
    # in order. The values those calls read are children, as other reads are,
    # when the simulation that calculates them shares this tracer (core's
    # current-law copy does; a simulation assigned to ``baseline`` may not).
    current_law_calls: list[CurrentLawCall] = dataclasses.field(default_factory=list)
    # The parameters the formula read with ``parameters.current_law(period)``,
    # as ``parameters`` lists those it read with ``parameters(period)``.
    current_law_parameters: list[TraceNode] = dataclasses.field(default_factory=list)

    def calculation_time(self, round_: bool = True) -> Time:
        """Return the seconds from the calculation's start to its end.

        The time includes the calculations it read. With ``round_``, it is
        rounded to four significant figures.
        """
        result = self.end - self.start

        if round_:
            return self.round(result)

        return result

    def formula_time(self) -> float:
        """Return the calculation's time less the time of the calculations it read.

        The result is rounded to four significant figures.
        """
        children_calculation_time = sum(
            child.calculation_time(round_=False) for child in self.children
        )

        result = +self.calculation_time(round_=False) - children_calculation_time

        return self.round(result)

    def append_child(self, node: TraceNode) -> None:
        """Add ``node`` to the calculations this one read."""
        self.children.append(node)

    @staticmethod
    def round(time: Time) -> float:
        """Return ``time`` rounded to four significant figures, as a float."""
        return float(f"{time:.4g}")  # Keep only 4 significant figures
