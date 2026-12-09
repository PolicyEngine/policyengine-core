from __future__ import annotations

import dataclasses
import typing

if typing.TYPE_CHECKING:
    import numpy

    from policyengine_core.enums import EnumArray
    from policyengine_core.periods import Period

    Array = typing.Union[EnumArray, numpy.typing.ArrayLike]
    Time = typing.Union[float, int]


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
    variable: typing.Optional[str] = None
    period: typing.Optional[Period] = None
    branch_name: str = "default"


@dataclasses.dataclass
class TraceNode:
    name: str
    period: str
    branch_name: str = "default"
    parent: typing.Optional[TraceNode] = None
    children: typing.List[TraceNode] = dataclasses.field(default_factory=list)
    parameters: typing.List[TraceNode] = dataclasses.field(default_factory=list)
    value: typing.Optional[Array] = None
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
    current_law_calls: typing.List[CurrentLawCall] = dataclasses.field(
        default_factory=list
    )

    def calculation_time(self, round_: bool = True) -> Time:
        result = self.end - self.start

        if round_:
            return self.round(result)

        return result

    def formula_time(self) -> float:
        children_calculation_time = sum(
            child.calculation_time(round_=False) for child in self.children
        )

        result = +self.calculation_time(round_=False) - children_calculation_time

        return self.round(result)

    def append_child(self, node: TraceNode) -> None:
        self.children.append(node)

    @staticmethod
    def round(time: Time) -> float:
        return float(f"{time:.4g}")  # Keep only 4 significant figures
