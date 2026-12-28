"""Records the dependency recorder keeps of calculations, keys and system changes."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from policyengine_core import periods
    from policyengine_core.holders import Holder
    from policyengine_core.simulations import Simulation
    from policyengine_core.simulations.dependency_record import (
        BranchPath,
        CurrentLawCallRecord,
        DependencyKey,
        KnownPeriodsRead,
        StoreMark,
    )

_frame_numbers = itertools.count()


def _same_array(first: object, second: object) -> bool:
    if first is second:
        return True
    try:
        first = np.asarray(first)
        second = np.asarray(second)
        if first.shape != second.shape or first.dtype != second.dtype:
            return False
        try:
            return bool(np.array_equal(first, second, equal_nan=True))
        except TypeError:
            return bool(np.array_equal(first, second))
    except Exception:  # noqa: BLE001  # arrays that can't be compared count as different
        return False


class _Data:
    """What a calculation, or a key, read and noted.

    Each field but one is an ordered set (a dict whose values are ``None``).
    ``created_simulation`` is a boolean: whether the calculation built or
    calculated a simulation that is not recorded with it.
    """

    __slots__ = (
        "branch_inputs",
        "created_simulation",
        "current_law_calls",
        "current_law_parameter_paths",
        "known_periods_reads",
        "order_only_known_periods",
        "order_only_reads",
        "parameter_paths",
        "reads",
        "store_marks",
    )

    def __init__(self) -> None:
        self.reads: dict[DependencyKey, None] = {}
        self.parameter_paths: dict[str, None] = {}
        self.current_law_parameter_paths: dict[str, None] = {}
        self.known_periods_reads: dict[KnownPeriodsRead, None] = {}
        self.branch_inputs: dict[DependencyKey, None] = {}
        self.current_law_calls: dict[CurrentLawCallRecord, None] = {}
        self.store_marks: dict[StoreMark, None] = {}
        self.created_simulation = False
        self.order_only_reads: dict[DependencyKey, None] = {}
        self.order_only_known_periods: dict[KnownPeriodsRead, None] = {}

    def take(self, other: _Data, key: DependencyKey | None = None) -> None:
        """Add everything ``other`` holds, leaving out reads of ``key``."""
        for read in other.reads:
            if read != key:
                self.reads[read] = None
        self.parameter_paths.update(other.parameter_paths)
        self.current_law_parameter_paths.update(other.current_law_parameter_paths)
        self.known_periods_reads.update(other.known_periods_reads)
        self.branch_inputs.update(other.branch_inputs)
        self.current_law_calls.update(other.current_law_calls)
        self.store_marks.update(other.store_marks)
        self.created_simulation = self.created_simulation or other.created_simulation
        for read in other.order_only_reads:
            if read != key:
                self.order_only_reads[read] = None
        self.order_only_known_periods.update(other.order_only_known_periods)

    def take_reads_so_far(self, other: _Data, key: DependencyKey | None) -> None:
        """Add what a value stored by ``other``'s calculation was calculated from.

        That is ``other``'s reads so far, leaving out reads of ``key``, with
        its parameter paths, current law's among them, its reads of known
        periods and its current-law calls.
        """
        for read in other.reads:
            if read != key:
                self.reads[read] = None
        self.parameter_paths.update(other.parameter_paths)
        self.current_law_parameter_paths.update(other.current_law_parameter_paths)
        self.known_periods_reads.update(other.known_periods_reads)
        self.current_law_calls.update(other.current_law_calls)


class _Frame:
    """A calculation running, with what it read.

    It holds the calculation's simulation, variable and period, the key it
    stored its value under (once stored), and what it read.
    """

    __slots__ = (
        "_storage_period",
        "data",
        "key",
        "number",
        "own_key",
        "period",
        "simulation",
        "stores_made",
        "system_changes",
        "variable",
    )

    _UNKNOWN = object()

    def __init__(
        self, simulation: Simulation, variable: str, period: Any, *, own_key: bool
    ) -> None:
        self.simulation = simulation
        self.variable = variable
        self.period = period
        # Whether the calculation's value is the plain value at its period
        # (``calculate`` and ``_calculate``), not a sum or share that may be
        # left unstored (``calculate_add``, ``calculate_divide``).
        self.own_key = own_key
        self.number = next(_frame_numbers)
        self.key: DependencyKey | None = None
        self.data = _Data()
        # Keys this calculation stored for something else, and branch paths
        # whose system it replaced: they get its key when it ends.
        self.stores_made: list[DependencyKey] = []
        self.system_changes: list[BranchPath] = []
        self._storage_period: Any = _Frame._UNKNOWN

    def storage_period(self, holder: Holder) -> periods.Period | None:
        if self._storage_period is _Frame._UNKNOWN:
            try:
                self._storage_period = holder._storage_period(self.period)
            except Exception:  # noqa: BLE001  # any error finding the storage period leaves it unknown
                self._storage_period = None
        return self._storage_period


class _KeyState:
    __slots__ = ("data", "is_input", "stored", "stored_twice", "stores")

    def __init__(self) -> None:
        self.data = _Data()
        self.stored = False
        self.is_input = False
        self.stores = 0
        self.stored_twice = False


class _SystemChangeState:
    __slots__ = ("changed_by", "data")

    def __init__(self) -> None:
        self.changed_by: dict[DependencyKey, None] = {}
        self.data = _Data()
