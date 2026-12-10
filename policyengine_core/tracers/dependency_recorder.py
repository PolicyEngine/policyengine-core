"""The dependency recorder: a tracer that records what each stored value
was calculated from (see :meth:`Simulation.record_dependencies`).

While a simulation records, the recorder is its tracer and the tracer of
each of its branches, so formulas' parameter reads and declared current-law
calls reach it as they reach any tracer. Core also calls it, through one
attribute check (``_dependency_recorder``) that finds nothing on a
simulation that is not recording, where a calculation begins and ends
(``calculate``, ``_calculate``, ``calculate_add`` and ``calculate_divide``),
where a holder stores a value or a store-history record, where a holder's
stored values or known periods are read, and where a branch is made.

The recorder keeps a stack of open calculations of its own, apart from the
tracer stack ``SimpleTracer`` keeps for cycle and spiral checks. What a
calculation reads goes to the innermost one open. A value stored for the
variable and period of an open calculation in the same simulation is that
calculation's key: when the calculation ends, its reads are filed under the
key and the calculation that called it reads the key. A calculation that
stores nothing for itself (a stock read at another period, say) hands what
it read to its caller. A value stored for anything else (an input a formula
sets on a branch, or a value a country package's code stores) reads what
the innermost calculation had read so far, and that calculation's key.

The recorder assumes calculations run in one thread at a time, as
``SimpleTracer`` does.
"""

from __future__ import annotations

import itertools
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from policyengine_core import periods
from policyengine_core._calculation_counts import _branch_path
from policyengine_core.data_storage import store_history as store_history_module
from policyengine_core.simulations.current_law_values import PeriodKey
from policyengine_core.simulations.dependency_record import (
    DERIVED,
    NO_VALUE,
    UNKNOWN_SOURCES,
    BranchPath,
    CurrentLawCallRecord,
    DependencyKey,
    DependencyRecord,
    KeyRecord,
    KnownPeriodsRead,
    StoreMark,
    SystemChange,
)
from policyengine_core.tracers.simple_tracer import SimpleTracer

if TYPE_CHECKING:
    from policyengine_core.holders import Holder
    from policyengine_core.simulations import Simulation

__all__ = ["DependencyRecorder", "order_only_check"]

_order_only: ContextVar[bool] = ContextVar(
    "dependency_recorder_order_only", default=False
)


@contextmanager
def order_only_check() -> Iterator[None]:
    """Mark the reads made inside the block as deciding only the order of
    calculations, not any value.

    A stored value read (``Holder.get_array``) or a list of known or input
    periods (``Holder.get_known_periods``, ``Holder.get_input_periods``)
    made inside the block is recorded in ``order_only_reads`` or
    ``order_only_known_periods``, not as something the value calculated
    depends on. Calculations made inside the block are recorded as usual.
    Use it for checks such as "has this been calculated yet?" whose answer
    changes when a calculation runs, not what it calculates.
    """
    token = _order_only.set(True)
    try:
        yield
    finally:
        _order_only.reset(token)


_frame_numbers = itertools.count()

# Recorders whose ``record_dependencies`` block is open, for the
# store-history marks, which reach no simulation (see ``_note_store_mark``).
_open_recorders: List["DependencyRecorder"] = []


def _note_store_mark(kind: str, variable: Optional[str]) -> None:
    """File a store-history mark on the calculation running now: that of the
    open recorder whose innermost calculation began last."""
    active = None
    for recorder in _open_recorders:
        frames = recorder._frames
        if frames and (active is None or frames[-1].number > active._frames[-1].number):
            active = recorder
    if active is not None:
        active._frames[-1].data.store_marks[StoreMark(kind, variable)] = None


def _start_recording(recorder: "DependencyRecorder") -> None:
    _open_recorders.append(recorder)
    store_history_module._mark_listener = _note_store_mark


def _stop_recording(recorder: "DependencyRecorder") -> None:
    if recorder in _open_recorders:
        _open_recorders.remove(recorder)
    if not _open_recorders:
        store_history_module._mark_listener = None


def _storing_path(simulation: "Simulation", branch_name: str) -> BranchPath:
    """The branch path of the simulation whose values ``simulation``'s
    holders store under ``branch_name``: ``simulation`` itself or the
    nearest simulation it was branched from with that name, as
    ``Holder.get_array`` looks them up."""
    current = simulation
    seen = set()
    while current is not None and id(current) not in seen:
        if current.branch_name == branch_name:
            return _branch_path(current)
        seen.add(id(current))
        current = getattr(current, "parent_branch", None)
    if branch_name == "default":
        return ("default",)
    # A name that is neither the simulation's nor an ancestor's: keep it
    # apart from the simulation's own values.
    return _branch_path(simulation)[:-1] + (branch_name,)


def _same_array(first: Any, second: Any) -> bool:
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
    except Exception:
        return False


class _Data:
    """What a calculation, or a key, read and noted. Each field is an
    ordered set (a dict whose values are ``None``)."""

    __slots__ = (
        "reads",
        "parameter_paths",
        "known_periods_reads",
        "branch_inputs",
        "current_law_calls",
        "store_marks",
        "created_simulation",
        "order_only_reads",
        "order_only_known_periods",
    )

    def __init__(self) -> None:
        self.reads: Dict[DependencyKey, None] = {}
        self.parameter_paths: Dict[str, None] = {}
        self.known_periods_reads: Dict[KnownPeriodsRead, None] = {}
        self.branch_inputs: Dict[DependencyKey, None] = {}
        self.current_law_calls: Dict[CurrentLawCallRecord, None] = {}
        self.store_marks: Dict[StoreMark, None] = {}
        self.created_simulation = False
        self.order_only_reads: Dict[DependencyKey, None] = {}
        self.order_only_known_periods: Dict[KnownPeriodsRead, None] = {}

    def take(self, other: "_Data", key: Optional[DependencyKey] = None) -> None:
        """Add everything ``other`` holds, leaving out reads of ``key``."""
        for read in other.reads:
            if read != key:
                self.reads[read] = None
        self.parameter_paths.update(other.parameter_paths)
        self.known_periods_reads.update(other.known_periods_reads)
        self.branch_inputs.update(other.branch_inputs)
        self.current_law_calls.update(other.current_law_calls)
        self.store_marks.update(other.store_marks)
        self.created_simulation = self.created_simulation or other.created_simulation
        for read in other.order_only_reads:
            if read != key:
                self.order_only_reads[read] = None
        self.order_only_known_periods.update(other.order_only_known_periods)

    def take_reads_so_far(self, other: "_Data", key: DependencyKey) -> None:
        """What a value stored by ``other``'s calculation was calculated from."""
        for read in other.reads:
            if read != key:
                self.reads[read] = None
        self.parameter_paths.update(other.parameter_paths)
        self.known_periods_reads.update(other.known_periods_reads)


class _Frame:
    """A calculation running: its simulation, variable and period, the key
    it stored its value under (once stored), and what it read."""

    __slots__ = (
        "simulation",
        "variable",
        "period",
        "own_key",
        "number",
        "key",
        "data",
        "stores_made",
        "system_changes",
        "_storage_period",
    )

    _UNKNOWN = object()

    def __init__(
        self, simulation: "Simulation", variable: str, period: Any, own_key: bool
    ) -> None:
        self.simulation = simulation
        self.variable = variable
        self.period = period
        # Whether the calculation's value is the plain value at its period
        # (``calculate`` and ``_calculate``), not a sum or share that may be
        # left unstored (``calculate_add``, ``calculate_divide``).
        self.own_key = own_key
        self.number = next(_frame_numbers)
        self.key: Optional[DependencyKey] = None
        self.data = _Data()
        # Keys this calculation stored for something else, and branch paths
        # whose system it replaced: they get its key when it ends.
        self.stores_made: List[DependencyKey] = []
        self.system_changes: List[BranchPath] = []
        self._storage_period: Any = _Frame._UNKNOWN

    def storage_period(self, holder: "Holder") -> Optional[periods.Period]:
        if self._storage_period is _Frame._UNKNOWN:
            try:
                self._storage_period = holder._storage_period(self.period)
            except Exception:
                self._storage_period = None
        return self._storage_period


class _KeyState:
    __slots__ = ("data", "stored", "is_input", "stores", "stored_twice")

    def __init__(self) -> None:
        self.data = _Data()
        self.stored = False
        self.is_input = False
        self.stores = 0
        self.stored_twice = False


class _SystemChangeState:
    __slots__ = ("changed_by", "data")

    def __init__(self) -> None:
        self.changed_by: Dict[DependencyKey, None] = {}
        self.data = _Data()


class DependencyRecorder(SimpleTracer):
    """Records, for each value stored while it is installed, what the value
    was calculated from. Install it with :meth:`Simulation.record_dependencies`;
    :meth:`record` gives what it has recorded so far as a
    :class:`~policyengine_core.simulations.dependency_record.DependencyRecord`.

    It is a ``SimpleTracer``: its ``stack`` is the tracer stack core's cycle,
    spiral and ``requires_computation_after`` checks read. It keeps no
    arrays, values or times.
    """

    def __init__(self) -> None:
        super().__init__()
        self._frames: List[_Frame] = []
        self._keys: Dict[DependencyKey, _KeyState] = {}
        self._branch_creations: Dict[BranchPath, int] = {}
        self._system_changes: Dict[BranchPath, _SystemChangeState] = {}
        # The key the latest store-history record was filed under, and the
        # calculation it was bound to, for the ``_set`` that wrote it.
        self._last_store: Optional[Tuple[Any, DependencyKey, Optional[_Frame]]] = None
        # Branches core made for its current-law copy, whose system
        # assignment that follows is not a formula's change.
        self._current_law_copies: Dict[int, Any] = {}
        # Each recorded simulation, with its ``trace`` and tracer before the
        # block, in the order recording reached it (see
        # ``Simulation.record_dependencies``).
        self._before: Dict[int, Tuple["Simulation", bool, Any]] = {}

    # ----- The tracer interface ----- #

    def record_parameter_access(
        self, parameter: str, period: Any = None, branch_name: str = None, value=None
    ) -> None:
        if self._frames:
            self._frames[-1].data.parameter_paths[parameter] = None

    def record_current_law_call(
        self,
        call: str,
        variable: Optional[str],
        period: Optional[periods.Period],
        branch_name: str = "default",
    ) -> None:
        if not self._frames:
            return
        self._frames[-1].data.current_law_calls[
            CurrentLawCallRecord(
                call,
                variable,
                None if period is None else PeriodKey.from_period(period),
            )
        ] = None

    # ----- The record ----- #

    def record(self) -> DependencyRecord:
        """What has been recorded so far."""
        keys = {}
        for key, state in self._keys.items():
            data = state.data
            marks = dict(data.store_marks)
            if not state.stored:
                marks[StoreMark(NO_VALUE)] = None
            keys[key] = KeyRecord(
                reads=tuple(data.reads),
                parameter_paths=tuple(data.parameter_paths),
                known_periods_reads=tuple(data.known_periods_reads),
                branch_inputs=tuple(data.branch_inputs),
                current_law_calls=tuple(data.current_law_calls),
                store_marks=tuple(marks),
                is_input=state.is_input,
                stored_twice=state.stored_twice,
                created_simulation=data.created_simulation,
                order_only_reads=tuple(data.order_only_reads),
                order_only_known_periods=tuple(data.order_only_known_periods),
            )
        return DependencyRecord(
            keys=keys,
            branch_creations=dict(self._branch_creations),
            system_changes={
                path: SystemChange(
                    changed_by=tuple(change.changed_by),
                    reads=tuple(change.data.reads),
                    parameter_paths=tuple(change.data.parameter_paths),
                )
                for path, change in self._system_changes.items()
            },
        )

    # ----- Calculations (called by ``Simulation``) ----- #

    def _open(
        self,
        simulation: "Simulation",
        variable: str,
        period: Any,
        own_key: bool = True,
        abolition_switch: bool = False,
    ) -> _Frame:
        frame = _Frame(simulation, variable, period, own_key)
        if abolition_switch:
            # ``_calculate`` reads the variable's abolition switch, if the
            # system has one, without tracing it.
            path = _abolition_switch(simulation, variable)
            if path is not None:
                frame.data.parameter_paths[path] = None
        self._frames.append(frame)
        return frame

    def _close(self, frame: _Frame) -> None:
        frames = self._frames
        for index in range(len(frames) - 1, -1, -1):
            if frames[index] is frame:
                break
        else:
            return
        # Calculations an error left open above it end first.
        while len(frames) > index:
            self._finish(frames.pop())

    def _finish(self, frame: _Frame) -> None:
        parent = self._frames[-1] if self._frames else None
        key = frame.key
        if key is None and frame.own_key:
            own = self._own_key(frame)
            # A value recorded earlier in this run (a result calculated again
            # or recalled), or one served without any read the recorder sees
            # (a country package's own storage, say): the caller read it.
            if own is not None and (own in self._keys or not frame.data.reads):
                key = own
        if key is None:
            if parent is not None:
                parent.data.take(frame.data)
                parent.stores_made.extend(frame.stores_made)
                parent.system_changes.extend(frame.system_changes)
            return
        state = self._keys.get(key)
        if state is not None:
            state.data.take(frame.data, key)
        elif parent is not None:
            # Never stored: hand on what it read, and that it read the key.
            parent.data.take(frame.data)
        for stored in frame.stores_made:
            if stored != key:
                self._state(stored).data.reads[key] = None
        for path in frame.system_changes:
            self._system_changes[path].changed_by[key] = None
        if parent is not None:
            parent.data.reads[key] = None

    def _own_key(self, frame: _Frame) -> Optional[DependencyKey]:
        try:
            holder = frame.simulation.get_holder(frame.variable)
        except Exception:
            return None
        period = frame.storage_period(holder)
        if period is None:
            return None
        return DependencyKey(
            _branch_path(frame.simulation),
            frame.variable,
            PeriodKey.from_period(period),
        )

    def _state(self, key: DependencyKey) -> _KeyState:
        state = self._keys.get(key)
        if state is None:
            state = self._keys[key] = _KeyState()
        return state

    # ----- Stores (called by ``Holder``) ----- #

    def _note_store(self, holder: "Holder", period: Any) -> None:
        """A store-history record for ``holder``'s variable at ``period``,
        with or without a value (``Holder._record_store``)."""
        simulation = holder.simulation
        variable = holder.variable.name
        stored_period = holder._storage_period(period)
        key = DependencyKey(
            _branch_path(simulation), variable, PeriodKey.from_period(stored_period)
        )
        state = self._state(key)
        bound = None
        for frame in reversed(self._frames):
            if (
                frame.simulation is simulation
                and frame.variable == variable
                and frame.storage_period(holder) == stored_period
            ):
                bound = frame
                break
        if bound is not None:
            if bound.key is None:
                bound.key = key
        elif self._frames:
            storer = self._frames[-1]
            state.data.take_reads_so_far(storer.data, key)
            storer.stores_made.append(key)
        self._last_store = (holder, key, bound)

    def _note_value_stored(
        self,
        holder: "Holder",
        period: Any,
        branch_name: str,
        value: Any,
        previous: Any,
        is_input: bool,
    ) -> None:
        """``Holder._set`` kept ``value`` (``previous`` is what was stored
        under the same key before, if anything)."""
        last, self._last_store = self._last_store, None
        simulation = holder.simulation
        if (
            last is not None
            and last[0] is holder
            and (branch_name == simulation.branch_name)
        ):
            _holder, key, bound = last
        else:
            key = DependencyKey(
                _storing_path(simulation, branch_name),
                holder.variable.name,
                PeriodKey.from_period(holder._storage_period(period)),
            )
            bound = None
        state = self._state(key)
        if (state.stores or previous is not None) and (
            previous is None or not _same_array(previous, value)
        ):
            state.stored_twice = True
        state.stores += 1
        state.stored = True
        state.is_input = bool(is_input)
        if (
            is_input
            and bound is None
            and self._frames
            and self._frames[-1].simulation is not simulation
        ):
            self._frames[-1].data.branch_inputs[key] = None

    # ----- Reads (called by ``Holder``) ----- #

    def _note_stored_read(
        self, holder: "Holder", period: Any, branch_name: str
    ) -> None:
        """``Holder.get_array(period, branch_name)``: a read of the value it
        returns, if any."""
        if not self._frames:
            return
        try:
            period = periods.period(period)
            storing = holder._branch_storing(period, branch_name)
            if storing is None:
                return
            key = DependencyKey(
                _storing_path(holder.simulation, storing),
                holder.variable.name,
                PeriodKey.from_period(holder._storage_period(period)),
            )
        except Exception:
            return
        data = self._frames[-1].data
        if _order_only.get():
            data.order_only_reads[key] = None
        else:
            data.reads[key] = None

    def _note_known_periods_read(self, holder: "Holder") -> None:
        """A list of the periods for which ``holder``'s variable holds a value
        (or an input)."""
        if not self._frames:
            return
        read = KnownPeriodsRead(_branch_path(holder.simulation), holder.variable.name)
        data = self._frames[-1].data
        if _order_only.get():
            data.order_only_known_periods[read] = None
        else:
            data.known_periods_reads[read] = None

    # ----- Simulations (called by ``Simulation``) ----- #

    def _branch_created(
        self,
        parent: "Simulation",
        branch: "Simulation",
        clone_system: bool,
        current_law_copy: bool,
    ) -> None:
        path = _branch_path(branch)
        self._branch_creations[path] = self._branch_creations.get(path, 0) + 1
        before = self._before.get(id(parent))
        self._before[id(branch)] = (
            branch,
            False if before is None else before[1],
            None,
        )
        if current_law_copy:
            self._current_law_copies[id(branch)] = branch
        if clone_system:
            self._system_changed(path)

    def _system_assigned(self, simulation: "Simulation") -> None:
        """``tax_benefit_system`` was assigned on a recorded simulation."""
        if self._current_law_copies.pop(id(simulation), None) is simulation:
            return
        self._system_changed(_branch_path(simulation))

    def _system_changed(self, path: BranchPath) -> None:
        if not self._frames:
            # Not a formula's doing: the caller set the run up this way.
            return
        frame = self._frames[-1]
        change = self._system_changes.get(path)
        if change is None:
            change = self._system_changes[path] = _SystemChangeState()
        change.data.take_reads_so_far(frame.data, None)
        frame.system_changes.append(path)

    def _note_outside_simulation(self) -> None:
        """A formula built or calculated a simulation this recorder does not
        record."""
        if self._frames:
            self._frames[-1].data.created_simulation = True


def _abolition_switch(simulation: "Simulation", variable: str) -> Optional[str]:
    """The path of ``variable``'s abolition switch, if the simulation's
    system has one."""
    try:
        node = simulation.tax_benefit_system.parameters
        for name in ("gov", "abolitions"):
            node = node.children[name]
        if variable in node.children:
            return f"gov.abolitions.{variable}"
    except Exception:
        pass
    return None
