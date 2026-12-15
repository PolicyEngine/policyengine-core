"""The dependency recorder: a tracer that records what each stored value
was calculated from (see :meth:`Simulation.record_dependencies`).

While a simulation records, its tracer is a :class:`RecordingTracer` that
passes formulas' parameter reads and declared current-law calls to the
recorder. Each keeps a tracer stack for core's cycle, spiral and
``requires_computation_after`` checks, shared by the simulations an
unrecorded run would give one tracer, so those checks see what they see in
an unrecorded run. Core also calls the recorder, through one attribute check
(``_dependency_recorder``) that finds nothing on a simulation that is not
recording, where a calculation begins and ends (``calculate``,
``_calculate``, ``calculate_add`` and ``calculate_divide``), where a holder
stores a value or a store-history record, where a holder's stored values or
known periods are read, and where a branch is made.

The recorder keeps a stack of open calculations of its own, across every
simulation it records. What a calculation reads goes to the innermost one
open. A value stored for the variable and period of an open calculation in
the same simulation, under its own branch name, is that calculation's key:
when the calculation ends, its reads are filed under the key and the
calculation that called it reads the key. A calculation that stores nothing
for itself (a stock read at another period, say) hands what it read to its
caller. A value stored for anything else (an input a formula sets on a
branch, a value stored under another branch name, or a value a country
package's code stores) reads what the innermost calculation had read so
far, and that calculation's key. A store-history record with no value
stored is the key of a calculation whose own result was returned but not
kept; one written for anything else is a mark on the calculation running
(``store_record``), and one core writes again for an input after a drop
is neither.

The recorder keeps no simulation alive: it refers to the simulations it
records weakly, and to none once its block has ended.

The recorder assumes calculations run in one thread at a time, as
``SimpleTracer`` does.
"""

from __future__ import annotations

import itertools
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import local
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from policyengine_core import periods
from policyengine_core._calculation_counts import _branch_path
from policyengine_core.data_storage import store_history as store_history_module
from policyengine_core.simulations.current_law_values import PeriodKey
from policyengine_core.simulations.dependency_record import (
    DERIVED,
    NO_VALUE,
    STORE_RECORD,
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
    from contextlib import AbstractContextManager

    from policyengine_core.holders import Holder
    from policyengine_core.simulations import Simulation

__all__ = ["DependencyRecorder", "RecordingTracer", "order_only_check"]

# The calculation running when the innermost ``order_only_check`` block began:
# the reads it makes itself in the block are order-only.
_order_only: ContextVar[_Frame | None] = ContextVar(
    "dependency_recorder_order_only", default=None
)


@contextmanager
def order_only_check() -> Iterator[None]:
    """Mark the reads made inside the block as deciding only the order of
    calculations, not any value.

    A stored value read (``Holder.get_array``) or a list of known or input
    periods (``Holder.get_known_periods``, ``Holder.get_input_periods``)
    that the calculation running when the block begins makes inside it is
    recorded in ``order_only_reads`` or ``order_only_known_periods``, not as
    something the value calculated depends on. A calculation started inside
    the block is recorded as usual: its own reads are not order-only, and
    the calculation that started it reads its result as usual. Use it for
    checks such as "has this been calculated yet?" whose answer changes when
    a calculation runs, not what it calculates.
    """
    token = _order_only.set(_innermost_frame())
    try:
        yield
    finally:
        _order_only.reset(token)


_frame_numbers = itertools.count()

# Recorders whose ``record_dependencies`` block is open, for the
# store-history marks, which reach no simulation (see ``_note_store_mark``).
_open_recorders: list[DependencyRecorder] = []


def _innermost_frame() -> _Frame | None:
    """The calculation running now, in any open recorder: the innermost
    open calculation that began last.
    """
    innermost = None
    for recorder in _open_recorders:
        frames = recorder._frames
        if frames and (innermost is None or frames[-1].number > innermost.number):
            innermost = frames[-1]
    return innermost


def _note_store_mark(kind: str, variable: str | None) -> None:
    """File a store-history mark on the calculation running now."""
    frame = _innermost_frame()
    if frame is not None:
        frame.data.store_marks[StoreMark(kind, variable)] = None


def _start_recording(recorder: DependencyRecorder) -> None:
    _open_recorders.append(recorder)
    store_history_module._mark_listener = _note_store_mark


def _stop_recording(recorder: DependencyRecorder) -> None:
    if recorder in _open_recorders:
        _open_recorders.remove(recorder)
    if not _open_recorders:
        store_history_module._mark_listener = None


def _storing_path(simulation: Simulation, branch_name: str) -> BranchPath:
    """The branch path of the simulation whose values ``simulation``'s
    holders store under ``branch_name``: ``simulation`` itself or the
    nearest simulation it was branched from with that name, as
    ``Holder.get_array`` looks them up.
    """
    current = simulation
    seen = set()
    while current is not None and id(current) not in seen:
        if current.branch_name == branch_name:
            return _branch_path(current)
        seen.add(id(current))
        current = getattr(current, "parent_branch", None)
    if branch_name == "default":
        return ("default",)
    # A name that is neither the simulation's nor an ancestor's (such as a
    # name a country package stores a value's sources under): a sibling of
    # the simulation, so its values are kept apart from the simulation's own
    # and no prefix of the simulation's path reaches them.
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
    ordered set (a dict whose values are ``None``).
    """

    __slots__ = (
        "branch_inputs",
        "created_simulation",
        "current_law_calls",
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
        self.known_periods_reads.update(other.known_periods_reads)
        self.branch_inputs.update(other.branch_inputs)
        self.current_law_calls.update(other.current_law_calls)
        self.store_marks.update(other.store_marks)
        self.created_simulation = self.created_simulation or other.created_simulation
        for read in other.order_only_reads:
            if read != key:
                self.order_only_reads[read] = None
        self.order_only_known_periods.update(other.order_only_known_periods)

    def take_reads_so_far(self, other: _Data, key: DependencyKey) -> None:
        """What a value stored by ``other``'s calculation was calculated from."""
        for read in other.reads:
            if read != key:
                self.reads[read] = None
        self.parameter_paths.update(other.parameter_paths)
        self.known_periods_reads.update(other.known_periods_reads)


class _Frame:
    """A calculation running: its simulation, variable and period, the key
    it stored its value under (once stored), and what it read.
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
        self, simulation: Simulation, variable: str, period: Any, own_key: bool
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
            except Exception:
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


class RecordingTracer(SimpleTracer):
    """The tracer of a simulation while :meth:`Simulation.record_dependencies`
    records it. It passes formulas' parameter reads and declared current-law
    calls to its recorder, and keeps a tracer stack for core's cycle, spiral
    and ``requires_computation_after`` checks. Simulations that would share a
    tracer in an unrecorded run (a simulation and its current-law copy, say)
    share one; a branch ``get_branch`` makes of an untraced simulation gets
    its own, as it would get its own ``SimpleTracer``.

    It is not a ``FullTracer``: it keeps no trees of calculations, so tools
    that read them (computation logs, ``tools.dependency_map``) do not work
    on a simulation while it is recorded.
    """

    def __init__(self, recorder: DependencyRecorder) -> None:
        super().__init__()
        self.recorder = recorder
        self._requests: dict[str, int] = {}

    def record_calculation_start(
        self, variable: str, period: Any, branch_name: str = "default"
    ) -> None:
        super().record_calculation_start(variable, period, branch_name)
        self._requests[variable] = self._requests.get(variable, 0) + 1

    def get_nb_requests(self, variable: str) -> int:
        """How many calculations of ``variable`` began here while recorded
        (``Holder.get_memory_usage`` reads it of any traced simulation).
        """
        return self._requests.get(variable, 0)

    def record_parameter_access(
        self, parameter: str, period: Any = None, branch_name: str = None, value=None
    ) -> None:
        self.recorder.record_parameter_access(parameter, period, branch_name, value)

    def record_current_law_call(
        self,
        call: str,
        variable: str | None,
        period: periods.Period | None,
        branch_name: str = "default",
    ) -> None:
        self.recorder.record_current_law_call(call, variable, period, branch_name)

    def __reduce__(self):
        # In a copy or pickle of a simulation made during the block, which is
        # not recorded (``DependencyRecorder.__reduce__``), an empty
        # ``SimpleTracer`` stands in.
        return (SimpleTracer, ())


def _no_recorder() -> None:
    """What a copied or unpickled :class:`DependencyRecorder` becomes."""
    return


class DependencyRecorder:
    """Records, for each value stored while it is installed, what the value
    was calculated from. Install it with :meth:`Simulation.record_dependencies`;
    :meth:`record` gives what it has recorded so far as a
    :class:`~policyengine_core.simulations.dependency_record.DependencyRecord`.

    Each recorded simulation's tracer is a :class:`RecordingTracer` that
    reports to it. It keeps no arrays, values or times, and no simulation
    alive.
    """

    def __reduce__(self):
        # A copy or pickle of a simulation made during the block is not
        # recorded, as a clone is not: it has no recorder.
        return (_no_recorder, ())

    def __init__(self) -> None:
        self._frames: list[_Frame] = []
        self._reentry = local()
        self._keys: dict[DependencyKey, _KeyState] = {}
        self._branch_creations: dict[BranchPath, int] = {}
        self._system_changes: dict[BranchPath, _SystemChangeState] = {}
        # The holder whose ``_set`` is storing a value: its store-history
        # record is filed when the value is (``_note_value_stored``).
        self._setting: Holder | None = None
        # Set while a holder records its inputs again (``_record_inputs``).
        self._replaying = 0
        # Branches core made for its current-law copy, whose system
        # assignment that follows is not a formula's change.
        self._current_law_copies: dict[int, weakref.ref] = {}
        # Each recorded simulation, with whether it was traced and its tracer
        # before the block (none for a branch made during it), in the order
        # recording reached it (see ``Simulation.record_dependencies``).
        self._recorded: dict[int, tuple[weakref.ref, bool, Any]] = {}
        # The recording tracer that stands in for each tracer a recorded
        # simulation had, so simulations sharing one share a stack.
        self._stand_ins: dict[int, tuple[Any, RecordingTracer]] = {}

    # ----- What recorded simulations' tracers pass on ----- #

    def record_parameter_access(
        self, parameter: str, period: Any = None, branch_name: str = None, value=None
    ) -> None:
        if self._frames:
            self._frames[-1].data.parameter_paths[parameter] = None

    def record_current_law_call(
        self,
        call: str,
        variable: str | None,
        period: periods.Period | None,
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

    def _recording_frame(
        self,
        simulation: Simulation,
        variable: str,
        period: periods.Period | None,
        *,
        own_key: bool = False,
    ) -> AbstractContextManager[None] | None:
        """Return a frame for the first call and None for its direct re-entry.

        The direct call back into Core consumes the marker before any child
        calculation can see it. Branches share a recorder and can run in a
        worker thread, so the marker belongs to the calling thread.
        """
        if getattr(self._reentry, "simulation", None) is simulation:
            self._reentry.simulation = None
            return None
        return self._record_call(simulation, variable, period, own_key=own_key)

    @contextmanager
    def _record_call(
        self,
        simulation: Simulation,
        variable: str,
        period: periods.Period | None,
        *,
        own_key: bool,
    ) -> Iterator[None]:
        # Only _calculate reads the abolition switch and returns the plain value.
        frame = self._open(
            simulation, variable, period, own_key=own_key, abolition_switch=own_key
        )
        try:
            self._reentry.simulation = simulation
            yield
        finally:
            self._reentry.simulation = None
            self._close(frame)

    def _open(
        self,
        simulation: Simulation,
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

    def _own_key(self, frame: _Frame) -> DependencyKey | None:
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

    def _calculation_storing(
        self, holder: Holder, stored_period: periods.Period
    ) -> _Frame | None:
        """The innermost open calculation of ``holder``'s variable, in its
        simulation, whose value is stored at ``stored_period``.
        """
        simulation = holder.simulation
        variable = holder.variable.name
        for frame in reversed(self._frames):
            if (
                frame.simulation is simulation
                and frame.variable == variable
                and frame.storage_period(holder) == stored_period
            ):
                return frame
        return None

    def _note_store(self, holder: Holder, period: Any) -> None:
        """A store-history record for ``holder``'s variable at ``period``
        (``Holder._record_store``).

        The record ``Holder._set`` makes for the value it stores is filed
        with that value (``_note_value_stored``), and the records core makes
        again for inputs after dropping what a simulation calculated
        (``Holder._record_inputs``) are not a calculation's. Any other
        stores no value: a calculation's own result returned but not kept,
        which is that calculation's key, with no value; or a record for
        anything else (a country package's record for another variable, so
        that a value is calculated again when an input appears there), a
        ``store_record`` mark on the calculation running.
        """
        if self._setting is holder:
            self._setting = None
            return
        if self._replaying:
            return
        stored_period = holder._storage_period(period)
        key = DependencyKey(
            _branch_path(holder.simulation),
            holder.variable.name,
            PeriodKey.from_period(stored_period),
        )
        frame = self._calculation_storing(holder, stored_period)
        if frame is not None:
            if frame.key is None:
                frame.key = key
                self._state(key)
        elif self._frames:
            mark = StoreMark(STORE_RECORD, key=key)
            self._frames[-1].data.store_marks[mark] = None

    def _note_value_stored(
        self,
        holder: Holder,
        period: Any,
        branch_name: str,
        value: Any,
        previous: Any,
        is_input: bool,
    ) -> None:
        """``Holder._set`` kept ``value`` under ``branch_name``
        (``previous`` is what was stored under the same key before, if
        anything). ``Holder._set`` has already set ``_setting`` back.
        """
        simulation = holder.simulation
        stored_period = holder._storage_period(period)
        key = DependencyKey(
            _storing_path(simulation, branch_name),
            holder.variable.name,
            PeriodKey.from_period(stored_period),
        )
        state = self._state(key)
        frame = None
        if branch_name == simulation.branch_name:
            frame = self._calculation_storing(holder, stored_period)
        if frame is not None:
            if frame.key is None:
                frame.key = key
        elif self._frames:
            # Stored by the calculation running, for something else.
            storer = self._frames[-1]
            state.data.take_reads_so_far(storer.data, key)
            storer.stores_made.append(key)
        if (state.stores or previous is not None) and (
            previous is None or not _same_array(previous, value)
        ):
            state.stored_twice = True
        state.stores += 1
        state.stored = True
        state.is_input = bool(is_input)
        if (
            is_input
            and frame is None
            and self._frames
            and self._frames[-1].simulation is not simulation
        ):
            self._frames[-1].data.branch_inputs[key] = None

    # ----- Reads (called by ``Holder``) ----- #

    def _note_stored_read(self, holder: Holder, period: Any, branch_name: str) -> None:
        """``Holder.get_array(period, branch_name)``: a read of the value it
        returns, if any.
        """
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
        frame = self._frames[-1]
        if _order_only.get() is frame:
            frame.data.order_only_reads[key] = None
        else:
            frame.data.reads[key] = None

    def _note_known_periods_read(self, holder: Holder) -> None:
        """A list of the periods for which ``holder``'s variable holds a value
        (or an input).
        """
        if not self._frames:
            return
        read = KnownPeriodsRead(_branch_path(holder.simulation), holder.variable.name)
        frame = self._frames[-1]
        if _order_only.get() is frame:
            frame.data.order_only_known_periods[read] = None
        else:
            frame.data.known_periods_reads[read] = None

    # ----- Simulations (called by ``Simulation``) ----- #

    def _branch_created(
        self,
        parent: Simulation,
        branch: Simulation,
        clone_system: bool,
        current_law_copy: bool,
    ) -> None:
        path = _branch_path(branch)
        self._branch_creations[path] = self._branch_creations.get(path, 0) + 1
        traced = self._traced_before(parent)
        self._note_recorded(branch, traced, None)
        if not traced:
            # An untraced simulation's branch has a tracer, and a tracer
            # stack, of its own (``get_branch`` gave it the parent's because
            # the parent is traced while recorded). Core's current-law copy
            # then shares its parent's, as it does untraced.
            branch.tracer = RecordingTracer(self)
        if current_law_copy:
            self._current_law_copies[id(branch)] = weakref.ref(branch)
        if clone_system:
            self._system_changed(path)

    def _system_assigned(self, simulation: Simulation) -> None:
        """``tax_benefit_system`` was assigned on a recorded simulation."""
        copy = self._current_law_copies.pop(id(simulation), None)
        if copy is not None and copy() is simulation:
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

    def _note_recorded(self, simulation: Simulation, traced: bool, tracer: Any) -> None:
        """Remember, weakly, that ``simulation`` is recorded, whether it was
        traced before, and the tracer it had (``None`` for a branch made
        while recording).
        """
        # Last in order (a simulation freed earlier may have had its id).
        self._recorded.pop(id(simulation), None)
        self._recorded[id(simulation)] = (weakref.ref(simulation), traced, tracer)

    def _traced_before(self, simulation: Simulation) -> bool:
        entry = self._recorded.get(id(simulation))
        return entry is not None and entry[0]() is simulation and entry[1]

    def _recorded_simulations(self) -> Iterator[tuple[Simulation, bool, Any]]:
        """The recorded simulations still alive, in the order recording
        reached them, each with whether it was traced and its tracer before
        the block.
        """
        for reference, traced, tracer in list(self._recorded.values()):
            simulation = reference()
            if simulation is not None:
                yield simulation, traced, tracer

    def _tracer_for(self, simulation: Simulation) -> RecordingTracer:
        """The tracer ``simulation`` has while recorded: the one it has
        already, or, for a simulation recorded from the block's start, the
        one standing in for the tracer it had then, shared with the other
        simulations that had that tracer. A branch made during the block
        gets its tracer from ``get_branch`` and ``_branch_created``.
        """
        current = simulation.__dict__.get("tracer")
        if isinstance(current, RecordingTracer) and current.recorder is self:
            return current
        entry = self._recorded.get(id(simulation))
        tracer = None
        if entry is not None and entry[0]() is simulation:
            tracer = entry[2]
        if tracer is None:
            return RecordingTracer(self)
        entry = self._stand_ins.get(id(tracer))
        if entry is None or entry[0] is not tracer:
            entry = self._stand_ins[id(tracer)] = (tracer, RecordingTracer(self))
        return entry[1]

    def _forget_simulations(self) -> None:
        """Drop every reference to a simulation or its tracers: the block
        has ended.
        """
        self._recorded.clear()
        self._stand_ins.clear()
        self._current_law_copies.clear()
        self._setting = None

    def _note_outside_simulation(self) -> None:
        """A formula built or calculated a simulation this recorder does not
        record.
        """
        if self._frames:
            self._frames[-1].data.created_simulation = True


def _abolition_switch(simulation: Simulation, variable: str) -> str | None:
    """The path of ``variable``'s abolition switch, if the simulation's
    system has one.
    """
    try:
        node = simulation.tax_benefit_system.parameters
        for name in ("gov", "abolitions"):
            node = node.children[name]
        if variable in node.children:
            return f"gov.abolitions.{variable}"
    except Exception:
        pass
    return None
