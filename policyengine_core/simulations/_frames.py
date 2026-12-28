"""Records of the calculations running in each context, and of what they read."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock, get_ident
from typing import TYPE_CHECKING, Self, cast

import numpy as np

from policyengine_core.enums import EnumArray

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.periods import Period
    from policyengine_core.simulations.simulation import Simulation

# The simulation whose formula is running. When that formula calculates a
# value in another simulation (a branch it created, say), what the formula
# returns, and so what its simulation stores, may be calculated from the other
# simulation's values: ``calculate`` then merges the other's store history into
# this one's (see ``StoreHistory``).
_formula_simulation: ContextVar[Simulation | None] = ContextVar(
    "_formula_simulation", default=None
)

# How many times ``calculate`` runs a calculation again when an input set on
# the simulation while it ran (by a formula, say) dropped values. A formula
# that changes an input on every run is kept from looping; its last result is
# returned but not kept.
_RERUNS_AFTER_INPUT_CHANGE = 10

# The calculations running in this context, innermost last (``_Frame``).
_calculation_frames: ContextVar[tuple] = ContextVar("_calculation_frames", default=())

# Only these frames try to keep work that the stale shared frame refused.
# Context-free activity anywhere prevents that optional cache write, without
# changing ordinary frames' scoped read tracking or convergence decisions.
_restricted_frames = set()
_restricted_frames_lock = Lock()


@dataclass
class _FrameActivityState:
    """Counts the calculation frames read and change, in every simulation.

    - ``unobserved_activity_generation``: how many times activity outside
      every frame has been noted. Activity between restricted calculations
      must also invalidate their shared attempt cache, even when no
      restricted child is currently running.
    - ``open_dependency_recordings``: how many ``record_dependencies``
      blocks are open, in any simulation. While one is, a simulation that
      is not recorded tells the recorder of a formula that built it or
      calculated in it (``_note_unrecorded_simulation``).
    """

    unobserved_activity_generation: int = 0
    open_dependency_recordings: int = 0


frame_activity_state = _FrameActivityState()
"""The counts now: functions here change its attributes, and readers read
them through it, so every module sees one value."""


def _note_unobserved_activity() -> None:
    with _restricted_frames_lock:
        frame_activity_state.unobserved_activity_generation += 1
        for frame in _restricted_frames:
            frame.unobserved_activity = True


@dataclass
class _AttemptResult:
    """Read-only work reusable within one stale attempt, with its dependencies."""

    array: ArrayLike
    epoch: int
    inputs_set: int
    reads: tuple
    registrations: tuple
    activity_generation: int

    def is_current(self, simulation: Simulation) -> bool:
        return (
            self.activity_generation
            == frame_activity_state.unobserved_activity_generation
            and self.epoch == simulation._input_epoch
            and self.inputs_set == simulation._inputs_set
            and all(
                other._input_epoch == epoch and other._inputs_set == inputs_set
                for other, epoch, inputs_set in self.reads
            )
            and all(
                parent.branches.get(name) is branch
                for parent, name, branch in self.registrations
            )
        )


class _Frame:
    """A calculation running in ``simulation``.

    ``start`` is the simulation's ``_input_epoch`` when the calculation (last)
    began, and ``reads`` holds, for each other simulation it got a value
    from, directly or through the calculations it called, that simulation's
    ``_input_epoch`` when the calculation that produced the value began. If
    any of those has changed since (a drop there), the value may come from a
    replaced one, and so may what the frame calculates from it, which is then
    not kept (:meth:`is_stale`).

    Used as a context manager: entering pushes the frame on
    ``_calculation_frames`` and lists it in the simulation's
    ``_open_frames``, so that a value read in a thread with no frame reaches
    the frames waiting for it (``_hand_to_waiting_ancestors``). Leaving,
    whatever way the calculation ends (a value, an early default, an error),
    tells the caller what it read (``_hand_to_caller``). A class with slots,
    not a generator or a dict: one runs for every calculation.
    """

    __slots__ = (
        "attempt_cache",
        "branch_identities",
        "carried_branches",
        "changes",
        "created_branches",
        "drop_epochs",
        "inputs_set",
        "outer",
        "reads",
        "registrations",
        "registry",
        "simulation",
        "stale_parent",
        "start",
        "thread",
        "token",
        "uncached_fallbacks",
        "unobserved_activity",
        "untracked_changes",
    )

    def __init__(self, simulation: Simulation, *, stale_parent: bool = False) -> None:
        self.simulation = simulation
        self.created_branches = {}
        self.carried_branches = {}
        self.stale_parent = stale_parent

    def restart(self) -> None:
        """Begin again, as when the calculation runs again."""
        self.start = self.simulation._input_epoch
        self.inputs_set = self.simulation._inputs_set
        self.reads = {}
        # Capture this calculation's named path before its formula can
        # replace a registration. Foreign callers inherit these exact links.
        self.registrations = _branch_registrations(self.simulation)
        self.changes = []
        self.drop_epochs = {}
        self.untracked_changes = False
        self.unobserved_activity = False
        self.branch_identities = {}
        # Restricted children share this dictionary only until this attempt
        # restarts. Foreign results never enter persistent caches this way.
        self.attempt_cache = {}
        # Cache eligibility belongs to the requested value, not to every
        # formula sharing this frame. A retry may find a real source input.
        self.uncached_fallbacks = set()
        # Retain only creations whose original registration still names
        # the same object. Saved or replaced snapshots keep their identities.
        self.carried_branches = _registered_creations(
            self.carried_branches | self.created_branches
        )
        self.created_branches = {}

    def note_branch(self, simulation: Simulation) -> None:
        """Note ``simulation`` under its name path, flagging a second one there.

        A name path must refer to just one simulation within an attempt: if
        another simulation is already noted at the path, the frame's
        ``untracked_changes`` is set. A direct clone retains the branch's name
        and ancestors. Distinct clones at that path can take turns making
        identical stores without having reached the same state. Recreating one
        branch between attempts is still comparable, since this map resets on
        each restart.
        """
        path = _branch_path(simulation)
        previous = self.branch_identities.setdefault(path, simulation)
        if previous is not simulation:
            self.untracked_changes = True

    def transition_signature(self, result: ArrayLike) -> tuple | None:
        """Return the attempt's branch changes, reads and result value, or ``None``.

        The tuple is a complete, comparable branch transition; ``None`` means
        the attempt gives no convergence proof. Two identical transitions
        returning identical values reach a fixed point for deterministic
        formulas. Only foreign branches qualify: own-simulation changes still
        require the existing input-first rerun. Every stale read's intervening
        drops must have been observed in this context; a thread's unobserved
        writes cannot prove convergence.
        """
        # Include read-only clones too: the same logged mutation can target
        # a different clone on each attempt after inspecting several clones.
        for other in tuple(self.reads):
            self.note_branch(other)
        if (
            self.untracked_changes
            or not self.changes
            or self.start != self.simulation._input_epoch
            or self.inputs_set != self.simulation._inputs_set
        ):
            return None
        for other, epoch in tuple(self.reads.items()):
            changed = other._input_epoch - epoch
            observed = self.drop_epochs.get(other, ())
            if changed < 0 or sum(number > epoch for number in observed) != changed:
                return None
        value = _value_signature(result)
        if value is None:
            return None
        # A saved branch snapshot can share a name with a later recreation.
        # Creations observed in this frame may keep their name path across
        # retries while still registered. Recheck here: a formula can replace
        # a registration after reading it, before the attempt ends.
        comparable_branches = (
            self.created_branches.keys()
            | _registered_creations(self.carried_branches).keys()
        )
        changes = tuple(
            (operation, _branch_path(other, comparable_branches), *details)
            for operation, other, *details in self.changes
        )
        reads = frozenset(
            _branch_path(other, comparable_branches) for other in self.reads
        )
        return changes, reads, value

    def settle_reads(self) -> None:
        """Keep dependencies, at their settled epochs, after a proven fixed point."""
        self.reads = {other: other._input_epoch for other in self.reads}

    def is_stale(self) -> bool:
        """Whether what the frame calculates may come from a value since replaced."""
        if self.simulation._input_epoch != self.start:
            return True
        reads = self.reads
        # A snapshot: a thread handing a read to this frame may add one meanwhile.
        return bool(reads) and any(
            other._input_epoch != epoch for other, epoch in tuple(reads.items())
        )

    def may_keep(self) -> bool:
        """Cache independent work after a stale caller without hiding foreign reads.

        A fresh nested frame can keep work using only its own simulation.
        Reads, mutations and branch creations must still reach the stale
        caller on its next attempt: caching them here could hide a later
        input change or skip a mutation when that caller retries.
        """
        return (
            not (
                self.stale_parent
                and (
                    self.reads
                    or self.changes
                    or self.untracked_changes
                    or self.created_branches
                    or self.unobserved_activity
                )
            )
            and not self.is_stale()
        )

    def remember(self, variable: str, period: Period, array: ArrayLike) -> None:
        """Reuse stable foreign reads without hiding reads or effects on retry."""
        if (
            not self.stale_parent
            or not self.reads
            or self.changes
            or self.untracked_changes
            or self.created_branches
            or self.unobserved_activity
            or self.is_stale()
            or any(
                parent.branches.get(name) is not branch
                for parent, name, branch in self.registrations
            )
        ):
            return
        self.attempt_cache[(self.simulation, variable, period)] = _AttemptResult(
            array,
            self.start,
            self.inputs_set,
            tuple(
                (other, epoch, other._inputs_set) for other, epoch in self.reads.items()
            ),
            tuple(self.registrations),
            frame_activity_state.unobserved_activity_generation,
        )

    def recall(self, variable: str, period: Period) -> ArrayLike | None:
        """Validate a memoized result and pass its foreign reads to this frame."""
        key = (self.simulation, variable, period)
        cached = self.attempt_cache.get(key)
        if cached is None:
            return None
        if not cached.is_current(self.simulation):
            del self.attempt_cache[key]
            return None
        for other, epoch, _ in cached.reads:
            self.reads.setdefault(other, epoch)
        self.registrations.update(cached.registrations)
        # This simulation's history cannot have been pruned without changing
        # its epoch, so it still records every source of the reused value.
        return cached.array

    def __enter__(self) -> Self:
        simulation = self.simulation
        self.restart()
        self.outer = outer = _calculation_frames.get()
        if self.stale_parent:
            self.attempt_cache = outer[-1].attempt_cache
        self.token = _calculation_frames.set((*outer, self))
        registry = simulation._open_frames
        if registry is None:
            # ``setdefault``: two threads starting here at once share one set.
            registry = simulation.__dict__.setdefault("_open_frames", set())
        registry.add(self)
        self.registry = registry
        self.thread = get_ident()
        if self.stale_parent:
            with _restricted_frames_lock:
                _restricted_frames.add(self)
        return self

    def __exit__(self, *exc_info: object) -> bool:
        if self.stale_parent:
            with _restricted_frames_lock:
                _restricted_frames.discard(self)
        self.registry.discard(self)
        _calculation_frames.reset(self.token)
        _hand_to_caller(self.outer, self)
        return False

    @property
    def running(self) -> bool:
        """Whether the calculation is still running."""
        return self in self.registry


class _SharedFrame:
    """A calculation that shares ``frame``, but can still run when that has closed.

    ``frame`` was opened in the context this one was copied from, in another
    thread, say. Every note goes on ``frame`` itself, and every answer comes
    from it, as for any calculation that shares a frame (``_frame_for``). Only
    ``running`` and ``thread`` are its own.

    Used as a context manager: entering takes the place of the innermost entry
    of this context, ``replaced``: ``frame``, or another ``_SharedFrame`` of
    it. ``frame`` alone is listed in the simulation's ``_open_frames``, until
    it closes. Leaving hands nothing to a caller, since all it noted is on
    ``frame`` already.
    """

    __slots__ = ("frame", "replaced", "running", "thread", "token")

    def __init__(self, replaced: _Frame | _SharedFrame) -> None:
        self.frame = replaced.frame if isinstance(replaced, _SharedFrame) else replaced
        self.replaced = replaced

    def __getattr__(self, name: str) -> object:
        return getattr(self.frame, name)

    def __setattr__(self, name: str, value: object) -> None:
        if name in _SharedFrame.__slots__:
            object.__setattr__(self, name, value)
        else:
            setattr(self.frame, name, value)

    def __enter__(self) -> Self:
        self.running = True
        self.thread = get_ident()
        outer = _calculation_frames.get()[:-1]
        self.token = _calculation_frames.set((*outer, self))
        return self

    def __exit__(self, *exc_info: object) -> bool:
        self.running = False
        _calculation_frames.reset(self.token)
        return False


def _is_running(frame: _Frame | _SharedFrame) -> bool:
    """Whether ``frame``'s calculation runs, or one whose place it took.

    A context copied while a ``_SharedFrame``'s calculation ran holds only
    that, not what it replaced. Once that calculation has ended, a call there
    is still made inside the replaced one, while that runs.
    """
    while not frame.running:
        if not isinstance(frame, _SharedFrame):
            return False
        frame = frame.replaced
    return True


def calculation_is_running() -> bool:
    """Whether a calculation is running in this context, in any simulation.

    A context copied while a calculation ran (for a worker thread, say) still
    holds that calculation's frame after it has ended; then it doesn't count.
    """
    return any(_is_running(frame) for frame in reversed(_calculation_frames.get()))


def _dependency_recordings_open() -> bool:
    """Whether a ``record_dependencies`` block is open, in any simulation."""
    return frame_activity_state.open_dependency_recordings > 0


def _count_dependency_recording(change: int) -> None:
    """Add ``change`` to the number of open ``record_dependencies`` blocks.

    Other modules change and read the number only through this function and
    :func:`_dependency_recordings_open`, never as a name they import, so all
    of them see one value.
    """
    frame_activity_state.open_dependency_recordings += change


def _note_unrecorded_simulation(simulation: Simulation) -> None:
    """Tell the running formula's recorder about a simulation it doesn't record.

    If the formula running now records its dependencies, its recorder notes
    that the formula built ``simulation`` or calculated in it, and that
    ``simulation`` is not recorded by that recorder (it is recorded by none,
    or by another).
    """
    caller = _formula_simulation.get()
    if caller is None or caller is simulation:
        return
    recorder = getattr(caller, "_dependency_recorder", None)
    if recorder is not None and (
        getattr(simulation, "_dependency_recorder", None) is not recorder
    ):
        recorder._note_outside_simulation()


def _simulation_and_branches(simulation: Simulation) -> list[Simulation]:
    """Return ``simulation`` and every branch it holds, at any depth, each once.

    The current-law copy is one of the branches.
    """
    found = {}
    waiting = [simulation]
    while waiting:
        current = waiting.pop()
        if id(current) in found:
            continue
        found[id(current)] = current
        waiting.extend((current.__dict__.get("branches") or {}).values())
    return list(found.values())


def _frame_for(simulation: Simulation, outermost: bool) -> _Frame | None:
    """Return a new frame for a calculation in ``simulation``, or ``None``.

    ``None`` means the calculation shares the frame it runs in. A calculation
    nested in another in the same simulation shares that one's frame while it
    can cache: the shared frame began no later and notes at least the same
    reads, each at the first epoch noted, so it is stale whenever the nested
    calculation's own would be, and the nested one keeps a result only when it
    would have anyway. The outermost calculation has its own, to run again
    from (``Simulation.calculate``). Once a shared frame cannot cache,
    independent nested work gets a fresh frame so it can still cache. Reads
    and mutations remain guarded (``_Frame.may_keep``). A calculation in
    another thread than the frame's, or after the frame has closed, shares it
    through a ``_SharedFrame``, so that it counts as running until it ends.
    """
    if outermost:
        return _Frame(simulation)
    frames = _calculation_frames.get()
    if not frames or frames[-1].simulation is not simulation:
        return _Frame(simulation)
    innermost = frames[-1]
    if not innermost.may_keep():
        return _Frame(simulation, stale_parent=True)
    if innermost.thread != get_ident() or not innermost.running:
        # This context was copied from the calculation that opened the frame,
        # which has ended, or can end before this one does. A frame closes
        # before its thread ends, so an open frame's thread number can't
        # belong to a later thread that was given the same number.
        return cast("_Frame", _SharedFrame(innermost))
    return None


def _hand_to_caller(outer: tuple, frame: _Frame) -> None:
    """Pass what a calculation read on to the frame that called it.

    The calculation's own simulation counts at its ``start``: if an input
    there changed while it ran, its caller's result is stale too. With no
    calling frame in this context (``outer`` empty), the reads go to the
    frames open in the simulation's ancestors (``_hand_to_waiting_ancestors``).
    """
    reads = frame.reads
    reads = tuple(reads.items()) if reads else ()
    simulation = frame.simulation
    if not outer:
        _hand_to_waiting_ancestors(simulation, frame.start, reads)
        return
    caller = outer[-1]
    caller.untracked_changes |= frame.untracked_changes
    caller.registrations.update(frame.registrations)
    caller_simulation = caller.simulation
    caller_reads = caller.reads
    for other, epoch in reads:
        if other is not caller_simulation and other not in caller_reads:
            caller_reads[other] = epoch
    if simulation is not caller_simulation and simulation not in caller_reads:
        caller_reads[simulation] = frame.start


def _hand_to_waiting_ancestors(
    simulation: Simulation, start: int, reads: tuple
) -> None:
    """Note a value read in ``simulation`` with no calling frame in this context.

    That is a call from code outside any formula, or from a thread a formula
    started without copying its context: then a formula in one of the
    simulation's ancestors is waiting for the value, so every frame open in
    those ancestors notes the read, as it would had the formula called
    directly (as for the store history; see
    ``Simulation._share_store_history_with_caller``). A frame keeps the first
    epoch it notes for a simulation.
    """
    _note_unobserved_activity()
    ancestor = getattr(simulation, "parent_branch", None)
    while ancestor is not None:
        for open_frame in tuple(getattr(ancestor, "_open_frames", None) or ()):
            open_frame.untracked_changes = True
            open_reads = open_frame.reads
            for other, epoch in reads:
                if other is not ancestor:
                    open_reads.setdefault(other, epoch)
            open_reads.setdefault(simulation, start)
        ancestor = getattr(ancestor, "parent_branch", None)


def _value_signature(value: ArrayLike) -> tuple | None:
    """Return an immutable form of ``value`` for exact comparison, or ``None``.

    The form (dtype, shape, enum type and the array's bytes) tells float signs
    and enum types apart. Object and string arrays, and masked arrays, have no
    supported convergence comparison, and give ``None``. Bytes avoid both hash
    collisions and later mutation of a retained array view.
    """
    if np.ma.isMaskedArray(value):
        return None
    enum = value.possible_values if isinstance(value, EnumArray) else None
    array = np.asarray(value)
    if array.dtype.kind not in "biufcmM":
        return None
    return array.dtype.str, array.shape, enum, array.tobytes()


def _branch_registrations(simulation: Simulation) -> set:
    """Named branch links present when a calculation starts or a value is read.

    A standalone clone need not occupy its source's registration, but its
    registered ancestors still constrain reuse through that named path.
    """
    registrations = set()
    while getattr(simulation, "parent_branch", None) is not None:
        parent = simulation.parent_branch
        name = simulation.branch_name
        if parent.branches.get(name) is simulation:
            registrations.add((parent, name, simulation))
        simulation = parent
    return registrations


def _registered_creations(branches: dict) -> dict:
    """Observed creations still registered under their original parent and name."""
    return {
        branch: (parent, name)
        for branch, (parent, name) in branches.items()
        if branch.parent_branch is parent
        and branch.branch_name == name
        and parent.branches.get(name) is branch
    }


def _branch_path(simulation: Simulation, created_branches: set | None = None) -> tuple:
    """Identify recreated ``get_branch`` branches, keeping direct clones distinct.

    A direct clone retains its source's name and parent but has independent
    inputs. It anchors a new path by identity, even if later registered under
    the source's name; only branches made by ``get_branch`` compare by name.
    """
    names = []
    while (
        getattr(simulation, "parent_branch", None) is not None
        and getattr(simulation, "_fixed_point_branch", False)
        and (created_branches is None or simulation in created_branches)
    ):
        names.append(simulation.branch_name)
        simulation = simulation.parent_branch
    return simulation, tuple(reversed(names))


def _note_input_change(
    simulation: Simulation,
    operation: str,
    variable: str,
    period: Period | None,
    branch_name: str,
    value: ArrayLike | None = None,
) -> None:
    """Record actual stores and deletes in each frame observing this context."""
    frames = _calculation_frames.get()
    if not frames:
        _taint_waiting_frames(simulation)
        return
    # Deletes and raw holder writes need not change an input epoch. They can
    # still change what a foreign calculation reads during this attempt.
    for frame in frames:
        frame.attempt_cache.clear()
    signature = _value_signature(value) if operation == "set" else None
    if operation == "set" and signature is None:
        for frame in frames:
            frame.untracked_changes = True
        return
    change = (
        operation,
        simulation,
        branch_name,
        variable,
        period,
        signature,
    )
    for frame in frames:
        frame.note_branch(simulation)
        if (
            simulation is frame.simulation
            or getattr(simulation, "parent_branch", None) is None
        ):
            frame.untracked_changes = True
        frame.changes.append(change)


def _taint_waiting_frames(simulation: Simulation) -> None:
    """Set ``untracked_changes`` on the frames open in ``simulation`` and its ancestors.

    An unobserved mutation cannot certify a waiting calculation's fixed point.
    A thread without a formula context can write before the first read, so
    counting only drops since that read would miss its mutation entirely.
    The simulation and its ancestors may have frames waiting on that thread.
    """
    _note_unobserved_activity()
    while simulation is not None:
        for frame in tuple(getattr(simulation, "_open_frames", None) or ()):
            frame.untracked_changes = True
        simulation = getattr(simulation, "parent_branch", None)
