"""``InMemoryStorage``: one variable's arrays kept in memory, by branch and period."""

from typing import Dict, FrozenSet, List, Optional, Set, Tuple, Union

import numpy
from numpy.typing import ArrayLike

from policyengine_core import periods
from policyengine_core.data_storage._memory_usage import _ByteCounter, _Figures
from policyengine_core.data_storage.non_writable import make_non_writable
from policyengine_core.data_storage.storage_keys import check_storable
from policyengine_core.data_storage.store_history import (
    _period_from_storage_key,
    advance_sequence_past,
    next_sequence_number,
)
from policyengine_core.periods import Period


def _can_share(array: ArrayLike) -> bool:
    """Whether a read-only view of ``array`` protects everything in it.

    A masked array's mask is a second array that a view shares and leaves
    writeable, and anything that is not a numpy array has no views, so both
    are copied straight away instead.
    """
    return isinstance(array, numpy.ndarray) and not isinstance(
        array, numpy.ma.MaskedArray
    )


def _read_only_view(array: numpy.ndarray) -> numpy.ndarray:
    """Return a new view of ``array`` whose data cannot be written through.

    Used for arrays a storage shares with the one it was cloned from, until
    it copies them (see ``InMemoryStorage.clone``). The view is a new array
    object even when ``array`` is already read-only, so that reassigning the
    source's ``shape`` or ``dtype`` does not change what the clone reads.
    """
    view = array.view()
    view.flags.writeable = False
    return view


# What ``InMemoryStorage._shared`` is while a storage shares nothing. Every
# such storage refers to this one object instead of holding an empty set of
# its own: a simulation has a storage for each variable, nearly all of them
# share nothing, and an empty set is 216 bytes.
_NOTHING_SHARED: frozenset[str] = frozenset()

# What ``InMemoryStorage._inputs`` is while a storage holds no input, for the
# same reason: most storages in a simulation hold no input.
_NO_INPUTS: frozenset[str] = frozenset()

# Key a pickled storage's state carries once it records its inputs; a state
# without it comes from a version that recorded neither inputs nor derived
# values (see ``__setstate__``).
_INPUTS_RECORDED = "_inputs_recorded"


class InMemoryStorage:
    """Low-level class responsible for storing and retrieving vectors in memory.

    It holds one variable's arrays, inputs and calculated values alike, keyed by
    branch name and period.
    """

    _arrays: dict[Period, ArrayLike]
    # Keys of ``_arrays`` whose array still belongs to the storage this one
    # was cloned from with ``share_arrays``. ``get`` replaces each with a copy
    # the first time it is read. A storage has a ``_shared`` attribute of its
    # own, a set, only while at least one key is shared; otherwise it reads
    # this class attribute. A key left in the set after code outside this
    # class empties ``_arrays`` costs one extra copy at most.
    _shared: set[str] | frozenset[str] = _NOTHING_SHARED
    # Keys whose value was stored as an input: with ``put(..., derived=False)``,
    # the default. Every other stored value was calculated by the simulation
    # (``put(..., derived=True)``), which ``is_derived`` reports. A key counts
    # only while it is stored, and every ``put`` sets or clears its mark.
    #
    # The storage records inputs rather than derived values because a
    # simulation calculates far more values than it is given (in a
    # policyengine-us household, 5,201 of 5,204 stored values are derived).
    # As with ``_shared``, a storage has a set of its own only while it holds
    # an input; otherwise it reads this class attribute.
    #
    # A storage's own inputs are a set it alone changes, or a frozenset it
    # shares with storages cloned from it (or it from them): ``clone`` hands
    # both the same frozenset, and whichever changes its inputs first
    # replaces it with a set of its own (``_own_inputs``). A branch clones
    # every holder, so copying at each clone would cost a set per input
    # holder per branch for inputs most branches never change.
    _inputs: set[str] | frozenset[str] = _NO_INPUTS
    # Whether every array this storage holds is non-writable: set by
    # ``make_read_only`` for a read-only simulation's holders (see
    # ``Simulation.make_read_only``). A clone is not read-only.
    read_only: bool = False
    is_eternal: bool

    def __init__(self, is_eternal: bool):
        """Create an empty storage.

        With ``is_eternal``, every value is stored and read under the eternity
        period, whatever period the caller gives.
        """
        self._arrays = {}
        # When each array was stored (see ``store_history``). A number
        # describes the stored value, as its input mark does, so ``clone``
        # copies the numbers with the arrays.
        self._sequence_numbers: dict[str, int] = {}
        self.is_eternal = is_eternal

    def __getstate__(self) -> dict:
        """Return the attributes to pickle, with a key saying inputs are recorded."""
        state = self.__dict__.copy()
        state[_INPUTS_RECORDED] = True
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore a pickled storage, including one pickled by an earlier version.

        In a state pickled before inputs were recorded (without the key
        ``__getstate__`` adds), every stored value counts as an input, except
        those listed in an old ``_derived`` attribute. A state pickled before
        stores were numbered gets no sequence numbers. The process's sequence
        counter is moved past the largest number restored, and a read-only
        storage marks its arrays non-writable again.
        """
        if not state.pop(_INPUTS_RECORDED, False):
            # Pickled before storages recorded their inputs, when nothing
            # marked a calculated value: every stored value counts as an
            # input, as it did then, except any a development version of this
            # change marked derived.
            derived = state.pop("_derived", ())
            inputs = set(state.get("_arrays", {})).difference(derived)
            if inputs:
                state["_inputs"] = inputs
        # Pickled before stores were numbered: no value has a number.
        state.setdefault("_sequence_numbers", {})
        self.__dict__.update(state)
        # Numbers from the process that pickled this storage must stay below
        # those of stores made after unpickling it.
        if self._sequence_numbers:
            advance_sequence_past(max(self._sequence_numbers.values()))
        # Unpickled arrays are writable again.
        if self.read_only:
            self.make_read_only()

    def make_read_only(self) -> None:
        """Mark every array held, and every array stored or copied later, non-writable.

        From here on, ``put`` and ``get`` mark the arrays they store or copy
        too. An array still shared with the storage this one was cloned from
        (see ``clone``) is copied first: the other storage can write into its
        own array in place, which would change what this one reads.
        """
        self.read_only = True
        shared = self._shared
        for key, array in list(self._arrays.items()):
            if key in shared:
                array = self._arrays[key] = array.copy()
            make_non_writable(array)
        # Nothing is shared any more (see ``_release_if_empty``).
        self.__dict__.pop("_shared", None)

    def clone(self, share_arrays: bool = False) -> "InMemoryStorage":
        """Copy this storage.

        By default every stored array is copied straight away.

        With ``share_arrays``, the clone starts with views of this storage's
        arrays and copies an array only when it is first read through
        ``get``, so an array the clone never reads is never copied. What
        ``get`` returns is the clone's own array either way, so writing into
        it in place does not change this storage. (Masked arrays are copied
        straight away: a view would share their mask.)

        The clone is not read-only, even when this storage is (see
        ``make_read_only``): what it copies is writable, and what it shares
        is copied on first read, as usual.

        The clone has its own index in both cases: ``put`` and ``delete`` on
        either storage replace or drop index entries without touching the
        arrays, so neither storage sees what the other stores, replaces or
        deletes after cloning.

        The one difference from copying straight away: writing in place into
        one of this storage's arrays, after cloning and before the clone
        first reads it, changes the value the clone reads.

        A storage is not safe to read from several threads at once: two first
        reads of the same key can each make a copy.
        """
        clone = InMemoryStorage(self.is_eternal)
        if share_arrays:
            shared = set()
            for key, array in self._arrays.items():
                if _can_share(array):
                    clone._arrays[key] = _read_only_view(array)
                    shared.add(key)
                else:
                    clone._arrays[key] = array.copy()
            if shared:
                clone._shared = shared
        else:
            clone._arrays = {key: array.copy() for key, array in self._arrays.items()}
        # Share the inputs (see ``_inputs``). A mark left behind by code
        # outside this class emptying ``_arrays`` never counts (see
        # ``is_derived``), so the clone gets only those of keys it holds.
        inputs = self._inputs
        if inputs:
            if inputs <= clone._arrays.keys():
                if not isinstance(inputs, frozenset):
                    inputs = self.__dict__["_inputs"] = frozenset(inputs)
                clone._inputs = inputs
            else:
                held = inputs.intersection(clone._arrays)
                if held:
                    clone._inputs = frozenset(held)
        clone._sequence_numbers = dict(self._sequence_numbers)
        return clone

    def get(self, period: Period, branch_name: str = "default") -> ArrayLike:
        """Return the array stored for ``period`` on ``branch_name``, or ``None``.

        An eternal storage reads its eternity value, whatever ``period`` is.
        The first read of an array shared by ``clone`` replaces it with a copy,
        which is returned and kept.
        """
        if self.is_eternal:
            period = periods.period(periods.ETERNITY)
        period = periods.period(period)
        key = f"{branch_name}:{period}"
        values = self._arrays.get(key)
        if values is None:
            return None
        if key in self._shared:
            # First read of an array shared by ``clone``: from here on the
            # caller may write into it, so it needs to be this storage's own.
            values = values.copy()
            # Not reached today, since ``make_read_only`` copies every shared
            # array and only ``clone`` shares them, in a storage that is not
            # read-only; kept so the rule holds if that changes.
            if self.read_only:
                make_non_writable(values)
            self._arrays[key] = values
            self._stop_sharing(key)
        return values

    def has(self, period: Period, branch_name: str = "default") -> bool:
        """Whether a value is stored for ``period`` under ``branch_name``.

        Unlike ``get``, this never copies an array shared by ``clone``.
        """
        if self.is_eternal:
            period = periods.period(periods.ETERNITY)
        return f"{branch_name}:{periods.period(period)}" in self._arrays

    def is_derived(self, period: Period, branch_name: str = "default") -> bool:
        """Whether the value stored for ``period`` under ``branch_name`` is derived.

        That is, whether it was stored with ``derived=True``, or stored as an
        input and later marked derived by ``mark_derived_except``; ``False`` if
        none is stored.
        """
        if self.is_eternal:
            period = periods.period(periods.ETERNITY)
        key = f"{branch_name}:{periods.period(period)}"
        return key in self._arrays and key not in self._inputs

    # Each method below reads ``self._shared`` once and works on that set, and
    # releases it with one ``dict.pop`` that never raises. A storage is still
    # not safe to read from several threads at once (see ``clone``), but
    # overlapping first reads do not raise here: neither can mutate the
    # shared-nothing object or remove an attribute the other already removed.

    def _stop_sharing(self, key: str) -> None:
        """Record that ``key`` no longer refers to a shared array."""
        shared = self._shared
        if key in shared:
            shared.discard(key)
            self._release_if_empty(shared)

    def _stop_sharing_dropped_keys(self) -> None:
        """Forget the shared keys that ``_arrays`` no longer has."""
        shared = self._shared
        if shared:
            shared.intersection_update(self._arrays)
            self._release_if_empty(shared)

    def _release_if_empty(self, shared: set[str]) -> None:
        """Go back to the class's shared-nothing object once nothing is shared.

        The storage's own attribute is removed rather than reassigned, so that
        a storage sharing nothing carries none, and a copy or pickle of it
        reads the class attribute too. ``pop`` with a default is one step that
        never raises, so it is safe when another thread has already removed it.
        """
        if not shared:
            self.__dict__.pop("_shared", None)

    def _own_inputs(self) -> set[str]:
        """Return the storage's inputs as a set that only it changes.

        The set is made from the inputs it shares, or from nothing, if need
        be, and kept as the storage's own ``_inputs``.
        """
        inputs = self.__dict__.get("_inputs")
        if inputs is None:
            inputs = self.__dict__["_inputs"] = set()
        elif isinstance(inputs, frozenset):
            inputs = self.__dict__["_inputs"] = set(inputs)
        return inputs

    def _mark_input(self, key: str) -> None:
        """Record that the value stored for ``key`` is an input."""
        if key not in self._inputs:
            self._own_inputs().add(key)

    def _unmark_input(self, key: str) -> None:
        """Record that the value stored for ``key`` was calculated."""
        if key in self._inputs:
            inputs = self._own_inputs()
            inputs.discard(key)
            self._release_inputs_if_empty(inputs)

    def _unmark_dropped_keys(self) -> None:
        """Forget the input marks of keys ``_arrays`` no longer has."""
        inputs = self._inputs
        if inputs and not inputs <= self._arrays.keys():
            inputs = self._own_inputs()
            inputs.intersection_update(self._arrays)
            self._release_inputs_if_empty(inputs)

    def _release_inputs_if_empty(self, inputs: set[str]) -> None:
        """Go back to the class's no-inputs object once no stored value is an input.

        This does for ``_inputs`` what ``_release_if_empty`` does for
        ``_shared``.
        """
        if not inputs:
            self.__dict__.pop("_inputs", None)

    def put(
        self,
        value: ArrayLike,
        period: Period,
        branch_name: str = "default",
        derived: bool = False,
        sequence_number: int | None = None,
    ) -> None:
        """Store ``value`` for ``period`` on ``branch_name``.

        ``derived`` marks a value the simulation calculated rather than took
        as input (see ``_inputs``), and ``sequence_number`` records when the
        value was stored (a new number by default); see :meth:`drop_computed`.

        In a read-only storage (see ``make_read_only``) ``value`` itself is
        marked non-writable, so a caller still holding it cannot write into
        the stored value either.
        """
        if self.is_eternal:
            period = periods.period(periods.ETERNITY)
        period = periods.period(period)

        # Keys embed f"{branch_name}:{period}", so reject inputs whose key
        # would be ambiguous to parse back, as ``OnDiskStorage.put`` does.
        check_storable(branch_name, period)
        key = f"{branch_name}:{period}"
        if self.read_only:
            make_non_writable(value)
        self._arrays[key] = value
        self._stop_sharing(key)
        if derived:
            self._unmark_input(key)
        else:
            self._mark_input(key)
        self._sequence_numbers[key] = (
            next_sequence_number() if sequence_number is None else sequence_number
        )

    def drop_computed(self, *, since: int | None = None) -> int:
        """Delete stored values that are not inputs, and return how many.

        With ``since``, only values stored with that sequence number or a
        later one are deleted (a value with no recorded number counts as
        later). Inputs, which ``put`` received without ``derived``, are kept
        whatever their number.
        """
        inputs = self._inputs
        numbers = self._sequence_numbers
        dropped = [
            key
            for key in self._arrays
            if key not in inputs and (since is None or numbers.get(key, since) >= since)
        ]
        for key in dropped:
            del self._arrays[key]
            numbers.pop(key, None)
            self._stop_sharing(key)
        return len(dropped)

    def inputs_since(self, since: int | None = None) -> list[tuple[Period, int]]:
        """Return the period and number of each input numbered ``since`` or later.

        Without ``since``, every input that has a number is listed.
        """
        numbers = self._sequence_numbers
        return [
            (_period_from_storage_key(key.split(":", 1)[1]), numbers[key])
            for key in self._inputs
            if key in self._arrays
            and key in numbers
            and (since is None or numbers[key] >= since)
        ]

    def mark_derived_except(self, keys: set[str]) -> None:
        """Mark every stored value derived except those stored for ``keys``."""
        for key in [key for key in self._inputs if key not in keys]:
            self._unmark_input(key)

    def has_unnumbered_values(self) -> bool:
        """Whether a value was stored without ``put`` (so without a number)."""
        return any(key not in self._sequence_numbers for key in self._arrays)

    def _forget_dropped_numbers(self) -> None:
        """Forget the numbers of keys ``_arrays`` no longer has."""
        numbers = self._sequence_numbers
        if not numbers.keys() <= self._arrays.keys():
            self._sequence_numbers = {
                key: number for key, number in numbers.items() if key in self._arrays
            }

    def delete(self, period: Period = None, branch_name: str = "default") -> None:
        """Delete the values stored on ``branch_name`` for periods within ``period``.

        Without ``period``, every value stored on ``branch_name`` is deleted.
        An eternal storage deletes its eternity value. Values on other branches
        are kept. The shared-array, input and sequence-number records of the
        deleted values are dropped with them.
        """
        if period is None:
            # Only wipe arrays belonging to the requested branch (previously
            # this wiped every branch regardless of ``branch_name`` — bug C2).
            branch_prefix = f"{branch_name}:"
            self._arrays = {
                period_item: value
                for period_item, value in self._arrays.items()
                if not period_item.startswith(branch_prefix)
            }
            self._stop_sharing_dropped_keys()
            self._unmark_dropped_keys()
            self._forget_dropped_numbers()
            return

        if self.is_eternal:
            period = periods.period(periods.ETERNITY)
        period = periods.period(period)

        # Filter by BOTH period containment AND branch_name. Previously the
        # branch_name was silently ignored so deleting a period for one
        # branch deleted it for every branch (bug C2).
        self._arrays = {
            period_item: value
            for period_item, value in self._arrays.items()
            if not (
                period_item.startswith(f"{branch_name}:")
                and period.contains(periods.period(period_item.split(":", 1)[1]))
            )
        }
        self._stop_sharing_dropped_keys()
        self._unmark_dropped_keys()
        self._forget_dropped_numbers()

    def get_known_periods(self) -> list:
        """Return the period of every stored value, on every branch."""
        # Split on the first colon only: an anchored period's string form
        # itself contains colons (e.g. "default:year:2027-11").
        return list(
            map(
                lambda x: periods.period(x.split(":", 1)[1]),
                self._arrays.keys(),
            )
        )

    def get_known_branch_periods(self) -> list:
        """Return a ``(branch_name, period)`` pair for every stored value."""
        return [
            (branch_name, periods.period(period))
            for branch_name, period in map(
                lambda x: x.split(":", 1), self._arrays.keys()
            )
        ]

    def get_memory_usage(self) -> dict:
        """Return the memory this storage's arrays keep in use.

        ``total_nb_bytes`` counts each block of memory once: an array stored
        for several periods, an array shared with the storage this one was
        cloned from, the whole array a view was made from, and each distinct
        object an ``object`` array refers to (see ``_memory_usage``).
        ``nb_arrays`` is the number of values stored and ``cell_size`` the
        size of one element of the first. ``shared_nb_bytes`` is memory
        another storage counted earlier in the same call, so it is zero here;
        a population or simulation counts several storages in one call.
        """
        return self._memory_usage(_ByteCounter())

    def _memory_usage(self, counter: _ByteCounter) -> dict:
        """``get_memory_usage``, counting with ``counter``.

        Memory ``counter`` counted before is left out of ``total_nb_bytes``
        and reported in ``shared_nb_bytes``. Reading the arrays here never
        copies one shared by ``clone``.
        """
        if not self._arrays:
            return dict(
                nb_arrays=0,
                total_nb_bytes=0,
                shared_nb_bytes=0,
                cell_size=numpy.nan,
            )

        figures = _Figures()
        for array in self._arrays.values():
            counter.count(array, figures)
        array = next(iter(self._arrays.values()))
        return dict(
            nb_arrays=len(self._arrays),
            total_nb_bytes=figures.nb_bytes,
            shared_nb_bytes=figures.shared_nb_bytes,
            cell_size=array.itemsize,
        )
