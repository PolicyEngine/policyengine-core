"""The order in which a simulation's values were stored.

Every array a holder stores gets a sequence number from one process-wide
counter, so a larger number means a later store. A value calculated by a
formula is stored after everything the formula read, so it carries a larger
number than each stored value it was calculated from, directly or through
other calculated values.

``Simulation.set_input`` on a branch uses this to drop only the values that
can depend on the input it replaces: see
:meth:`policyengine_core.simulations.Simulation.set_input`.
"""

import itertools
import weakref
from collections.abc import Callable
from typing import Dict, List, Optional, Tuple

from policyengine_core import periods
from policyengine_core.periods import Period

_sequence = itertools.count(1)


# Set while ``Simulation.record_dependencies`` runs: told of each derived and
# unknown-sources record noted (not those ``merge`` takes in), with its kind
# and variable (see ``tracers.dependency_recorder``).
_mark_listener: Callable[[str, str | None], None] | None = None


def next_sequence_number() -> int:
    """Return a sequence number larger than every one returned before."""
    return next(_sequence)


def advance_sequence_past(number: int) -> None:
    """Make every later sequence number larger than ``number``.

    Numbers come from a counter in each process, so values unpickled from
    another process may carry larger numbers than this process has handed
    out; stores made after them must still be numbered later.
    """
    global _sequence
    _sequence = itertools.count(max(next(_sequence), number + 1))


def _period_from_storage_key(period_string: str) -> Period:
    """Parse a stored period whose early year may have lost leading zeros."""
    components = period_string.split(":")
    date_index = 1 if len(components) > 1 else 0
    date = components[date_index].split("-")
    date[0] = date[0].zfill(4)
    components[date_index] = "-".join(date)
    return periods.period(":".join(components))


def periods_overlap(first: Period, second: Period) -> bool:
    """Whether two periods share at least one day."""
    if periods.ETERNITY in (first.unit, second.unit):
        return True
    return first.start <= second.stop and second.start <= first.stop


class StoreHistory:
    """What the values a simulation holds may have been calculated from.

    Each simulation has its own history. For each variable it records:

    - for each period, the sequence number of the first value stored or
      calculated for that period that a value the simulation holds may have
      been calculated from, including values a holder calculates but does
      not keep (``variables_to_drop``, the cache blacklist), whose readers
      carry later numbers all the same;
    - the sequence number of the first time such a value of the variable was
      derived from its values for other periods: uprated or carried over (or
      given the default because no period it could be uprated or carried over
      from holds an input). Such a value depends on which other periods hold
      inputs, so an input set for any period can change it.

    It also records the first sequence number from which held values may
    have been calculated from anything (:meth:`record_unknown_sources`):
    values restored from a dump, which does not say what each was
    calculated from, and values calculated from a macro-cache read, whose
    sources were never calculated here. An input for any variable can
    change those.

    The simulation's own stores are recorded as they happen. A branch starts
    with a copy of its parent's history, as it starts with a copy of its
    parent's values. When a formula running in one simulation calculates a
    value in another (a branch it created, for instance), the caller merges
    the other's history into its own, since what the caller stores next may
    be calculated from what it got back. A drop removes the records at or
    after its sequence number (see :meth:`prune`).
    """

    def __init__(self) -> None:
        """Create a history with no records and an empty journal of changes."""
        self._first_stored: dict[str, dict[Period, int]] = {}
        self._first_derived: dict[str, int] = {}
        # Values numbered from here on may have been calculated from anything.
        self._unknown_sources_since: int | None = None
        # Every change to the records since this history was created or last
        # pruned, in order, so a merge takes in only what changed since it
        # last read this history (``period`` is None for a derived record,
        # and ``variable_name`` too for an unknown-sources record).
        self._journal: list[tuple[str | None, Period | None, int]] = []
        self._generation = 0  # changes when a prune empties the journal
        # For each history merged into this one, the generation and journal
        # length read last. Keyed weakly: an entry goes with the history it
        # describes (a formula's temporary branch, say).
        self._merged: weakref.WeakKeyDictionary[StoreHistory, tuple[int, int]] = (
            weakref.WeakKeyDictionary()
        )

    def __getstate__(self) -> dict:
        """Return the attributes to pickle, with the merge positions left empty."""
        state = dict(self.__dict__)
        # Weak references do not pickle; merging again only repeats work.
        state["_merged"] = {}
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore a pickled history, filling in attributes older versions lacked.

        The merge positions start empty, and the process's sequence counter is
        moved past the largest number restored.
        """
        state.setdefault("_journal", [])
        state.setdefault("_generation", 0)
        state.setdefault("_unknown_sources_since", None)
        self.__dict__.update(state)
        self._merged = weakref.WeakKeyDictionary()
        numbers = [
            number
            for stored in self._first_stored.values()
            for number in stored.values()
        ] + list(self._first_derived.values())
        if self._unknown_sources_since is not None:
            numbers.append(self._unknown_sources_since)
        if numbers:
            advance_sequence_past(max(numbers))

    def copy(self) -> "StoreHistory":
        """Return a new history with copies of this one's records.

        The copy starts with an empty journal, and with this history's
        position in each history merged into it.
        """
        new = StoreHistory()
        new._first_stored = {
            variable_name: dict(stored)
            for variable_name, stored in self._first_stored.items()
        }
        new._first_derived = dict(self._first_derived)
        new._unknown_sources_since = self._unknown_sources_since
        new._merged = weakref.WeakKeyDictionary(self._merged)
        return new

    def record_store(
        self, variable_name: str, period: Period, sequence_number: int
    ) -> None:
        """Record a store of a value of ``variable_name`` for ``period``.

        ``sequence_number`` is the store's number. Only the earliest number for
        each variable and period is kept; a lower one is also added to the
        journal that ``merge`` reads.
        """
        stored = self._first_stored.setdefault(variable_name, {})
        recorded = stored.get(period)
        if recorded is None or sequence_number < recorded:
            stored[period] = sequence_number
            self._journal.append((variable_name, period, sequence_number))

    def forget_store(self, variable_name: str, period: Period, since: int) -> None:
        """Forget the first store for ``period`` if it is numbered after ``since``.

        For a value the simulation never held, such as one stored only on a
        copy of its population. The journal keeps the number: a history that
        merges this one may then drop more values than it needs to.
        """
        stored = self._first_stored.get(variable_name, {})
        if stored.get(period, since) > since:
            del stored[period]

    def record_derived(self, variable_name: str, sequence_number: int) -> None:
        """Record that a value of ``variable_name`` was derived from other periods.

        Derived means uprated, carried over or given the default (see the
        class docstring), at ``sequence_number``. The dependency recorder
        listening, if any (``_mark_listener``), is told first. Only the
        earliest number for each variable is kept.
        """
        listener = _mark_listener
        if listener is not None:
            listener("derived", variable_name)
        self._take_derived(variable_name, sequence_number)

    def _take_derived(self, variable_name: str, sequence_number: int) -> None:
        recorded = self._first_derived.get(variable_name)
        if recorded is None or sequence_number < recorded:
            self._first_derived[variable_name] = sequence_number
            self._journal.append((variable_name, None, sequence_number))

    def record_unknown_sources(self, sequence_number: int) -> None:
        """Values numbered ``sequence_number`` or later may depend on any input."""
        listener = _mark_listener
        if listener is not None:
            listener("unknown_sources", None)
        self._take_unknown_sources(sequence_number)

    def _take_unknown_sources(self, sequence_number: int) -> None:
        recorded = self._unknown_sources_since
        if recorded is None or sequence_number < recorded:
            self._unknown_sources_since = sequence_number
            self._journal.append((None, None, sequence_number))

    def merge(self, other: "StoreHistory") -> None:
        """Take in ``other``'s records, keeping the earlier number of each."""
        if other is self:
            return
        # Note how far ``other`` had got before reading it: anything it
        # records meanwhile (another thread) is read next time.
        generation, end = other._generation, len(other._journal)
        read = self._merged.get(other)
        if read is not None and read[0] == generation:
            changes = other._journal[read[1] : end]
        else:
            changes = [
                (variable_name, period, sequence_number)
                for variable_name, stored in list(other._first_stored.items())
                for period, sequence_number in list(stored.items())
            ] + [
                (variable_name, None, sequence_number)
                for variable_name, sequence_number in list(other._first_derived.items())
            ]
            unknown_sources_since = other._unknown_sources_since
            if unknown_sources_since is not None:
                changes.append((None, None, unknown_sources_since))
        for variable_name, period, sequence_number in changes:
            # Taken in, not noted anew: a dependency recorder is not told.
            if variable_name is None:
                self._take_unknown_sources(sequence_number)
            elif period is None:
                self._take_derived(variable_name, sequence_number)
            else:
                self.record_store(variable_name, period, sequence_number)
        self._merged[other] = (generation, end)

    def prune(self, since: int | None = None) -> None:
        """Forget the records numbered ``since`` or later (all, without ``since``).

        Called after the simulation drops every value it holds, other than
        inputs, numbered ``since`` or later: nothing it still holds was
        calculated from what those records describe. The caller records again
        the inputs it keeps.
        """
        self._first_stored = {
            variable_name: kept
            for variable_name, stored in self._first_stored.items()
            if (
                kept := {
                    period: sequence_number
                    for period, sequence_number in stored.items()
                    if since is not None and sequence_number < since
                }
            )
        }
        self._first_derived = {
            variable_name: sequence_number
            for variable_name, sequence_number in self._first_derived.items()
            if since is not None and sequence_number < since
        }
        if since is None or (
            self._unknown_sources_since is not None
            and self._unknown_sources_since >= since
        ):
            self._unknown_sources_since = None
        self._journal = []
        self._generation += 1
        # Merging a history again must restore what was forgotten here.
        self._merged = weakref.WeakKeyDictionary()

    def earliest_dependency(self, variable_name: str, period: Period) -> int | None:
        """Return when values may first depend on ``variable_name`` at ``period``.

        The result is the first sequence number from which a value may depend
        on ``variable_name`` at ``period``. This is the earliest recorded store
        of the variable for any period that shares a day with ``period``, the
        earliest recorded derivation of one of its values from other periods,
        or the first number from which values may depend on anything, whichever
        came first. ``None`` means no value the simulation holds can depend on
        the variable's value at ``period``.
        """
        candidates = [
            sequence_number
            for stored_period, sequence_number in self._first_stored.get(
                variable_name, {}
            ).items()
            if periods_overlap(stored_period, period)
        ]
        derived = self._first_derived.get(variable_name)
        if derived is not None:
            candidates.append(derived)
        if self._unknown_sources_since is not None:
            candidates.append(self._unknown_sources_since)
        return min(candidates) if candidates else None
