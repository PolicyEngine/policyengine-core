"""The part of ``Holder`` that records, finds and deletes the inputs set on it."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, cast

from policyengine_core import periods
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders._holder_storage import _HolderStorage
from policyengine_core.periods import Period
from policyengine_core.simulations._frames import _note_input_change

if TYPE_CHECKING:
    from policyengine_core.holders.holder import Holder

# Months in a year: storage keys twelve months from the first of a month as one year.
_MONTHS_PER_YEAR = 12


class _HolderInputs(_HolderStorage):
    """Delete stored values, and keep the record of which of them are inputs."""

    def delete_arrays(
        self, period: Period = None, branch_name: str = "default"
    ) -> None:
        """If ``period`` is ``None``, remove all known values of the variable.

        If ``period`` is not ``None``, only remove all values for any period included in
        period (e.g. if period is "2017", values for "2017-01", "2017-07", etc. would be
        removed)

        A deleted value set with ``set_input`` stops counting as an input, so
        a value calculated later for the same period is not taken for one.

        Raises ``ReadOnlySimulationError`` for a read-only simulation's
        holder (see ``Simulation.make_read_only``).
        """
        refuse_on_read_only(getattr(self, "simulation", None), "delete_arrays")
        self._delete_arrays(period, branch_name)

    def _purge_invalidated(self, period: Period) -> None:
        """Purge the default cache and any visible input winning this conversion.

        A spiral can leave a branch-local result for later calculations.
        Keep that behavior for values other than conversion inputs.
        """
        self._delete_arrays(period)
        if self._conversion_inputs and period is not None:
            for branch in self._readable_branches(self.simulation.branch_name):
                if self._conversion_input_wins(period, branch):
                    self._delete_arrays(period, branch)

    def _delete_arrays(
        self, period: Period = None, branch_name: str = "default"
    ) -> None:
        """:meth:`delete_arrays`, for a read-only simulation too.

        Core calls this when the deletion is part of a calculation: after a
        spiral, it deletes the values calculated from the default the spiral
        returned (``Simulation.purge_cache_of_invalid_values``).
        """
        simulation = getattr(self, "simulation", None)
        user_input_keys = getattr(simulation, "_user_input_keys", None)
        stored_before = self._stored_keys() if user_input_keys else None

        if self.simulation is not None:
            _note_input_change(
                self.simulation, "delete", self.variable.name, period, branch_name
            )
        self._memory_storage.delete(period, branch_name)
        if self._disk_storage:
            self._disk_storage.delete(period, branch_name)
        self._evict_fast_cache(period, branch_name, contained=True)

        if user_input_keys:
            self._forget_deleted_inputs(user_input_keys, stored_before)

    def _stored_keys(self) -> tuple[set, set]:
        """Return the sets of keys memory and disk storage hold values under."""
        return (
            set(self._memory_storage._arrays),
            set(self._disk_storage._files) if self._disk_storage is not None else set(),
        )

    def _forget_deleted_inputs(
        self, user_input_keys: set, stored_before: tuple[set, set]
    ) -> None:
        """Drop the simulation's record of the inputs ``delete_arrays`` deleted.

        ``_user_input_keys`` records each (variable, branch, period) stored
        through ``set_input``, with the period as storage keys it (see
        ``_set``). ``_invalidate_all_caches`` keeps the values it names and
        ``to_input_dataframe`` exports them, so an entry left behind for a
        deleted value would make a formula result stored later for that
        period count as an input.

        The keys the deletion removed are found by comparing the keys each
        storage holds before and after, so the cost depends on what this
        holder stores, not on the size of the record, and no stored file is
        read. An entry for a removed key stays only while a storage still
        holds an input for it. A computed disk value does not become an input
        when the memory input for the same key is deleted.
        """
        name = self.variable.name
        memory_before, disk_before = stored_before
        arrays = self._memory_storage._arrays
        files = self._disk_storage._files if self._disk_storage is not None else {}
        # Memory keys are "{branch}:{period}"; branch names cannot contain ":".
        removed = [key.split(":", 1) for key in memory_before if key not in arrays]
        # Disk keys are "{branch}_{period}"; branch names can contain "_" but
        # period strings cannot, so the period follows the last "_".
        removed += [key.rsplit("_", 1) for key in disk_before if key not in files]
        forgotten = []
        recorded = getattr(self, "_user_input_storage", {})
        for branch, period_string in removed:
            slot = (branch, period_string)
            input_storage = recorded.get(slot)
            if input_storage is not None:
                input_period, locations = input_storage
                locations = frozenset(
                    location
                    for location in locations
                    if (
                        f"{branch}:{period_string}" in arrays
                        if location == "memory"
                        else f"{branch}_{period_string}" in files
                    )
                )
                recorded[slot] = (input_period, locations)
            else:
                try:
                    # Storage strings omit early years' leading zeros;
                    # the period parser requires a four-digit year.
                    components = period_string.split(":")
                    date_index = 1 if len(components) > 1 else 0
                    date_components = components[date_index].split("-")
                    date_components[0] = date_components[0].zfill(4)
                    components[date_index] = "-".join(date_components)
                    input_period = periods.period(":".join(components))
                except ValueError:
                    # Not a key ``put`` wrote (say, a file ``restore`` found).
                    continue
            key = (name, branch, input_period)
            if key in user_input_keys and not self._stores_user_input(
                input_period, branch
            ):
                forgotten.append(key)
                recorded.pop(slot, None)
                if self._conversion_inputs:
                    self._conversion_inputs = frozenset(
                        entry for entry in self._conversion_inputs if entry[:2] != slot
                    )
        user_input_keys.difference_update(forgotten)

    def _seed_input_storage(self, period: Period, branch_name: str) -> None:
        """Capture registered input locations before their first new write.

        Restoration can register inputs without this holder's tier metadata.
        Only an already-recorded slot can inherit storage's input marks: an
        unrecorded cache value must never become a replayable input.
        """
        recorded = getattr(self, "_user_input_storage", None)
        slot = (branch_name, str(period))
        if recorded is not None and slot in recorded:
            return
        keys = getattr(self.simulation, "_user_input_keys", ())
        if (self.variable.name, branch_name, period) not in keys:
            return
        locations = frozenset(
            location
            for location, storage in (
                ("memory", self._memory_storage),
                ("disk", self._disk_storage),
            )
            if storage is not None
            and storage.has(period, branch_name)
            and not storage.is_derived(period, branch_name)
        )
        if recorded is None:
            recorded = self._user_input_storage = {}
        recorded[slot] = (period, locations)

    def _record_input_storage(
        self, period: Period, branch_name: str, storage: str, is_input: bool = True
    ) -> None:
        """Remember which tier received the actual ``set_input`` value.

        Storage's carry-over marks are broader: ``put_in_cache`` defaults to
        ``derived=False`` without making its value a replay/export input.
        Keep this metadata only for slots that have received an input, with
        immutable locations so clones can copy the index independently.
        """
        recorded = getattr(self, "_user_input_storage", None)
        slot = (branch_name, str(period))
        if not is_input and (recorded is None or slot not in recorded):
            return
        if recorded is None:
            recorded = self._user_input_storage = {}
        _, locations = recorded.get(slot, (period, frozenset()))
        locations = locations | {storage} if is_input else locations - {storage}
        recorded[slot] = (period, locations)

    def _stores_user_input(
        self, period: Period, branch_name: str, storage_name: str | None = None
    ) -> bool:
        """Whether an actual input survives in either tier, without reading it.

        Called only for a slot already in the simulation's replay record.
        Register-only inputs (including restored inputs) may have no location
        metadata yet; their existing storage marks identify the surviving
        tier. Marks never add an unrecorded slot to the replay record.

        With ``storage_name``, check only that tier so input helpers can
        discard a cache in one tier while keeping an input in the other.
        """
        recorded = getattr(self, "_user_input_storage", {}).get(
            (branch_name, str(period))
        )
        locations = recorded[1] if recorded is not None else {"memory", "disk"}
        for location, storage in (
            ("memory", self._memory_storage),
            ("disk", self._disk_storage),
        ):
            if (
                (storage_name is None or location == storage_name)
                and location in locations
                and storage is not None
                and storage.has(period, branch_name)
                and not storage.is_derived(period, branch_name)
            ):
                return True
        return False

    def _storage_period(self, period: Period) -> Period:
        """Return the period storage keys a value for ``period`` under.

        Match the string key's aliases using the period fields: eternity for
        an eternal variable, and a year for twelve months. Do not reparse the
        string: valid early-year periods stringify without leading zeros.
        """
        if self._memory_storage.is_eternal:
            return periods.period(periods.ETERNITY)
        period = periods.period(period)
        if period.unit in (periods.MONTH, periods.YEAR):
            unit, size = period.unit, period.size
            if unit == periods.MONTH and size == _MONTHS_PER_YEAR:
                unit, size = periods.YEAR, 1
            start = periods.instant((period.start.year, period.start.month, 1))
            return Period((unit, start, size))
        return period

    def _drop_computed(self, since: int | None = None) -> int:
        """Delete every stored value that is not an input, and return how many.

        With ``since``, only values stored with that sequence number or a
        later one are deleted. Inputs are values stored through
        :meth:`set_input`, on any branch.
        """
        if (self._memory_storage._inputs or self._disk_storage is not None) and getattr(
            self.simulation, "_user_input_keys", None
        ) is not None:
            from .helpers import (  # noqa: PLC0415  # import cycle: helpers imports holder, which imports this module
                _is_input,
                _period_from_storage_key,
            )

            # Carry-over marks also include low-level cache writes. Only an
            # actual supplied input in this tier survives a branch's drop.
            for storage_name, storage in (
                ("memory", self._memory_storage),
                ("disk", self._disk_storage),
            ):
                if storage is None:
                    continue
                candidate_keys = (
                    storage._inputs
                    if storage_name == "memory"
                    else storage._files.keys() - storage._derived
                )
                kept = set()
                recorded = getattr(self, "_user_input_storage", {})
                for key in candidate_keys:
                    branch_name, period_string = (
                        key.split(":", 1)
                        if storage_name == "memory"
                        else key.rsplit("_", 1)
                    )
                    input_storage = recorded.get((branch_name, period_string))
                    if input_storage is not None:
                        stored_period = input_storage[0]
                    else:
                        try:
                            stored_period = _period_from_storage_key(period_string)
                        except ValueError:
                            continue
                    if _is_input(
                        cast("Holder", self), stored_period, branch_name, storage_name
                    ):
                        kept.add(key)
                storage.mark_derived_except(kept)
        dropped = self._memory_storage.drop_computed(since=since)
        if self._disk_storage is not None:
            dropped += self._disk_storage.drop_computed(since=since)
        return dropped

    def _record_inputs(self, since: int | None = None) -> None:
        """Record in the simulation's history each input stored from ``since`` on."""
        recorder = getattr(
            getattr(self, "simulation", None), "_dependency_recorder", None
        )
        if recorder is not None:
            # Records of inputs already stored: no calculation's store.
            recorder._replaying += 1
        try:
            for storage in (self._memory_storage, self._disk_storage):
                if storage is not None:
                    for period, sequence_number in storage.inputs_since(since):
                        self._record_store(period, sequence_number)
        finally:
            if recorder is not None:
                recorder._replaying -= 1

    def _is_input(self, period: Period, branch_name: str = "default") -> bool:
        """Return whether ``branch_name`` itself holds an input for ``period``.

        The value must be stored for ``period`` under ``branch_name`` itself, as
        the supplied input that ``get_array`` reads.
        """
        from .helpers import (  # noqa: PLC0415  # import cycle: helpers imports holder, which imports this module
            _is_input,
        )

        for storage_name, storage in (
            ("memory", self._memory_storage),
            ("disk", self._disk_storage),
        ):
            if storage is not None and storage.has(period, branch_name):
                return _is_input(
                    cast("Holder", self), period, branch_name, storage_name
                )
        return False

    def _conversion_input_wins(
        self, period: Period, branch_name: str, *, supplied: bool = False
    ) -> bool:
        """Recognize a visible input supplied during this or an earlier conversion."""
        if not supplied and not self._conversion_inputs:
            return False
        tier = "memory" if self._memory_storage.has(period, branch_name) else "disk"
        slot = (branch_name, str(self._storage_period(period)), tier)
        if supplied:
            self._conversion_inputs |= {slot}
        return slot in self._conversion_inputs

    def _stored_sequence_number(
        self, period: Period, branch_name: str = "default"
    ) -> int | None:
        """Return the sequence number of the value stored for ``period``.

        The value is the one stored on ``branch_name``, in memory or else on
        disk. Return ``None`` when neither holds a number for it.
        """
        if self.variable.definition_period == periods.ETERNITY:
            period = periods.period(periods.ETERNITY)
        period = periods.period(period)
        number = self._memory_storage._sequence_numbers.get(f"{branch_name}:{period}")
        if number is None and self._disk_storage is not None:
            number = self._disk_storage._sequence_numbers.get(f"{branch_name}_{period}")
        return number

    def stored_after(self, sequence: int) -> list[tuple[str, Period]]:
        """List the branch and period of each value stored after ``sequence``."""
        return [
            (branch_name, period)
            for branch_name, period in cast("Holder", self).get_known_branch_periods()
            if (self._stored_sequence_number(period, branch_name) or 0) > sequence
        ]

    def _mark_derived_except(self, kept: Iterable[tuple[str, Period | str]]) -> None:
        """Mark every stored value derived except those for the pairs in ``kept``.

        ``kept`` holds ``(branch_name, period)`` pairs. The values stored for
        them, in memory and on disk, are left as they are.
        """
        memory_keys, disk_keys = set(), set()
        eternal = self.variable.definition_period == periods.ETERNITY
        for branch_name, kept_period in kept:
            period = periods.period(periods.ETERNITY if eternal else kept_period)
            memory_keys.add(f"{branch_name}:{period}")
            disk_keys.add(f"{branch_name}_{period}")
        self._memory_storage.mark_derived_except(memory_keys)
        if self._disk_storage is not None:
            self._disk_storage.mark_derived_except(disk_keys)

    def _has_unnumbered_values(self) -> bool:
        return self._memory_storage.has_unnumbered_values() or (
            self._disk_storage is not None
            and self._disk_storage.has_unnumbered_values()
        )

    def _input_kind_and_branch(
        self, branch_name: str, *, derived: bool, is_input: bool | None
    ) -> tuple[bool, str]:
        """Return whether ``_set`` stores an input, and the branch it stores for.

        A value is an input when stored while ``set_input`` runs, unless the
        caller says otherwise (``put_in_cache`` stores calculated values,
        including those a custom ``set_input`` handler calculates) or it is
        ``derived``. An input for ``default`` goes to the branch the innermost
        running ``set_input`` stores for.
        """
        simulation = getattr(self, "simulation", None)
        user_input_contexts = (
            None if derived else getattr(simulation, "_user_input_contexts", None)
        )
        if is_input is None:
            is_input = bool(user_input_contexts)
        if is_input and user_input_contexts and branch_name == "default":
            branch_name = user_input_contexts[-1]
        return is_input, branch_name

    def _input_storage_period(
        self, period: Period, branch_name: str, *, is_input: bool, derived: bool
    ) -> Period | None:
        """Return the storage period of the value ``_set`` stores for ``period``.

        ``None`` when nothing records whether it is an input: it is not one,
        the holder has no record of input tiers, and the simulation records
        no inputs (or the value is ``derived``). Otherwise the record of the
        slot's input tiers is first seeded from storage.
        """
        simulation = getattr(self, "simulation", None)
        if not (
            is_input
            or hasattr(self, "_user_input_storage")
            or (not derived and getattr(simulation, "_user_input_keys", None))
        ):
            return None
        stored_period = self._storage_period(period)
        self._seed_input_storage(stored_period, branch_name)
        return stored_period

    def _record_stored_input_tier(
        self, period: Period, branch_name: str, tier: str, *, is_input: bool
    ) -> None:
        """Record whether the value ``_set`` stored in ``tier`` is an input.

        ``period`` is the storage period. The value replaces any conversion
        input of that slot.
        """
        if self._conversion_inputs:
            self._conversion_inputs -= {(branch_name, str(period), tier)}
        self._record_input_storage(period, branch_name, tier, is_input=is_input)
