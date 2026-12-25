"""The attributes ``Holder``'s parts read, and how a holder finds its stored values."""

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core import periods
from policyengine_core.data_storage import InMemoryStorage, OnDiskStorage
from policyengine_core.periods import Period

if TYPE_CHECKING:
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.variables import Variable


def _memory_used_percent() -> float:
    """Return the share of the machine's memory in use, in percent."""
    import psutil

    return psutil.virtual_memory().percent


class _HolderState:
    """Declare the attributes of ``Holder`` that its parts use."""

    simulation: "Simulation"
    variable: "Variable"
    _memory_storage: InMemoryStorage
    _disk_storage: OnDiskStorage | None
    _user_input_storage: dict[tuple[str, str], tuple[Period, frozenset[str]]]
    _conversion_inputs: frozenset[tuple[str, str, str]]


class _HolderStorage(_HolderState):
    """Find the branch storing a value, record stores, drop stale cached values."""

    def _record_store(self, period: Period, sequence_number: int) -> None:
        simulation = getattr(self, "simulation", None)
        if simulation is None:
            return
        variable = self.variable
        if variable.definition_period == periods.ETERNITY:
            period = periods.period(periods.ETERNITY)
        elif not isinstance(period, Period):
            period = periods.period(period)
        simulation._get_store_history().record_store(
            variable.name, period, sequence_number
        )
        recorder = getattr(simulation, "_dependency_recorder", None)
        if recorder is not None:
            recorder._note_store(self, period)

    def _stores(self, period: Period, branch_name: str) -> bool:
        """Return whether a value is stored for ``period`` under ``branch_name``.

        Check memory storage, then disk storage, without reading or copying the
        value.
        """
        return self._memory_storage.has(period, branch_name) or (
            self._disk_storage is not None
            and self._disk_storage.has(period, branch_name)
        )

    def _readable_branches(self, branch_name: str = "default") -> list[str]:
        """Return the names of the branches ``get_array`` reads, in lookup order.

        The order is the branch, its ``parent_branch`` ancestors, then
        ``default``, with no name repeated.
        """
        names = [branch_name]
        if branch_name != "default":
            parent = (
                getattr(self.simulation, "parent_branch", None)
                if self.simulation
                else None
            )
            while parent is not None:
                names.append(parent.branch_name)
                parent = getattr(parent, "parent_branch", None)
            names.append("default")
        return list(dict.fromkeys(names))

    def _branch_storing(self, period: Period, branch_name: str = "default") -> str:
        """Return the branch whose stored value ``get_array`` reads.

        That is the value ``get_array(period, branch_name)`` reads. Return
        ``None`` if no branch it reads stores one.
        """
        for name in self._readable_branches(branch_name):
            if self._stores(period, name):
                return name
        return None

    def is_derived(self, period: Period, branch_name: str = "default") -> bool:
        """Return whether the value ``get_array`` reads was calculated.

        The value is the one ``get_array(period, branch_name)`` reads, and
        ``True`` means the simulation calculated it rather than it being set
        as an input.

        The answer comes from the branch that stores the value read: the
        branch itself, else its ``parent_branch`` ancestors, else
        ``default``. ``False`` if no value is stored for ``period``.
        """
        storing = self._branch_storing(period, branch_name)
        if storing is None:
            return False
        if self._memory_storage.has(period, storing):
            return self._memory_storage.is_derived(period, storing)
        return self._disk_storage.is_derived(period, storing)

    def get_input_periods(self, branch_name: str = "default") -> list[Period]:
        """Return the periods for which the value ``get_array`` reads is an input.

        The value is the one ``get_array(period, branch_name)`` reads, and an
        input is a value set rather than one the simulation calculated (see
        ``put_in_cache``). Periods stored only under branches this one cannot
        read are left out.

        One pass over the stored keys: for each period, the key ``get_array``
        reads first (the branch before its ancestors, memory before disk).
        """
        recorder = getattr(self.simulation, "_dependency_recorder", None)
        if recorder is not None:
            recorder._note_known_periods_read(self)
        rank = {
            name: index
            for index, name in enumerate(self._readable_branches(branch_name))
        }
        storages = [self._memory_storage]
        if self._disk_storage is not None:
            storages.append(self._disk_storage)
        read = {}
        for order, storage in enumerate(storages):
            for stored_branch, period in storage.get_known_branch_periods():
                if stored_branch not in rank:
                    continue
                key = (rank[stored_branch], order)
                if period not in read or key < read[period][0]:
                    read[period] = (key, storage, stored_branch)
        return [
            period
            for period, (_, storage, stored_branch) in read.items()
            if not storage.is_derived(period, stored_branch)
        ]

    def _evict_fast_cache(
        self, period: Period, branch_name: str, contained: bool = False
    ) -> None:
        """Drop the simulation's ``_fast_cache`` entries a storage change makes stale.

        ``Simulation.calculate`` answers a repeated request from
        ``_fast_cache``, keyed by ``(variable name, requested period)``,
        before it reads this holder. So every write into, or delete from,
        this holder's storage drops the entries for the periods it changes;
        otherwise ``calculate`` kept returning the value the storage no
        longer held (for example after ``holder.set_input``).

        The fast cache belongs to this holder's simulation: a branch has its
        own holders and its own fast cache, and keeps the values it started
        with, so nothing outside this simulation is touched. Nor is anything
        here when ``branch_name`` is a branch this simulation does not read.

        A write changes one storage key: ``period``, or, for an ETERNITY
        variable, the one value every period reads. A delete (``contained``)
        removes every period ``period`` contains, or every period when
        ``period`` is ``None``.
        """
        simulation = self.simulation
        fast_cache = getattr(simulation, "_fast_cache", None)
        if not fast_cache:
            return
        name = self.variable.name
        drop_all = period is None or self.variable.definition_period == periods.ETERNITY
        if not drop_all:
            period = periods.period(period)
            if not contained and (name, period) not in fast_cache:
                return
        visible_branch_names = getattr(simulation, "_get_visible_branch_names", None)
        if visible_branch_names is not None and branch_name not in (
            visible_branch_names()
        ):
            return
        if not drop_all and not contained:
            del fast_cache[(name, period)]
            return
        stale_keys = [
            key
            for key in fast_cache
            if key[0] == name
            and (drop_all or not isinstance(key[1], Period) or period.contains(key[1]))
        ]
        for key in stale_keys:
            del fast_cache[key]

    def create_disk_storage(
        self, directory: str | None = None, preserve: bool = False
    ) -> OnDiskStorage:
        """Create storage for this holder, or a named directory for a dump.

        Independently created temporary storages have distinct directories,
        even when a clone still reads an earlier holder for this variable.
        Explicit or preserved storages keep the ``directory/variable`` layout.
        """
        if directory is None and not preserve:
            storage_dir = tempfile.mkdtemp(
                prefix=f"{self.variable.name}_",
                dir=self.simulation.data_storage_dir,
            )
        else:
            if directory is None:
                directory = self.simulation.data_storage_dir
            storage_dir = os.path.join(directory, self.variable.name)  # noqa: PTH118  # stored as the disk storage's folder
            Path(storage_dir).mkdir(parents=True, exist_ok=True)
        # In the temporary folder the simulation made, the storage (and every
        # clone or copy of it) keeps the folder until it is collected, so the
        # folder outlives the simulation while a clone still reads it (see
        # ``OnDiskStorage``).
        return OnDiskStorage(
            storage_dir,
            is_eternal=(self.variable.definition_period == periods.ETERNITY),
            preserve_storage_dir=preserve,
        )
