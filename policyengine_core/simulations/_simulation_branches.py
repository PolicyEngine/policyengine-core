"""The part of ``Simulation`` that clones simulations and makes their branches."""

from __future__ import annotations

import os
import types
from contextvars import ContextVar
from typing import TYPE_CHECKING, cast

from policyengine_core import commons
from policyengine_core.data_storage.storage_directory import directory_containing
from policyengine_core.simulations._frames import (
    _calculation_frames,
    _dependency_recordings_open,
    _note_unrecorded_simulation,
)
from policyengine_core.simulations._root_entities import (
    _own_entities,
    _root_entity_keys,
)
from policyengine_core.simulations._simulation_dataset_inputs import _DatasetInputs

if TYPE_CHECKING:
    from policyengine_core.simulations._simulation_current_law import (
        _CurrentLawSource,
    )
    from policyengine_core.simulations.simulation import Simulation


class _BranchClone:
    """The simulation ``get_branch`` is cloning into a new branch.

    ``get_branch`` announces the clone it is about to make, and ``clone``
    shares the cached arrays with the copy (instead of copying them) only for
    that simulation, and only once: the first ``clone`` of it while
    ``get_branch`` runs. Any other ``clone`` call made meanwhile, or after
    ``get_branch`` returns, copies as usual. A subclass's ``clone`` normally
    reaches this class's ``clone`` once, through ``super().clone``; if it
    first clones the same simulation directly, that clone is the one that
    shares.
    """

    def __init__(self, simulation: Simulation) -> None:
        self.simulation = simulation
        self.pending = True


# Set by ``get_branch`` around its ``clone`` call. This is a context variable
# rather than a ``clone`` argument because country packages override ``clone``
# with its existing signature and call ``super().clone`` (policyengine-us's
# SPM ``Simulation`` does), so an extra argument could not reach this class's
# ``clone`` through them.
_branch_clone: ContextVar[_BranchClone | None] = ContextVar(
    "_branch_clone", default=None
)


class _Branches(_DatasetInputs):
    """Clone the simulation."""

    def _copy_attributes_to(self, new: Simulation) -> None:
        """Copy this simulation's instance attributes to ``new``, its clone.

        Leaves out those ``clone`` gives the clone itself. Aliases of this
        simulation's methods (``calc`` and ``df``, and any a subclass adds)
        are bound methods of this simulation, which a plain copy carries over
        as they are: the clone's ``calc`` calculated on this simulation, and
        kept it alive. Each is bound to the clone instead.
        """
        new_dict = new.__dict__
        for key, value in self.__dict__.items():
            if key not in (
                "debug",
                "trace",
                "tracer",
                "branches",
                "_fast_cache",
                # A copy of a read-only simulation is not read-only.
                "_read_only",
                "_read_only_parameters",
                # A copy is not counted: it would add to this simulation's
                # figures under the same branch name. ``get_branch`` passes
                # them on to a branch, under the branch's name.
                "_calculation_counts",
                # Nor recorded: ``get_branch`` gives a branch the recorder.
                "_dependency_recorder",
            ):
                new_dict[key] = value
        for key, value in new_dict.items():
            if isinstance(value, types.MethodType) and value.__self__ is self:
                new_dict[key] = types.MethodType(value.__func__, new)

    def _set_clone_storage_folder(self, new: Simulation) -> None:
        """Set where ``new``, a clone of this simulation, stores values on disk.

        The clone stores what it puts on disk in a folder of its own, made
        when first needed, never in this simulation's. Disk storages the two
        each made for a variable in one folder would write the same files
        (the clone keeps the branch name), and each would remove the other's
        files when collected. The disk storages the clone copies from this
        simulation's holders do read this simulation's files: they keep its
        folder until they are collected (see ``OnDiskStorage.clone``). A
        clone of a simulation given a folder makes its own inside that one,
        and so does one made in a process forked from the one this
        simulation's folder is for (see ``data_storage_dir``). Until it makes
        its own, it keeps the temporary folder it will make it in, if a
        simulation made that one.
        """
        if self._data_storage_dir is not None and (
            not self._made_data_storage_dir()
            or self._storage_dir_pid not in (None, os.getpid())
        ):
            new._storage_dir_parent = self._data_storage_dir
        new._data_storage_dir = None
        new._storage_directory = None
        if new._storage_dir_parent is not None:
            new._storage_dir_keeper = directory_containing(new._storage_dir_parent)

    def _give_clone_current_law(
        self,
        new: Simulation,
        current_law: _CurrentLawSource,
        *,
        branching: bool,
        debug: bool,
        trace: bool,
    ) -> None:
        """Give ``new``, a clone of this simulation, its record of current law.

        ``current_law`` is this simulation's record. A branch shares its
        parent's record of where its current-law values come from: formulas
        that run in a branch read the parent's current-law copy.
        ``get_branch`` gives the branch that record once the clone is made.
        Until then, every clone of this simulation made while it is announced
        as a branch's (``branching``; not only the one that shares its arrays:
        a subclass ``clone`` may clone it directly first, and a country
        package may announce a clone only to share arrays; see
        ``_BranchClone``) gets a record of its own that does not refer to
        this simulation.
        """
        if branching:
            new.__dict__["_current_law"] = current_law.for_announced_branch(
                cast("Simulation", self), new
            )
        elif current_law.owner is self:
            # This simulation's own record. A shared copy filled this
            # simulation's caches with the clone's current-law calculations
            # and took inputs set through either, ``subsample`` of the clone
            # left the copy at the old size, and the clone kept this
            # simulation alive through the copy's ``parent_branch``. A record
            # this simulation shares with its parent stays shared.
            new.__dict__["_current_law"] = current_law.for_clone(
                cast("Simulation", self), new, debug, trace
            )
        new_current_law = new.__dict__["_current_law"]
        if new_current_law is not current_law and new_current_law.simulation is None:
            # The clone builds its own copy from its own inputs when it needs
            # one, so an input set on the clone reaches it; values supplied for
            # this simulation's inputs would not. ``get_branch`` gives a branch
            # this simulation's values back.
            new.__dict__["_supplied_current_law"] = None

    def clone(
        self,
        debug: bool = False,
        trace: bool = False,
        clone_tax_benefit_system: bool = True,
    ) -> Simulation:
        """Copy the simulation just enough to run the copy.

        Running the copy doesn't modify the original simulation. The copy records its
        own cache invalidations (``invalidated_caches``, starting from this
        simulation's pending ones). A simulation that
        compares with current law gives the copy its own current-law copy
        only if it has built one (see :meth:`current_law_simulation`): if
        that is a branch of this simulation, the copy gets a copy of that
        branch as its own, a branch of the copy under the same name, with the
        same tax-benefit system, traced in the copy if it is traced in this
        simulation, and not read-only until a declared call reaches it. A
        copy not built yet is built by the copy from its own inputs when it
        needs one, so an input set on the copy reaches it. Any other
        current-law simulation is shared: a branch's is its parent's, and a
        simulation a country package built and assigned to ``baseline`` is
        shared unless the package copies it in its own ``clone``.

        Every cached array is copied, except in the first ``clone`` of this
        simulation made while ``get_branch`` is creating a branch of it: that
        copy shares the arrays until it reads them (see :meth:`get_branch`).
        A subclass's ``clone`` that calls this one through ``super().clone``
        takes part in that the same way. A subclass ``clone`` that first
        clones the same simulation directly gets the sharing in that direct
        clone instead, and its branch is a full copy.

        The copy's method aliases (``calc``, ``df``, and any other bound
        method of this simulation kept on the instance) are bound to the
        copy. With ``clone_tax_benefit_system``, the copy of the system names
        the copy as its simulation and the copy's populations use its
        entities, so nothing in the copy refers back to this simulation
        through them. Without it, the copy shares this simulation's system,
        which still names this simulation.
        """
        # A simulation saved by an earlier core keeps ``baseline`` in its
        # instance dictionary; turn it into this simulation's record first, so
        # the copy below does not carry the bare attribute.
        current_law = self._current_law_source()
        request = _branch_clone.get()
        share_arrays = (
            request is not None and request.pending and request.simulation is self
        )
        if share_arrays:
            request.pending = False
        new = cast("Simulation", commons.empty_clone(self))
        self._copy_attributes_to(new)
        new._fast_cache = {}
        self._set_clone_storage_folder(new)
        # Each simulation records its own inputs. A shared record let an
        # input set on one replay, in the other's ``apply_reform``, whatever
        # the other had calculated for that period, as an input.
        if hasattr(self, "_user_input_keys"):
            new._user_input_keys = set(self._user_input_keys)
        # Each records its own invalidations, too. With one set, a spiral in
        # one (in a branch, say) made the other delete, at its next purge,
        # its own cached values for those variables and periods, inputs
        # among them. Invalidations this simulation has not purged yet carry
        # over: the clone's cached arrays start as copies of its arrays.
        if getattr(self, "invalidated_caches", None) is not None:
            new.invalidated_caches = set(self.invalidated_caches)

        # Only pass ``share_arrays`` when sharing, so a population or holder
        # ``clone`` override with the earlier signature still deep-copies.
        sharing = {"share_arrays": True} if share_arrays else {}
        new.persons = self.persons.clone(new, **sharing)
        setattr(new, new.persons.entity.key, new.persons)
        new.populations = {new.persons.entity.key: new.persons}
        new.branches = {}

        for entity in self.tax_benefit_system.group_entities:
            population = self.populations[entity.key].clone(new, new.persons, **sharing)
            new.populations[entity.key] = population
            setattr(
                new, entity.key, population
            )  # create shortcut simulation.household (for instance)
        # Root populations (see ``RootPopulation``) have no members.
        for key in sorted(_root_entity_keys(self.tax_benefit_system)):
            source = self.populations.get(key)
            if source is None:
                continue
            population = source.clone(new, **sharing)
            new.populations[key] = population
            setattr(new, key, population)
        if clone_tax_benefit_system:
            system = self.tax_benefit_system.clone()
            new.tax_benefit_system = system
            # The copy of the system is the clone's alone. It names the clone
            # as its simulation, as a new simulation's system does, and the
            # clone's populations use its entities, so they look variables up
            # in it. They had kept this simulation's system: a variable a
            # reform added to the clone's was not found, and the clone kept
            # this simulation alive through it.
            system.simulation = new
            entities = _own_entities(system)
            for population in new.populations.values():
                population.entity = entities[population.entity.key]
        else:
            new.tax_benefit_system = self.tax_benefit_system
        new.debug = debug
        new.trace = trace
        # The copy holds what this simulation holds, so it starts from what
        # those values may have been calculated from, and diverges from there.
        new._store_history = self._get_store_history().copy()
        new._requested_variables = set(self._get_requested_variables())
        # Calculations running in this simulation are not running in the copy.
        new._calculations_in_flight = 0
        new._open_frames = set()
        # A direct clone can retain its source's branch name and parent while
        # taking different inputs. ``get_branch`` marks the returned branch
        # after assigning its ancestry, for comparable recreated branches.
        new._fixed_point_branch = False
        # A ``set_input`` running on this simulation is not running on the copy.
        new._user_input_contexts = []

        branching = request is not None and request.simulation is self
        self._give_clone_current_law(
            new, current_law, branching=branching, debug=debug, trace=trace
        )

        if _dependency_recordings_open() and not branching:
            _note_unrecorded_simulation(new)
        return new

    def _registered_branch(self, name: str) -> Simulation:
        """Return the branch registered under ``name``, noting the lookup."""
        branch = self.branches[name]
        frames = _calculation_frames.get()
        if frames:
            # The lookup name can differ from the branch object's own
            # name, so retain the registration actually resolved.
            frames[-1].registrations.add((self, name, branch))
        return branch

    def _share_tracers_and_counts(
        self, branch: Simulation, name: str, *, clone_system: bool
    ) -> None:
        """Give ``branch`` this simulation's recorder, tracer and counter."""
        recorder = getattr(self, "_dependency_recorder", None)
        if recorder is not None:
            # Before ``trace``, whose setter then keeps the recorder.
            branch.__dict__["_dependency_recorder"] = recorder
        if self.trace:
            branch.trace = True
            branch.tracer = self.tracer
        if recorder is not None:
            current_law = self.__dict__.get("_current_law")
            recorder._branch_created(
                self,
                branch,
                clone_system=clone_system,
                current_law_copy=name == "baseline"
                and getattr(current_law, "building", False),
            )
        counts = getattr(self, "_calculation_counts", None)
        if counts is not None:
            branch.__dict__["_calculation_counts"] = counts
