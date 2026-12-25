"""The part of ``Simulation`` that applies reforms and binds populations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from policyengine_core import periods
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.periods.config import ETERNITY
from policyengine_core.reforms.reform import Reform
from policyengine_core.simulations._frames import _calculation_frames
from policyengine_core.simulations._simulation_current_law import (
    _CurrentLawReads,
)

if TYPE_CHECKING:
    from policyengine_core.periods import Period
    from policyengine_core.populations import Population
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem


@dataclass(frozen=True)
class PreservedUserInput:
    variable_name: str
    branch_name: str
    period: Period
    value: object
    storage: str
    disk_key: str | None = None
    disk_file: str | None = None
    disk_enum: object = None


def _reform_inputs(
    populations: dict[str, Population],
    visible: list[str],
    keys: set[tuple[str, str, Period]],
    before: int,
) -> set[str]:
    """Find visible inputs the reform stored, including replacements."""
    return {
        name
        for population in populations.values()
        for name, branch, period in population.stored_after(before)
        if branch in visible
        and (name, branch, period) in keys
        and population.get_holder(name)._stores_user_input(period, branch)
    }


class _ReformApplication(_CurrentLawReads):
    """Apply reforms, and bind the populations and the tax-benefit system."""

    def apply_reform(self, reform: tuple | Reform) -> None:
        """Apply ``reform`` to this simulation's tax-benefit system, in place.

        ``reform`` is a ``Reform`` subclass (the class, not an instance), a
        dictionary of parameter changes (read with ``Reform.from_dict``), or a
        tuple of reforms, applied in order. The populations and holders are
        then bound to the changed system, and every calculated value is
        dropped, here and in every branch below, keeping the inputs; a
        read-only branch keeps its values. Raises ``ReadOnlySimulationError``
        on a read-only simulation.
        """
        refuse_on_read_only(self, "apply_reform")
        if isinstance(reform, tuple):
            for subreform in reform:
                self.apply_reform(subreform)
        else:
            if isinstance(reform, dict):
                reform = Reform.from_dict(reform)
            # Check stores before cache invalidation replays every old input
            # with a fresh sequence number. A reform can also raise after
            # storing some of its inputs.
            # Nested reforms share a starting point until the next replay.
            # A clone copies instance attributes but starts its own reform.
            start = getattr(self, "_reform_input_start", None)
            nested = start is not None and start[0] == id(self)
            if not nested:
                self._reform_input_start = (
                    id(self),
                    self._inputs_set,
                    next_sequence_number(),
                )
            try:
                reform.apply(self.tax_benefit_system)
            finally:
                _, inputs_set, before = self._reform_input_start
                if not nested:
                    del self._reform_input_start
                if self._inputs_set != inputs_set:
                    stored = _reform_inputs(
                        self.populations,
                        self._get_visible_branch_names(),
                        self._user_input_keys,
                        before,
                    )
                    added = stored.difference(self.input_variables)
                    if added:
                        # A clone or branch may share its parent's list.
                        self.input_variables = [*self.input_variables, *sorted(added)]
        # Refresh holders before input replay looks them up in the new system.
        self._bind_to_tax_benefit_system()
        # Invalidate every cached value so the simulation recomputes under
        # the new tax-benefit system. Previously ``apply_reform`` left
        # ``_fast_cache``, in-memory holder storage, and on-disk holder
        # storage populated with pre-reform values, so the next
        # ``calculate`` call returned stale values (bug H3).
        self._invalidate_all_caches()
        if hasattr(self, "_reform_input_start"):
            self._reform_input_start = (
                id(self),
                self._inputs_set,
                next_sequence_number(),
            )

    def _invalidate_all_caches(self) -> None:
        """Purge cached formula output, preserving user-provided inputs.

        Called after ``apply_reform`` and any other operation that changes
        the tax-benefit system underneath an already-calculated simulation.

        Still-present supplied inputs are preserved from the tiers that
        hold them, so a structural reform applied after dataset load
        doesn't silently discard the dataset. A cache write replacing an
        input does not make that cached value a supplied input. Everything
        else (formula outputs, cached short-path results, on-disk caches) is
        wiped so the next ``calculate`` recomputes under the new
        tax-benefit system.

        A read-only simulation (see ``make_read_only``) keeps what it holds,
        and only its branches are cleared: it is reached here only as a
        branch of a simulation applying a reform, and if the reform changed
        its parameters, its next calculation raises instead.
        """
        if self.read_only:
            for branch in self.branches.values():
                branch._invalidate_all_caches()
            return
        self.invalidated_caches = set()
        # Snapshot user-provided inputs before wiping so they can be
        # replayed into the fresh storage.
        preserved = self._preserved_user_inputs()
        self._user_input_keys = {
            (user_input.variable_name, user_input.branch_name, user_input.period)
            for user_input in preserved
        }
        self._clear_holder_storages()
        for frame in _calculation_frames.get():
            frame.untracked_changes = True
        self._drop_computed()
        # Replay preserved user inputs so ``calculate`` still sees them.
        self._replay_preserved_user_inputs(preserved)
        for population in self.populations.values():
            for holder in population._holders.values():
                holder._record_inputs(None)
        for branch in self.branches.values():
            branch._invalidate_all_caches()

    def _preserved_user_inputs(self) -> list[PreservedUserInput]:
        """Return each recorded input that a holder still holds as supplied.

        Uses the storage API instead of hand-building keys, since ETERNITY
        variables canonicalize every period to the single ETERNITY storage
        key. Carry-over marks also include external cache writes, so only the
        tiers that still hold the recorded, supplied input are taken: memory
        first, else disk.
        """
        preserved: list[PreservedUserInput] = []
        user_input_keys = getattr(self, "_user_input_keys", None) or set()
        for variable_name, branch_name, period in user_input_keys:
            holder = self.get_holder(variable_name)
            holder._seed_input_storage(period, branch_name)
            locations = holder._user_input_storage[(branch_name, str(period))][1]
            memory = holder._memory_storage
            stored_value = (
                memory.get(period, branch_name)
                if "memory" in locations and not memory.is_derived(period, branch_name)
                else None
            )
            if stored_value is not None:
                preserved.append(
                    PreservedUserInput(
                        variable_name=variable_name,
                        branch_name=branch_name,
                        period=period,
                        value=stored_value,
                        storage="memory",
                    )
                )
                continue
            if (
                "disk" in locations
                and holder._disk_storage is not None
                and not holder._disk_storage.is_derived(period, branch_name)
            ):
                disk_period = (
                    periods.period(periods.ETERNITY)
                    if holder._disk_storage.is_eternal
                    else periods.period(period)
                )
                disk_key = f"{branch_name}_{disk_period}"
                disk_file = holder._disk_storage._files.get(disk_key)
                if disk_file is not None:
                    preserved.append(
                        PreservedUserInput(
                            variable_name=variable_name,
                            branch_name=branch_name,
                            period=period,
                            value=None,
                            storage="disk",
                            disk_key=disk_key,
                            disk_file=disk_file,
                            disk_enum=holder._disk_storage._enums.get(disk_file),
                        )
                    )
        return preserved

    def _clear_holder_storages(self) -> None:
        """Empty the storages of every holder, and its record of input tiers.

        Only holders that already exist on each population: lazy-creating a
        holder for every variable in the tax-benefit system (thousands in
        policyengine-us) inflated the cost of ``apply_reform`` from
        milliseconds to seconds and broke the YAML full-suite on downstream
        repos. Untouched variables have no holder and therefore nothing to
        wipe.
        """
        for population in self.populations.values():
            for holder in population._holders.values():
                memory_storage = holder._memory_storage
                memory_storage._arrays = {}
                memory_storage._unmark_dropped_keys()
                memory_storage._stop_sharing_dropped_keys()
                memory_storage._forget_dropped_numbers()
                disk_storage = holder._disk_storage
                if disk_storage is not None:
                    disk_storage._files = {}
                    disk_storage._derived = set()
                    disk_storage._forget_dropped_keys()
                if hasattr(holder, "_user_input_storage"):
                    holder._user_input_storage = {}

    def _replay_preserved_user_inputs(
        self, preserved: list[PreservedUserInput]
    ) -> None:
        """Store each preserved input again, in the tier it was preserved from.

        A disk input gets its file back under a new sequence number, so it is
        numbered after everything the wipe dropped.
        """
        for user_input in preserved:
            holder = self.get_holder(user_input.variable_name)
            if user_input.storage == "disk" and holder._disk_storage is not None:
                holder._disk_storage._files[user_input.disk_key] = user_input.disk_file
                holder._disk_storage._sequence_numbers[user_input.disk_key] = (
                    next_sequence_number()
                )
                if user_input.disk_enum is not None:
                    holder._disk_storage._enums[user_input.disk_file] = (
                        user_input.disk_enum
                    )
            else:
                holder._memory_storage.put(
                    user_input.value,
                    user_input.period,
                    user_input.branch_name,
                )
            holder._record_input_storage(
                user_input.period, user_input.branch_name, user_input.storage
            )

    def build_from_populations(self, populations: dict[str, Population]) -> None:
        """Build this simulation from populations that are already initialised.

        This method of initialisation requires the populations to be
        pre-initialised. Each is linked to this simulation, made an attribute
        named after its entity's key (see :meth:`create_shortcuts`), and the
        person population is set as ``persons``. Current-law values supplied
        before are dropped. Raises ``ReadOnlySimulationError`` on a read-only
        simulation.

        Args:
            populations (Dict[str, Population]): A dictionary of populations, indexed by
                entity key.

        """
        refuse_on_read_only(self, "build_from_populations")
        # Values supplied for the population being replaced do not describe
        # the new one.
        self._drop_supplied_current_law("the simulation's population was rebuilt")
        # Initial construction with populations lists their stored variables
        # separately in _recorded_input_variables and starts with no keys.
        rebuilding = hasattr(self, "populations") or hasattr(self, "input_variables")
        previous = self.__dict__.pop("_user_input_keys", None)
        if not getattr(self, "_user_input_contexts", None):
            self.__dict__.pop("_user_input_contexts", None)
        self._fast_cache = {}
        self.populations = populations
        self.persons: Population = self.populations[
            self.tax_benefit_system.person_entity.key
        ]
        self.link_to_entities_instances()
        # A rebuild can reuse some of our own holders. Read each source's
        # record once, including our old record for those reused holders.
        sources = {}
        for population in populations.values():
            for name, holder in population._holders.items():
                sources.setdefault(holder.simulation, {})[name] = holder
                holder.simulation = cast("Simulation", self)
        adopted = set()
        for source, holders in sources.items() if rebuilding else ():
            if source is self:
                keys = previous
            elif hasattr(source, "_user_input_keys"):
                keys = source._user_input_keys
            else:
                continue
            for name, branch, period in keys or ():
                holder = holders.get(name)
                if holder is not None and holder._stores_user_input(period, branch):
                    adopted.add((name, branch, period))
        # Custom constructors can leave the registry absent until the first input.
        if previous is not None or adopted:
            self._user_input_keys = adopted
        self.create_shortcuts()

    def link_to_entities_instances(self) -> None:
        """Set each population's ``simulation`` to this simulation."""
        for entity_instance in self.populations.values():
            entity_instance.simulation = cast("Simulation", self)

    def _bind_to_tax_benefit_system(self) -> None:
        """Make this simulation's populations and holders use its own system.

        For a simulation given another system after its populations were
        built: a reform simulation's current-law copy is a branch under the
        reform's system that is then given the baseline's
        (see ``_build_current_law_simulation``). Each population
        takes that system's entity, so it looks variables up there, and each
        holder takes that system's variable, so a variable the reform
        neutralized or redefined is the baseline's again. Holders, recorded
        inputs and ``input_variables`` entries are dropped for variables the
        system does not have (ones the reform added), and for variables whose
        holder was built for the reform's definition in a way a new variable
        cannot change: in another entity's population, or with storage for
        (or not for) an ``ETERNITY`` variable.

        After an in-place reform, compatible holders keep their storage and
        recorded inputs. Each existing branch binds to its own system, so
        shared-system branches follow the reform and a baseline keeps its
        baseline variables. This replaces ``input_variables`` and the
        recorded inputs only when it drops an entry, so a list that a clone or
        branch shares stays shared; the code that builds a baseline branch
        gives it a list of its own. Between reforms, ``Population.get_holder``
        keeps compatible holders on the current definitions.
        """
        if self.read_only:
            # Binding can drop holders, and with them what a read-only
            # simulation holds (see ``make_read_only``). Its branches are
            # bound as usual.
            for branch in self.branches.values():
                branch._bind_to_tax_benefit_system()
            return
        system = self.tax_benefit_system
        if system is None:
            # A reform simulation of a class with no default system instance
            # gets a baseline without a system; there is nothing to bind to.
            return
        dropped = self._bind_populations_to_system(system)
        variables = system.variables

        def kept(name: str) -> bool:
            # A reform may supply a new entity's input before we drop the old holder.
            return name in variables and (
                name not in dropped
                or name in self.populations[variables[name].entity.key]._holders
            )

        # Replace a record only when it loses a name, and never edit it in
        # place: a clone or branch may share its parent's, and callers may
        # hold it.
        user_input_keys = getattr(self, "_user_input_keys", None)
        if user_input_keys is not None and not all(
            kept(key[0]) for key in user_input_keys
        ):
            self._user_input_keys = {key for key in user_input_keys if kept(key[0])}
        input_variables = getattr(self, "input_variables", None)
        if input_variables is not None and not all(
            kept(name) for name in input_variables
        ):
            self.input_variables = [name for name in input_variables if kept(name)]
        for branch in self.branches.values():
            branch._bind_to_tax_benefit_system()

    def _bind_populations_to_system(self, system: TaxBenefitSystem) -> set[str]:
        """Give each population ``system``'s entity, and each holder its variable.

        Drop the holders of variables ``system`` does not have, and the
        holders its variables do not fit: those in another entity's
        population, or with storage for (or not for) an ``ETERNITY`` variable.
        Return the names of the dropped holders.
        """
        entities = {
            entity.key: entity
            for entity in [system.person_entity, *system.group_entities]
        }
        variables = system.variables
        dropped = set()
        for population in self.populations.values():
            population.entity = entities[population.entity.key]
            for name, holder in list(population._holders.items()):
                variable = variables.get(name)
                if (
                    variable is None
                    or variable.entity.key != population.entity.key
                    or (variable.definition_period == ETERNITY)
                    != holder._memory_storage.is_eternal
                ):
                    del population._holders[name]
                    dropped.add(name)
                else:
                    holder.variable = variable
        return dropped
