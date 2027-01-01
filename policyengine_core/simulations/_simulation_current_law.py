"""Where current-law values come from, and the part of ``Simulation`` reading them."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, cast

from policyengine_core import periods
from policyengine_core.errors import UndeclaredCurrentLawReadError
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.parameters._reform_record import take_values_of
from policyengine_core.periods import Period
from policyengine_core.periods.config import ETERNITY
from policyengine_core.reforms import Reform
from policyengine_core.simulations._parameter_trees import compare_parameter_trees
from policyengine_core.simulations._simulation_measurements import _Measurements
from policyengine_core.simulations.current_law_values import (
    LOGGER as CURRENT_LAW_VALUES_LOGGER,
)
from policyengine_core.simulations.current_law_values import (
    CurrentLawValues,
    check_population,
    prepare_supplied_values,
)
from policyengine_core.taxbenefitsystems.index_parameters import (
    index_parameter_changes,
)
from policyengine_core.taxbenefitsystems.parameter_build import (
    apply_parameter_changes,
    without_working_out,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.parameters import (
        Parameter,
        ParameterChange,
        ParameterNode,
    )
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.taxbenefitsystems.index_parameters import (
        IndexParameterChanges,
    )
    from policyengine_core.variables import Variable

    _IndexChanges = tuple[IndexParameterChanges, ...]


BUILT_FOR_INDEX_CHANGES = "_built_for_index_changes"
"""The attribute, on a current-law copy, that holds the run's changes to index
parameters when core built it. Its clones have it too."""


class _IndexedSystem(NamedTuple):
    """Current law's system with a run's changes to index parameters."""

    changes: tuple[IndexParameterChanges, ...]
    system: TaxBenefitSystem


def _system_with_index_changes(
    current_law_system: TaxBenefitSystem, index_changes: _IndexChanges
) -> TaxBenefitSystem:
    """Return a copy of current law's system with a run's changes to indexes.

    Amounts grow and are calculated from the changes where the run's own were,
    so that such a change alone makes no difference between the two.
    """
    # It has the marked parameters.
    shared_tree = cast("ParameterNode", current_law_system.parameters)
    system = current_law_system.clone()
    # The simulation that last used the shared system, which this one doesn't need.
    vars(system).pop("simulation", None)
    worked_out_from = [
        change for parameter in index_changes for change in parameter.worked_out_from
    ]
    if worked_out_from:
        # The shared tree is read, not written: the changes apply to a clone of it.
        system.parameters = shared_tree
        apply_parameter_changes(system, Reform.from_changes(worked_out_from))
    elif system.parameters is shared_tree:
        # A country package's system can keep its tree where ``clone`` leaves it.
        system.parameters = shared_tree.clone()
    tree = cast("ParameterNode", system.parameters)
    set_later: list[ParameterChange] = []
    for path, earlier, now in index_changes:
        if now[: len(earlier)] == earlier:
            set_later.extend(now[len(earlier) :])
        else:
            # A later reform replaced them, once other values had grown from them.
            take_values_of(
                cast("Parameter", tree.get_child(path)),
                cast("Parameter", shared_tree.get_child(path)),
            )
            set_later.extend(now)
    if set_later:
        # Nothing in the run was worked out from these, so nothing here is either.
        with without_working_out(system):
            system.apply_reform_set(Reform.from_changes(set_later))
    return system


class _CurrentLawSource:
    """Where a simulation's current-law values come from.

    ``compares`` says whether the simulation compares with current law (it
    was built with a reform, or a simulation was assigned to its
    ``baseline``). ``simulation`` is the simulation that calculates
    current-law values for it, once built or assigned, and ``owner`` the one
    it is built from. A simulation shares this record with the branches
    ``get_branch`` makes of it, as it shared its ``baseline`` before: a
    branch reads its parent's copy, built once from the parent's inputs.
    Assigning ``baseline`` gives the simulation a new record, so branches
    made before keep the old one. ``assigned`` marks a simulation assigned to
    ``baseline``, which core keeps as it was given and never makes read-only.
    ``indexed_system`` is the system built for a run that changes an index
    parameter (see :meth:`system`), with the changes it was built for; a new
    record made from this one is given it, so it is not built again.
    """

    # A record pickled by a core without index parameters lacks its own.
    indexed_system: _IndexedSystem | None = None

    def __init__(
        self,
        owner: Simulation,
        compares: bool,
        simulation: Simulation | None = None,
        assigned: bool = False,
        *,
        indexed_system: _IndexedSystem | None = None,
    ) -> None:
        self.owner = owner
        self.compares = compares
        self.simulation = simulation
        self.assigned = assigned
        self.building = False
        self.indexed_system = indexed_system

    def index_changes(self) -> _IndexChanges:
        """Return the owner's changes to index parameters.

        A copy core builds takes them. A simulation assigned to ``baseline``
        keeps the system it was built with.
        """
        current_law_system = self.owner.default_tax_benefit_system_instance
        if current_law_system is None:
            return ()
        return index_parameter_changes(
            self.owner.tax_benefit_system, current_law_system
        )

    def system(self) -> TaxBenefitSystem:
        """Return the tax-benefit system of current law for the owner's run.

        It is the system of the simulation that calculates current-law values,
        once built or assigned. Before that, it is the class's
        ``default_tax_benefit_system_instance``, which every simulation of a
        country package shares and nothing writes to. A run that changes a
        parameter marked ``index_parameter: true`` has a system of its own
        instead: a copy of the default system with the values the run's reform
        sets on those parameters, and with what grows or is calculated from
        them (see :func:`_system_with_index_changes`). It is built when first
        asked for.
        """
        copy = self.simulation_now()
        if copy is not None:
            return copy.tax_benefit_system
        current_law_system = self.owner.default_tax_benefit_system_instance
        changes = self.index_changes()
        if not changes:
            return current_law_system
        if self.indexed_system is None or self.indexed_system.changes != changes:
            system = _system_with_index_changes(current_law_system, changes)
            self.indexed_system = _IndexedSystem(changes, system)
        return self.indexed_system.system

    def simulation_now(self) -> Simulation | None:
        """Return the simulation that calculates current-law values, if there is one.

        A copy core built is dropped once the run's changes to index
        parameters differ from those it was built with. The next one is built
        from the inputs the owner holds when it is needed. A simulation
        assigned to ``baseline`` is kept.
        """
        copy = self.simulation
        if (
            copy is None
            or self.assigned
            or self.index_changes() == vars(copy).get(BUILT_FOR_INDEX_CHANGES, ())
        ):
            return copy
        self.simulation = None
        if self.owner.branches.get(copy.branch_name) is copy:
            del self.owner.branches[copy.branch_name]
        return None

    def has_parameters_of(self, system: TaxBenefitSystem) -> bool:
        """Return whether current law's parameters equal ``system``'s at every date."""
        changes = compare_parameter_trees(
            cast("ParameterNode", system.parameters),
            cast("ParameterNode", self.system().parameters),
        )
        return not changes.changed_paths

    def get(self, make_read_only: bool) -> Simulation:
        """Return the current-law copy, building it first if there is none yet.

        With ``make_read_only``, as for a declared call, a copy core built is
        made read-only (see ``Simulation.make_read_only``).
        """
        copy = self.simulation_now()
        if copy is None:
            if self.building:
                msg = (
                    "The current-law copy of this simulation was requested while "
                    "it was being built. _build_current_law_simulation must not "
                    "read current-law values or the baseline alias."
                )
                raise RuntimeError(msg)
            # The builder asks the owner for current law's system. This can be
            # the record from before a simulation was assigned to the owner's
            # ``baseline``, which branches made before it still read.
            owner_attributes = vars(self.owner)
            owners_record = owner_attributes.get("_current_law", self)
            index_changes = self.index_changes()
            owner_attributes["_current_law"] = self
            self.building = True
            try:
                copy = self.owner._build_current_law_simulation()
            finally:
                self.building = False
                owner_attributes["_current_law"] = owners_record
            # The copy is current law: it compares with nothing.
            copy.__dict__["_current_law"] = _CurrentLawSource(copy, compares=False)
            # It starts from the values supplied to the simulation it is
            # built from, as calculated values.
            self.owner._seed_current_law_copy(copy)
            vars(copy)[BUILT_FOR_INDEX_CHANGES] = index_changes
            self.simulation = copy
        if make_read_only and not self.assigned:
            copy.make_read_only()
        return copy

    def for_announced_branch(
        self, source: Simulation, clone: Simulation
    ) -> _CurrentLawSource:
        """Return the record for a clone of ``source`` announced as a branch.

        ``get_branch`` replaces it with ``source``'s own record once the
        clone is made, so its branches read ``source``'s copy. A caller that
        announces a clone as a branch only to share arrays (as
        policyengine-uk's subsample does) keeps this one: it does not refer to
        ``source``, and a copy that is a branch of ``source`` is not kept, so
        the clone builds its own from its own inputs when it needs one. A
        simulation assigned to ``baseline`` that is not a branch of
        ``source`` is shared, as ``clone`` shares it.
        """
        copy = self.simulation
        if copy is not None and getattr(copy, "parent_branch", None) is source:
            copy = None
        return _CurrentLawSource(
            clone,
            self.compares,
            simulation=copy,
            assigned=self.assigned and copy is not None,
            indexed_system=self.indexed_system,
        )

    def for_clone(
        self,
        source: Simulation,
        clone: Simulation,
        debug: bool,
        trace: bool,
    ) -> _CurrentLawSource:
        """Return the record for a clone of ``source``, whose record this is.

        A copy not built yet is not shared: the clone builds its own from its
        own inputs when it needs one. A built copy that is a branch of
        ``source`` is copied for the clone, as a branch of the clone; any
        other (a simulation a country package built and assigned) is shared.
        """
        copy = self.simulation_now()
        if copy is None or getattr(copy, "parent_branch", None) is not source:
            return _CurrentLawSource(
                clone,
                self.compares,
                simulation=copy,
                assigned=self.assigned,
                indexed_system=self.indexed_system,
            )
        # A copy of the copy, not a new branch of the clone: the clone's
        # cached arrays include values calculated under ``source``'s policy,
        # which a new branch would read as its own.
        new_copy = copy.clone(debug=debug, trace=trace, clone_tax_benefit_system=False)
        new_copy.parent_branch = clone
        # A copy traced in its simulation (as the builder makes it) is traced
        # in the clone.
        if copy.tracer is source.tracer:
            new_copy.tracer = clone.tracer
        if source.branches.get(copy.branch_name) is copy:
            clone.branches[copy.branch_name] = new_copy
        return _CurrentLawSource(
            clone,
            self.compares,
            simulation=new_copy,
            assigned=self.assigned,
            indexed_system=self.indexed_system,
        )


class _CurrentLawReads(_Measurements):
    """Read current-law values: supplied ones, or a copy under current law."""

    def _current_law_source(self) -> _CurrentLawSource:
        """Return this simulation's record of where its current-law values come from.

        A simulation that core's ``__init__`` did not build (a country
        package may build its own) gets one when first asked: it compares
        with current law only once a simulation is assigned to ``baseline``.
        """
        source = self.__dict__.get("_current_law")
        if source is None:
            # A simulation saved by a core that kept ``baseline`` as an
            # instance attribute, which the ``baseline`` property now hides.
            saved_baseline = self.__dict__.pop("baseline", None)
            source = _CurrentLawSource(
                cast("Simulation", self),
                compares=saved_baseline is not None,
                simulation=saved_baseline,
                assigned=saved_baseline is not None,
            )
            self.__dict__["_current_law"] = source
        return source

    def _report_current_law_call(
        self,
        call: str,
        variable: str | None = None,
        period: Period | None = None,
    ) -> None:
        """Report a declared current-law call to this simulation's tracer.

        A tracer without ``record_current_law_call`` (one written before core
        reported these calls) is not told.
        """
        record = getattr(getattr(self, "tracer", None), "record_current_law_call", None)
        if record is None:
            return
        if period is not None and not isinstance(period, Period):
            period = periods.period(period)
        record(call, variable, period, getattr(self, "branch_name", "default"))

    @property
    def compares_with_current_law(self) -> bool:
        """Whether this simulation compares with current law.

        True for a simulation built with a reform, and for its branches;
        False without a reform, and for the current-law copy itself.
        Assigning ``baseline`` changes it: a simulation makes it true, and
        ``None`` false. A declared call: it is reported to the simulation's
        tracer, and it never builds the current-law copy.
        """
        self._report_current_law_call("compares_with_current_law")
        return self._current_law_source().compares

    @property
    def current_law_system(self) -> TaxBenefitSystem:
        """The tax-benefit system of current law, without building a copy.

        For a simulation that compares with current law, the system its
        current-law copy calculates with: the copy's, once built or assigned,
        and before that the ``default_tax_benefit_system_instance`` of the
        simulation it will be built from. In a run whose reform sets values on
        parameters marked ``index_parameter: true``, it is instead a copy of
        that system with those values, and with what grew or was calculated
        from them in the run. Otherwise this simulation's own system. A
        declared call, reported to the simulation's tracer.
        """
        self._report_current_law_call("current_law_system")
        return self._current_law_system()

    def _current_law_system(self) -> TaxBenefitSystem:
        source = self._current_law_source()
        return source.system() if source.compares else self.tax_benefit_system

    def current_law_simulation(self) -> Simulation:
        """Return the simulation that calculates this simulation's current-law values.

        For a simulation that compares with current law, the current-law
        copy, built on the first call (by :meth:`_build_current_law_simulation`)
        from the inputs the simulation holds then, and registered in
        ``branches`` as ``baseline``, on a read-only simulation too (unlike
        its other branches). A branch gets its parent's. A copy core built is
        made read-only (see :meth:`make_read_only`); a simulation assigned to
        ``baseline`` is returned as it was given.
        Without a comparison, this simulation itself. A declared call,
        reported to the simulation's tracer.
        """
        self._report_current_law_call("current_law_simulation")
        source = self._current_law_source()
        if not source.compares:
            return cast("Simulation", self)
        return source.get(make_read_only=True)

    def supply_current_law_values(self, values: CurrentLawValues) -> None:
        """Use stored current-law values for this simulation's declared reads.

        ``values`` (a ``CurrentLawValues``; see
        ``policyengine_core.simulations.current_law_values``) are what a
        simulation run without a reform calculated over the same population.
        ``Simulation(..., current_law_values=values)`` calls this once its
        population is built. A caller that builds the population after
        construction, or a simulation that does not run core's constructor,
        calls it once the population is in place.

        Core checks one thing: each entity's ID array must equal the one saved
        with the values, element by element, with the same entities on both
        sides. To build arrays it can read, it also maps each Enum value to
        the variable's Enum class in the current-law system by member name,
        and checks each array's length against its variable's entity. Any of
        these failing raises ``CurrentLawValuesMismatchError``, naming the
        entity or the variable, and leaves the simulation as it was. Every
        other check on where the values came from (current law, dataset,
        year, model version and settings) belongs to the caller. In a run that
        changes an index parameter, current law has the run's values of it (see
        :attr:`current_law_system`), so the caller supplies only values that
        were calculated with the same ones.

        While the simulation compares with current law,
        ``Population.current_law`` (called without options) and
        :meth:`supplied_current_law_value` return a supplied value, not
        writable, without building the current-law copy, except where the
        simulation holds an input for that variable and period when the
        values are supplied (current law then starts from that input, as a
        copy built from those inputs does).
        A copy core builds
        starts from the supplied values as calculated values, so its branches
        do too; a simulation assigned to ``baseline`` is kept as it was given.
        A period or option not supplied is calculated by the copy. Supplied
        values are never inputs, so no uprating or carry-over starts from
        them.

        They describe current law for the inputs the simulation holds when
        they are supplied. Branches made with ``get_branch`` read them, as
        they read the simulation's copy. A clone made before the copy is built
        does not keep them: it builds its own copy from its own inputs, as a
        clone does without them. A clone made once the copy exists keeps a
        copy of that copy and the values. An input set afterwards on the
        simulation (other than for a supplied variable and period), or on its
        copy through the deprecated ``baseline`` alias, is not reflected in
        them. A deep copy or pickle of the simulation keeps them, with its
        inputs. :meth:`subsample` and :meth:`build_from_populations` drop them
        and log a warning on the
        ``policyengine_core.simulations.current_law_values`` logger, as does a
        read or a copy built after the population changed some other way.

        Supplying values again replaces them for this simulation and the
        branches made afterwards. Raises ``ValueError`` on a simulation that
        reads another simulation's current-law copy (a branch, or a clone of
        one: supply them to the simulation the branch was made from) and once
        the copy core
        builds exists, since it has calculated without them, and
        ``ReadOnlySimulationError`` on a read-only simulation.
        """
        refuse_on_read_only(self, "supply_current_law_values")
        current_law = self._current_law_source()
        if current_law.owner is not self:
            msg = (
                "This simulation reads the current-law copy of the simulation "
                "it was branched from (it is a branch, or a clone of one); "
                "supply current-law values to that simulation."
            )
            raise ValueError(msg)
        if current_law.simulation_now() is not None and not current_law.assigned:
            msg = (
                "Current-law values must be supplied before the simulation's "
                "current-law copy is built, and this simulation has built it."
            )
            raise ValueError(msg)
        check_population(cast("Simulation", self), values)
        system = self._current_law_system()
        supplied = prepare_supplied_values(values, system)
        # Where this simulation holds an input, current law starts from it, as
        # a copy built from these inputs does: such a value is not used.
        # Decided here, once, so every read in the run agrees, as they do
        # without supplied values, whatever inputs are set later.
        for variable_name, key in list(supplied.arrays):
            variable = system.variables.get(variable_name)
            if variable is not None and self._holds_input_for(
                variable, key.to_period()
            ):
                del supplied.arrays[(variable_name, key)]
        self.__dict__["_supplied_current_law"] = supplied

    def supplied_current_law_value(
        self, variable_name: str, period: Period | str | None = None
    ) -> ArrayLike | None:
        """Return the supplied current-law value of ``variable_name``, or ``None``.

        For helpers that have a cheaper way to proceed than calculating
        current law: it never builds the current-law copy. ``None`` when the
        simulation does not compare with current law, when no values were
        supplied (see :meth:`supply_current_law_values`), when they hold
        nothing for that period, or when the simulation held an input for the
        variable and period when they were supplied. The array is not
        writable. The variable must declare ``current_law_read = True``, as
        for ``Population.current_law``. A declared call, reported to the
        simulation's tracer.
        """
        variable = self._declared_current_law_variable(
            variable_name, "supplied_current_law_value"
        )
        self.populations[variable.entity.key].check_period_validity(
            variable_name, period
        )
        self._report_current_law_call(
            "supplied_current_law_value", variable_name, period
        )
        if not self._current_law_source().compares:
            return None
        return self._supplied_current_law_array(variable, period)

    def _supplied_current_law_array(
        self, variable: Variable, period: Period | str | None
    ) -> ArrayLike | None:
        """Return a declared read's supplied value, or ``None`` to calculate it."""
        supplied = self._supplied_current_law
        if supplied is None:
            return None
        array = supplied.get(variable, period)
        if array is None:
            return None
        population = self.populations.get(variable.entity.key)
        if population is None or population.count != len(array):
            # The population changed some way that did not drop them.
            self._drop_supplied_current_law(
                "the simulation's population no longer matches them"
            )
            return None
        return array

    def _holds_input_for(self, variable: Variable, period: Period | str) -> bool:
        if variable.name not in self.tax_benefit_system.variables:
            return False
        if variable.definition_period == ETERNITY:
            period = periods.period(ETERNITY)
        else:
            period = periods.period(period)
        holder = self.get_holder(variable.name)
        return period in holder.get_input_periods(self.branch_name)

    def _drop_supplied_current_law(self, reason: str) -> None:
        """Stop using supplied current-law values, and log why."""
        supplied = self._supplied_current_law
        if supplied is None:
            return
        self.__dict__["_supplied_current_law"] = None
        source_run_id = supplied.values.source_run_id
        CURRENT_LAW_VALUES_LOGGER.warning(
            "Dropped the current-law values supplied from simulation run %s, "
            "because %s; the current-law copy calculates them when a read needs "
            "them.",
            "(no id given)" if source_run_id is None else source_run_id,
            reason,
        )

    def _declared_current_law_variable(self, variable_name: str, call: str) -> Variable:
        """``variable_name`` in the current-law system, if it declares reads.

        Raises ``UndeclaredCurrentLawReadError`` naming ``call`` otherwise.
        """
        variable = self._current_law_system().get_variable(
            variable_name, check_existence=True
        )
        if not variable.current_law_read:
            msg = (
                f'The variable "{variable_name}" does not declare '
                "current_law_read = True, so formulas may not read its "
                f"current-law value with {call}(). Declare it on the variable."
            )
            raise UndeclaredCurrentLawReadError(msg)
        return variable

    def _seed_current_law_copy(self, copy: Simulation) -> None:
        """Store the supplied values in a current-law copy just built.

        Each is stored as a calculated value (as a formula's result is), so it
        is never an input, and uprating and carry-over never start from it.
        """
        supplied = self._supplied_current_law
        if supplied is None:
            return
        variables = copy.tax_benefit_system.variables
        seeds = [
            (variables[variable_name], key, array)
            for (variable_name, key), array in supplied.arrays.items()
            if variable_name in variables
        ]
        if any(
            len(array) != copy.populations[variable.entity.key].count
            for variable, key, array in seeds
        ):
            # The population changed some way that did not drop them.
            self._drop_supplied_current_law(
                "the simulation's population no longer matches them"
            )
            return
        for variable, key, array in seeds:
            variable_name = variable.name
            # A copy of the array: the copy is writable until a declared call
            # makes it read-only (see ``baseline``), and its values with it.
            copy.get_holder(variable_name).put_in_cache(
                array.copy(), key.to_period(), copy.branch_name, derived=True
            )

    @property
    def baseline(self) -> Simulation | None:
        """Deprecated alias: use the declared current-law calls instead.

        The current-law copy for a simulation that compares with current law
        (see :meth:`current_law_simulation`), otherwise ``None``. Reading it
        builds the copy if there is none, and does not make it read-only, so
        code that sets inputs on the baseline keeps working; the first
        declared call makes it read-only. Assigning a simulation makes it the
        copy, kept as it is given, and the simulation then compares with
        current law; assigning ``None`` stops the comparison. Assigning it on
        a read-only simulation raises ``ReadOnlySimulationError``. Each read is
        reported to the tracer as a ``baseline`` call. Formulas should use
        ``Population.current_law``, ``compares_with_current_law``,
        ``current_law_system`` and ``current_law_simulation``; the alias is
        due to be removed once country packages read current law only through
        them.
        """
        self._report_current_law_call("baseline")
        source = self._current_law_source()
        if not source.compares:
            return None
        try:
            return source.get(make_read_only=False)
        except AttributeError as error:
            # Raised from a property, it would make ``getattr(simulation,
            # "baseline", None)`` return ``None`` as if there were no copy.
            msg = f"Building the current-law copy of this simulation failed: {error}"
            raise RuntimeError(msg) from error

    @baseline.setter
    def baseline(self, simulation: Simulation | None) -> None:
        # It would change the values a read-only simulation's formulas read.
        refuse_on_read_only(self, "Assigning baseline")
        # A simulation saved by an earlier core keeps ``baseline`` in its
        # instance dictionary, which clones and pickles would still carry.
        self.__dict__.pop("baseline", None)
        self.__dict__["_current_law"] = _CurrentLawSource(
            cast("Simulation", self),
            compares=simulation is not None,
            simulation=simulation,
            assigned=simulation is not None,
        )

    def _make_current_law_branch(self, system: TaxBenefitSystem) -> Simulation:
        """Return a new branch named ``baseline`` that calculates under ``system``.

        Registered in ``branches`` under the name, also on a read-only
        simulation, whose other branches are not (see :meth:`make_read_only`):
        the current-law copy is part of the simulation. Traced in this
        simulation, with holders bound to ``system``, its own list of input
        variables, and no comparison with current law of its own.
        """
        current_law = self._current_law_source()
        # A new branch, not the copy the record may hold (see ``get_branch``).
        building = current_law.building
        current_law.building = True
        try:
            branch = self.get_branch("baseline")
        finally:
            current_law.building = building
        if self.read_only:
            self.branches["baseline"] = branch
        branch.__dict__["_current_law"] = _CurrentLawSource(branch, compares=False)
        # The copy is current law: values supplied for its reads are not its.
        branch.__dict__["_supplied_current_law"] = None
        branch.trace = self.trace
        branch.tracer = self.tracer
        branch.tax_benefit_system = system
        # The branch was built under this simulation's (reform) system: its
        # populations looked variables up there, and its holders kept the
        # reform's variables, so a variable the reform neutralized read as
        # the default in the branch too.
        branch._bind_to_tax_benefit_system()
        # The branch shares this simulation's list of input variables, and
        # the binding keeps a list it drops nothing from. The branch runs
        # under another system, so it keeps its own list.
        branch.input_variables = list(branch.input_variables)
        return branch
