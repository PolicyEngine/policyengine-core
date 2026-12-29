"""The part of ``Simulation`` that reads, sets and deletes stored values."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from policyengine_core import periods
from policyengine_core.data_storage._memory_usage import (
    _add_fast_cache_bytes,
    _ByteCounter,
    _fast_cache_arrays,
)
from policyengine_core.data_storage.store_history import StoreHistory
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders import partial_inputs
from policyengine_core.periods import Period
from policyengine_core.simulations._frames import (
    _calculation_frames,
    _formula_simulation,
    _taint_waiting_frames,
)
from policyengine_core.simulations._simulation_state import _SimulationState

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.entities.entity import Entity
    from policyengine_core.holders.holder import Holder
    from policyengine_core.populations import Population
    from policyengine_core.simulations.simulation import Simulation


class _StoredValues(_SimulationState):
    """Read, set and delete stored values, and describe the entities."""

    def invalidate_cache_entry(self, variable: str, period: Period) -> None:
        """Mark ``variable`` at ``period`` for deletion from the ``default`` branch.

        The value is deleted once the running calculation ends (see
        :meth:`purge_cache_of_invalid_values`, which keeps a value stored in
        another branch).

        Raises ``ReadOnlySimulationError`` on a read-only simulation (see
        :meth:`make_read_only`). Core's own handling of a spiral, which is
        part of a calculation, still invalidates values there.
        """
        refuse_on_read_only(self, "invalidate_cache_entry")
        self._invalidate_cache_entry(variable, period)

    def _invalidate_cache_entry(self, variable: str, period: Period) -> None:
        invalidated_caches = getattr(self, "invalidated_caches", None)
        if invalidated_caches is None:
            self.invalidated_caches = {(variable, period)}
            return
        invalidated_caches.add((variable, period))

    def invalidate_spiral_variables(self, variable: str) -> None:
        """Mark the values calculated in a spiral of ``variable`` for deletion.

        Each calculation on the tracer's stack, from the most recent back, is
        marked to be deleted once the running calculation ends (see
        :meth:`invalidate_cache_entry`), until ``variable`` has been met more
        than ``max_spiral_loops`` times. The values stay usable until then.
        """
        # Visit the stack, from the bottom (most recent) up; we know that we'll find
        # the variable implicated in the spiral (max_spiral_loops+1) times; we keep the
        # intermediate values computed (to avoid impacting performance) but we mark them
        # for deletion from the cache once the calculation ends.
        count = 0
        for frame in reversed(self.tracer.stack):
            self._invalidate_cache_entry(frame["name"], frame["period"])
            if frame["name"] == variable:
                count += 1
                if count > self.max_spiral_loops:
                    break

    # ----- Methods to access stored values ----- #

    def get_array(self, variable_name: str, period: Period) -> ArrayLike:
        """Return the value of ``variable_name`` for ``period`` if it is in the cache.

        It is there if it has been set as an input or previously calculated.

        Unlike :meth:`.calculate`, this method *does not* trigger calculations and *does
        not* use any formula.

        Raises ``PartialInputError`` if only some records supplied the value
        and it has not been calculated (see ``Holder.get_array``).
        """
        if period is not None and not isinstance(period, Period):
            period = periods.period(period)
        return self.get_holder(variable_name).get_array(period, self.branch_name)

    def get_holder(self, variable_name: str) -> Holder:
        """Get the :obj:`.Holder` of the variable ``variable_name``."""
        return self.get_variable_population(variable_name).get_holder(variable_name)

    def get_memory_usage(self, variables: list[str] | None = None) -> dict:
        """Get data about the memory the simulation and its branches keep in use.

        Each block of memory is counted once, in the ``total_nb_bytes`` of the
        first holder whose values refer to it, in this order: this
        simulation's holders (population by population, each in the order its
        holders were made), then its fast cache, then each branch in
        ``branches``, the same way, branches of a branch after it. Each later
        holder reports the block in ``shared_nb_bytes``. So an array a branch
        shares with this simulation is counted here, and a branch's
        ``total_nb_bytes`` is the memory it adds. Memory that only the fast
        cache holds for a variable is added to that holder's
        ``total_nb_bytes`` and ``fast_cache_nb_bytes`` (see
        :meth:`Holder.get_memory_usage`). Values held only on disk are not
        counted.

        Returns ``total_nb_bytes``, the memory the values stored in this
        simulation's and its branches' holders and fast caches keep in use;
        ``by_variable``, each holder's figures; and ``by_branch``, each
        branch's own result, by branch name. The current-law copy core builds
        is the branch ``baseline``. A simulation assigned to ``baseline`` is
        counted only if it is also registered in ``branches``. A simulation
        registered under several names is reported under the first. Not
        counted: values held only on disk, the populations' own arrays (IDs,
        memberships and roles), current-law values supplied with
        :meth:`supply_current_law_values`, and the arrays a tracer keeps.

        With ``variables``, only those holders are reported, here and in
        every branch, and ``total_nb_bytes`` is the sum of theirs. Each
        holder's figures are the ones reported without ``variables``.
        """
        return self._memory_usage(_ByteCounter(), variables, set())

    def _memory_usage(
        self,
        counter: _ByteCounter,
        variables: list[str] | None,
        reported: set[int],
    ) -> dict:
        """Return what :meth:`get_memory_usage` returns, counting with ``counter``.

        ``reported`` holds the ``id`` of each simulation reported so far in the
        call.
        """
        reported.add(id(self))
        by_variable = {}
        for population in self.populations.values():
            by_variable.update(population._memory_usage(counter))
        # Fast-cache arrays of a variable with no holder here (left from
        # before the populations were replaced through
        # ``build_from_populations``, for example) are counted in the total
        # alone.
        unheld_nb_bytes = 0
        for variable_name, arrays in _fast_cache_arrays(self).items():
            usage = by_variable.get(variable_name)
            if usage is None:
                unheld_nb_bytes += counter.count_new(arrays)
            else:
                _add_fast_cache_bytes(usage, counter, arrays)
        by_branch = {}
        for branch_name, branch in self.branches.items():
            if id(branch) not in reported:
                by_branch[branch_name] = branch._memory_usage(
                    counter, variables, reported
                )
        if variables is not None:
            by_variable = {
                variable_name: usage
                for variable_name, usage in by_variable.items()
                if variable_name in variables
            }
            unheld_nb_bytes = 0
        total_nb_bytes = (
            sum(usage["total_nb_bytes"] for usage in by_variable.values())
            + sum(usage["total_nb_bytes"] for usage in by_branch.values())
            + unheld_nb_bytes
        )
        return {
            "total_nb_bytes": total_nb_bytes,
            "by_variable": by_variable,
            "by_branch": by_branch,
        }

    # ----- Misc ----- #

    def delete_arrays(self, variable: str, period: Period = None) -> None:
        """Delete a variable's values visible to this simulation branch.

        The calling branch, each ancestor branch, and the default branch are
        purged from this simulation's private holder storage. Other branch
        names and the parent simulation's holder storage remain unchanged.
        Deleted inputs stop counting as inputs: a value calculated later for
        the same period is a formula result, which ``apply_reform`` discards
        and ``to_input_dataframe`` does not export.

        :param variable: the variable whose cached values should be deleted
        :param period: the period to delete, or all periods when omitted

        Example:
        >>> from policyengine_core.country_template import CountryTaxBenefitSystem
        >>> from policyengine_core.simulations import Simulation
        >>> simulation = Simulation(
        ...     CountryTaxBenefitSystem(), situation={'persons': {'Ari': {}, 'Bo': {}}}
        ... )
        >>> simulation.set_input('age', '2018-04', [12, 14])
        >>> simulation.set_input('age', '2018-05', [13, 14])
        >>> simulation.get_array('age', '2018-05')
        array([13, 14], dtype=int32)
        >>> simulation.delete_arrays('age', '2018-05')
        >>> simulation.get_array('age', '2018-04')
        array([12, 14], dtype=int32)
        >>> simulation.get_array('age', '2018-05') is None
        True
        >>> simulation.set_input('age', '2018-05', [13, 14])
        >>> simulation.delete_arrays('age')
        >>> simulation.get_array('age', '2018-04') is None
        True
        >>> simulation.get_array('age', '2018-05') is None
        True

        Raises ``ReadOnlySimulationError`` on a read-only simulation (see
        :meth:`make_read_only`).

        """
        refuse_on_read_only(self, "delete_arrays")
        holder = self.get_holder(variable)
        for branch_name in self._get_visible_branch_names():
            holder.delete_arrays(period, branch_name)
        _fast_cache = getattr(self, "_fast_cache", None)
        if period is None:
            if _fast_cache is not None:
                self._fast_cache = {
                    k: v for k, v in _fast_cache.items() if k[0] != variable
                }
        else:
            if not isinstance(period, Period):
                period = periods.period(period)
            if _fast_cache is not None:
                _fast_cache.pop((variable, period), None)

    def drop_computed_arrays(self) -> int:
        """Delete every value this simulation holds except inputs.

        Inputs are the values stored through ``set_input``: the dataset or
        situation the simulation was built from, inputs set on it and, for a
        branch, inputs set on the simulations it was created from before it
        was created. Values a custom ``set_input`` handler calculates are not
        inputs. Every other value is calculated again when next requested,
        and the simulation stops reading macro-cache files.

        Use this on a branch whose tax-benefit system or parameters differ
        from its parent's, whose values the branch would otherwise inherit;
        ``set_input`` on a branch drops what depends on the input by itself.
        Branches already created from this simulation keep their values.

        Raises ``ReadOnlySimulationError`` on a read-only simulation (see
        :meth:`make_read_only`).

        Returns:
            int: The number of arrays deleted.

        """
        refuse_on_read_only(self, "drop_computed_arrays")
        # Recalculate rather than read macro-cache files written before.
        self.macro_cache_read = False
        for frame in _calculation_frames.get():
            frame.untracked_changes = True
        return self._drop_computed()

    def get_known_periods(self, variable: str) -> list[Period]:
        """Get a variable's known periods, the periods where it holds a value.

        Those are the periods of every value stored for it, set as an input or
        calculated, under any branch (see ``Holder.get_known_periods``).

        :param variable: the name of the variable

        Example:
            >>> from policyengine_core.country_template import CountryTaxBenefitSystem
            >>> from policyengine_core.simulations import Simulation
            >>> simulation = Simulation(
            ...     CountryTaxBenefitSystem(),
            ...     situation={'persons': {'Ari': {}, 'Bo': {}}},
            ... )
            >>> simulation.set_input('age', '2018-04', [12, 14])
            >>> simulation.set_input('age', '2018-05', [13, 14])
            >>> simulation.get_known_periods('age')
            [Period(('month', Instant((2018, 4, 1)), 1)),
             Period(('month', Instant((2018, 5, 1)), 1))]

        The periods come in the order their values were first stored, those in
        memory before those on disk.

        """
        return self.get_holder(variable).get_known_periods()

    def set_input(
        self,
        variable_name: str,
        period: Period,
        value: ArrayLike,
        supplied: ArrayLike | None = None,
    ) -> None:
        """Set a variable's value for a given period.

        :param variable_name: the variable to be set
        :param value: the input value for the variable
        :param period: the period for which the value is setted

        Example:
        >>> from policyengine_core.country_template import CountryTaxBenefitSystem
        >>> from policyengine_core.simulations import Simulation
        >>> simulation = Simulation(
        ...     CountryTaxBenefitSystem(), situation={'persons': {'Ari': {}, 'Bo': {}}}
        ... )
        >>> simulation.set_input('age', '2018-04', [12, 14])
        >>> simulation.get_array('age', '2018-04')
        array([12, 14], dtype=int32)

        If a ``set_input`` property has been set for the variable, this method may
        accept inputs for periods not matching the ``definition_period`` of the
        variable. To read more about this, check the `documentation
        <https://openfisca.org/doc/coding-the-legislation/35_periods.html#automatically-process-variable-inputs-defined-for-periods-not-matching-the-definitionperiod>`_.

        On a branch (see :meth:`get_branch`), the input also drops what the branch holds
        that may have been calculated from the value it replaces, so what the branch
        calculates next uses the input, as a simulation given the input before
        calculating anything would. Every value is stored after everything it was
        calculated from, and each simulation records the first stores its values may
        have been calculated from (see
        :mod:`policyengine_core.data_storage.store_history`): its own, its parent's when
        it was created, and those of simulations its formulas calculated in. The branch
        drops each value it holds, other than an input, stored at or after the earliest
        recorded store of ``variable_name`` for a period that shares a day with
        ``period``, or the earliest recorded value of ``variable_name`` uprated or
        carried over from another period (or given the default for want of one), or the
        first value that may depend on anything (restored from a dump, or calculated
        from a macro-cache read). If there is none of these, nothing it holds depends on
        the value and nothing is dropped. That is the case when a formula creates the
        branch while still calculating the variable it overrides, unless another branch
        it created for the same comparison already returned a value calculated from the
        variable; then only what came back from there, and what was calculated after, is
        dropped.

        Once an input is set on it, the branch stops reading macro-cache
        files, which are keyed by branch name and period but not by inputs.
        Each drop counts as an input change of the branch. A calculation
        that may have read a value from before the change, running in the
        branch or in any simulation that got a value from it, is not kept;
        the outermost such calculation in each simulation runs again until it
        reads nothing changed since (at most ten times; after that its result
        is returned but not kept), and an input stored for the very period it
        calculates after it began is its result. Setting an input to the
        value the branch already reads for that period, as an input, drops
        nothing unless it replaces an input that took precedence over an
        ADD or DIVIDE result during conversion.

        What this does not track: a branch given a different tax-benefit
        system or parameters (call :meth:`drop_computed_arrays` on it);
        formulas that write into an array they read instead of returning a
        new one; formulas that test whether a value is stored
        (``get_known_periods``, ``get_array``) or read another simulation's
        storage directly, rather than calculating; a simulation other than
        the formula's own branches calculated from a thread the formula
        starts without copying its context; and branches a formula keeps
        between calls, which hold what their parent held when they were
        created. On any simulation, input helpers remove overlapping
        calculated values of the variable they write. Dependency invalidation
        runs only on branches; branches already created from the branch keep
        their values; and a value another simulation calculated from the
        branch and kept stays when the branch's input changes after that
        calculation ended.

        A partial input gives the value for some records only: ``supplied``
        marks those that give it, and the variable's formula calculates it
        for the others (see ``policyengine_core.holders.partial_inputs``).
        Only a root entity's variable takes one: for people and their groups
        a mask that leaves records out raises. A variable without a formula
        takes the default for them instead, and ``Population.supplied``
        reports which records supplied it. A missing value (``NaN`` or
        ``None``) without a mask raises.

        Boolean inputs accept true, false, 1 and 0 as strings or bytes, ignoring
        case and surrounding whitespace. Other text raises ``ValueError``.
        Raises ``ReadOnlySimulationError`` on a read-only simulation (see
        :meth:`make_read_only`); a branch of it takes inputs.

        """
        refuse_on_read_only(self, "set_input")
        period = periods.period(period)
        variable = self.tax_benefit_system.get_variable(
            variable_name, check_existence=True
        )
        if (variable.end is not None) and (period.start.date > variable.end):
            return
        holder = self.get_holder(variable_name)
        mask = None if supplied is None else np.asarray(supplied, dtype=bool)
        if mask is None or mask.all():
            holder.set_input(period, value, self.branch_name)
        else:
            # The input first, through ``Holder.set_input`` as packages may
            # replace it, then the records that did not supply it. Both are
            # checked before either is stored, so a refused input changes
            # nothing.
            partial_inputs.check_takes_mask(variable)
            holder.check_partial_input(period, value, mask)
            filled = partial_inputs.fill_missing(variable, value, mask)
            partial_inputs.set_supplied(
                holder,
                period,
                (mask, filled),
                lambda when, given: holder.set_input(when, given, self.branch_name),
                self.branch_name,
            )
        if self.start_instant is None or self.start_instant > period.start:
            self.start_instant = period.start
        _fast_cache = getattr(self, "_fast_cache", None)
        if _fast_cache is not None:
            _fast_cache.pop((variable_name, period), None)

    def _get_store_history(self) -> StoreHistory:
        history = self._store_history
        if history is None:
            history = self._store_history = StoreHistory()
        return history

    def forget_store(self, variable_name: str, period: Period, since: int) -> None:
        """Forget the variable's first store for ``period`` if made after ``since``."""
        self._get_store_history().forget_store(variable_name, period, since)

    def _get_requested_variables(self) -> set:
        requested = self._requested_variables
        if requested is None:
            requested = self._requested_variables = set()
        return requested

    def _share_store_history_with_caller(self) -> None:
        """Merge this simulation's store history into that of a formula calling it."""
        caller = _formula_simulation.get()
        if caller is not None:
            if caller is not self:
                caller._get_store_history().merge(self._get_store_history())
            return
        # No formula is visible here: the call comes from code outside any
        # formula, or from a thread a formula started without copying its
        # context. In the second case a formula in one of this simulation's
        # ancestors is waiting for the result, so give it to every ancestor
        # with a calculation running (more records only make drops broader).
        ancestor = getattr(self, "parent_branch", None)
        while ancestor is not None:
            if ancestor._calculations_in_flight:
                ancestor._get_store_history().merge(self._get_store_history())
            ancestor = getattr(ancestor, "parent_branch", None)

    def _drop_values_that_may_depend_on(
        self, variable_name: str, period: Period
    ) -> int:
        """On a branch, drop what may depend on ``variable_name`` at ``period``.

        Called before an input for ``variable_name`` at ``period`` is stored;
        see :meth:`set_input`. Returns the number of arrays dropped.
        """
        if getattr(self, "parent_branch", None) is None:
            return 0
        # (``Holder.set_input`` has already stopped macro-cache reads here.)
        since = self._get_store_history().earliest_dependency(
            variable_name, periods.period(period)
        )
        if self.get_holder(variable_name)._has_unnumbered_values():
            # Written into storage directly, so neither numbered nor recorded:
            # anything may have been calculated from it.
            since = 0
        if since is None:
            return 0
        return self._drop_computed(since)

    def _drop_computed(self, since: int | None = None) -> int:
        """Drop every non-input value numbered ``since`` or later (all, without it)."""
        dropped = 0
        for population in self.populations.values():
            for holder in population._holders.values():
                dropped += holder._drop_computed(since)
        # The fast cache can also hold values a holder does not keep.
        self._fast_cache = {}
        # A calculation that got a value from here before the drop, running
        # here or in another simulation, may hold it or what it calculated
        # from it: none of them keeps its result (``_Frame.is_stale``), and
        # the outermost one in each simulation runs again (``calculate``).
        self._input_epoch = self._input_epoch + 1
        frames = _calculation_frames.get()
        if not frames:
            _taint_waiting_frames(cast("Simulation", self))
        for frame in frames:
            frame.drop_epochs.setdefault(self, set()).add(self._input_epoch)
        if self._calculations_in_flight:
            # A formula running here may still hold values calculated from
            # what the records describe: keep the records.
            return dropped
        # Nothing the simulation still holds was calculated from what the
        # records numbered ``since`` or later describe, except the inputs it
        # keeps, which are recorded again.
        self._get_store_history().prune(since)
        for population in self.populations.values():
            for holder in population._holders.values():
                holder._record_inputs(since)
        return dropped

    def get_variable_population(self, variable_name: str) -> Population:
        """Return the population of the entity that ``variable_name`` belongs to.

        Raise ``VariableNotFoundError`` if the system has no such variable.
        """
        variable = self.tax_benefit_system.get_variable(
            variable_name, check_existence=True
        )
        return self.populations[variable.entity.key]

    def get_population(self, plural: str | None = None) -> Population:
        """Return the population whose entity's plural is ``plural``, or ``None``."""
        return next(
            (
                population
                for population in self.populations.values()
                if population.entity.plural == plural
            ),
            None,
        )

    def get_entity(self, plural: str | None = None) -> Entity:
        """Return the entity whose plural is ``plural``, or ``None``."""
        population = self.get_population(plural)
        return population and population.entity

    def describe_entities(self) -> dict:
        """Return each population's IDs, by its entity's plural."""
        return {
            population.entity.plural: population.ids
            for population in self.populations.values()
        }
