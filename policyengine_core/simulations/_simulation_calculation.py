"""The part of ``Simulation`` with the calculation methods other code calls."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from policyengine_core import periods
from policyengine_core._calculation_counts import COMPUTED_VALUES
from policyengine_core.data_storage.non_writable import make_non_writable
from policyengine_core.enums import EnumArray
from policyengine_core.errors import ReadOnlySimulationError
from policyengine_core.parameters.parameter_node import change_counting_nodes
from policyengine_core.periods import Period
from policyengine_core.simulations._frames import (
    _RERUNS_AFTER_INPUT_CHANGE,
    _branch_registrations,
    _calculation_frames,
    _dependency_recordings_open,
    _frame_for,
    _hand_to_waiting_ancestors,
    _note_unrecorded_simulation,
)
from policyengine_core.simulations._root_entities import _root_entity_keys
from policyengine_core.simulations._simulation_cached_calculation import (
    _CachedCalculation,
    _converts_period,
)
from policyengine_core.simulations.simulation_macro_cache import (
    SimulationMacroCache,
)
from policyengine_core.variables import QuantityType, Variable

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.periods import Instant
    from policyengine_core.simulations.simulation import Simulation


class _Calculation(_CachedCalculation):
    """Calculate, add, divide, map or tabulate variables; make simulations read-only."""

    def make_read_only(self) -> None:
        """Make this simulation refuse changes to its inputs, values and system.

        It refuses every change to its inputs, stored values and tax-benefit
        system. It still calculates a value it does not hold yet, and keeps
        it. From here on:

        - ``set_input`` and ``delete_arrays`` (on the simulation or one of its
          holders), ``drop_computed_arrays``, ``invalidate_cache_entry``,
          ``apply_reform``, ``subsample``, ``build_from_dataset``,
          ``build_from_populations`` and assigning or deleting
          ``tax_benefit_system`` raise ``ReadOnlySimulationError`` and change
          nothing. As a registered branch, it keeps what it holds when its
          parent applies a reform; its own branches are cleared as usual.
        - Every array it stores is non-writable: those it holds now, those it
          calculates, and those its disk storage reads back. Writing into one
          in place, as a formula that modifies an array it read would, raises
          numpy's ``ValueError``. The flag is set on the array object itself,
          so it holds for anything else holding the same object: an array
          given to ``set_input`` that was stored as it was given, or another
          simulation's array that a formula returned as it was. An array it
          still shares with the simulation it was branched from is copied
          first.
        - Its parameter tree's change counts are recorded, on the nodes
          that count the tree's changes (see ``change_counting_nodes``:
          normally the tree's top node, or the original a shallow copy of it
          shares children with). Its next calculation, including one answered
          from what it holds, raises ``ReadOnlySimulationError`` once a count
          has moved (an update anywhere in the tree, made through any
          simulation or system that shares it) or its system has another
          tree. A clone of part of the tree is a tree of its own.
        - ``get_branch`` with a name it has not registered returns a new
          branch every time and keeps it out of ``branches``, so nothing done
          through the branch stays in this simulation. The branch is part of
          the simulation, reads its values, and is not read-only: it takes
          inputs and keeps branches of its own. A second ``get_branch`` with
          the same name, including one made when core runs a calculation
          again after an input change, gets another new branch, without what
          was set on the first.

        Calling it again changes nothing, and keeps the first record of the
        parameters. Nothing else is made read-only: not a clone, and not a
        branch registered before this call (a reform simulation's current-law
        copy built before it, or one a formula made in an earlier
        calculation), which ``get_branch`` still returns as it is. A
        current-law copy built after this call is registered as
        ``baseline``, unlike the other branches it makes (see
        :meth:`current_law_simulation`). Assigning ``baseline`` raises
        ``ReadOnlySimulationError``. A pickled or deep-copied
        read-only simulation stays read-only, but a value it keeps only in its
        fast cache (a variable its memory configuration does not store)
        comes back writable.

        Not detected:

        - formula changes made in place on its tax-benefit system object
          (``neutralize_variable``, ``update_variable``, ``add_variable``), by
          a branch that shares the system (``get_branch`` without
          ``clone_system``) or anything else holding it;
        - parameter edits that record no change: assigning a
          ``ParameterAtInstant``'s value, or changing ``values_list`` or
          ``children`` in place, outside ``TaxBenefitSystem.modify_parameters``;
        - writes made through a holder's low-level ``_set`` or
          ``put_in_cache``, or straight into its storage, which still store
          (non-writable) values, replacing what is stored;
        - the populations' structure arrays (IDs, memberships and roles),
          which stay writable: clones and branches share them;
        - writes through a view of a stored array taken before this call, or
          into an array object a formula returned as a view of another
          simulation's writable array.
        """
        if self.read_only:
            return
        parameters = self.tax_benefit_system.parameters
        self._read_only_parameters = (
            getattr(parameters, "children", None),
            tuple(
                (counting_node, getattr(counting_node, "_change_count", 0))
                for counting_node in change_counting_nodes(parameters)
            ),
        )
        self._read_only = True
        for population in getattr(self, "populations", {}).values():
            for holder in population._holders.values():
                holder._make_read_only()
        for array in (getattr(self, "_fast_cache", None) or {}).values():
            make_non_writable(array)

    def _refuse_if_parameters_changed(self) -> None:
        """Raise ``ReadOnlySimulationError`` if the recorded parameters changed.

        The parameters are those a read-only simulation recorded (see
        :meth:`make_read_only`). The tree is the same while its top node holds
        the same ``children`` mapping: a shallow copy of the top node
        (policyengine-us makes one for each traced simulation) holds the
        original's, while a clone or another tree holds its own.
        """
        recorded_children, recorded_change_counts = self._read_only_parameters
        parameters = self.tax_benefit_system.parameters
        if getattr(parameters, "children", None) is not recorded_children:
            msg = (
                "The tax-benefit system of this read-only simulation has a "
                "different parameter tree from the one it had when "
                "make_read_only() was called, so the values it holds may no "
                "longer match its parameters."
            )
            raise ReadOnlySimulationError(msg)
        for counting_node, recorded_change_count in recorded_change_counts:
            if getattr(counting_node, "_change_count", 0) != recorded_change_count:
                msg = (
                    "A parameter of this read-only simulation changed after "
                    "make_read_only() was called, so the values it holds may "
                    "no longer match its parameters."
                )
                raise ReadOnlySimulationError(msg)

    # ----- Calculation methods ----- #

    def calculate(
        self,
        variable_name: str,
        period: Period | Instant | str | int = None,
        map_to: str | None = None,
        decode_enums: bool = False,
    ) -> ArrayLike:
        """Calculate ``variable_name`` for ``period``.

        Args:
            variable_name (str): The name of the variable to calculate.
            period (Period): The period to calculate the variable for.
            map_to (str): The name of the variable to map the result to. If None, the
                result is returned as is.
            decode_enums (bool): If True, the result is decoded from an array of
                integers to an array of strings.

        Returns:
            ArrayLike: The calculated variable.

        """
        if self.read_only:
            self._refuse_if_parameters_changed()

        if period is not None and not isinstance(period, Period):
            period = periods.period(period)
        elif period is None and self.default_calculation_period is not None:
            period = periods.period(self.default_calculation_period)

        # ``getattr``: country packages' tests run this body on stand-ins
        # that do not inherit ``Simulation``'s class attributes.
        counts = getattr(self, "_calculation_counts", None)
        traced = getattr(self, "trace", False)
        # Fast path: skip tracer, random seed and all _calculate() machinery for
        # already-computed values. map_to and decode_enums are NOT cached here —
        # they are post-processing steps that vary per call site.
        if map_to is None and not decode_enums and not traced:
            _fast_key = (variable_name, period)
            _fast_cache = getattr(self, "_fast_cache", None)
            if _fast_cache is not None:
                _cached = _fast_cache.get(_fast_key)
                if counts is not None:
                    counts._count_cache(self, COMPUTED_VALUES, hit=_cached is not None)
                if _cached is not None:
                    if _dependency_recordings_open():
                        # Served without calculating: still a use of this
                        # simulation by the formula running, if it records.
                        _note_unrecorded_simulation(self)
                    self._share_store_history_with_caller()
                    frames = _calculation_frames.get()
                    if not frames:
                        _hand_to_waiting_ancestors(self, self._input_epoch, ())
                    elif frames[-1].simulation is not self:
                        frames[-1].reads.setdefault(self, self._input_epoch)
                        frames[-1].registrations.update(_branch_registrations(self))
                    return _cached

        # A recorded simulation is always traced (see ``record_dependencies``).
        recorder = getattr(self, "_dependency_recorder", None) if traced else None
        if _dependency_recordings_open():
            _note_unrecorded_simulation(cast("Simulation", self))

        self.tracer.record_calculation_start(variable_name, period, self.branch_name)

        # No per-variable RNG seeding: formulas may not use randomness at all
        # (enforced statically at variable registration by
        # check_formula_determinism), so there is nothing to make reproducible
        # here.

        # Formulas running in this simulation may hold values they read in
        # local variables; a drop meanwhile must not forget what they came
        # from (see ``_drop_computed``).
        # Only the outermost calculation in this simulation runs again after
        # an input change here: running it again runs the inner ones too.
        outermost = not self._calculations_in_flight
        self._calculations_in_flight += 1
        frame = _frame_for(cast("Simulation", self), outermost)
        if frame is not None:
            frame.__enter__()
        counted = None
        recording = None
        try:
            if recorder is not None:
                recording = recorder._open(self, variable_name, period)
            if counts is not None:
                counted = counts._start_calculation(self)
            result = self._calculate(variable_name, period)
            previous_transition = None
            for _ in range(_RERUNS_AFTER_INPUT_CHANGE if outermost else 0):
                if not frame.is_stale():
                    break
                transition = frame.transition_signature(result)
                if transition is not None and transition == previous_transition:
                    frame.settle_reads()
                    if (variable_name, period) in frame.uncached_fallbacks:
                        break
                    # This run repeated the complete input transition and its
                    # result. Preserve holder input/blacklist rules and the
                    # existing fast-cache guard when keeping the fixed point.
                    keep_state = self._calculation_start()
                    holder = self.get_holder(variable_name)
                    result = self._cache_result(holder, result, period, keep_state)
                    if self._may_keep(keep_state):
                        if hasattr(self, "_fast_cache"):
                            self._fast_cache[(variable_name, period)] = result
                        if (
                            not _converts_period(holder.variable, period)
                            and self.check_macro_cache(variable_name, str(period))
                            and self._may_write_macro(variable_name)
                        ):
                            macro = SimulationMacroCache(self.tax_benefit_system)
                            macro.set_cache_path(
                                self.dataset.file_path.parent,
                                self.dataset.name,
                                variable_name,
                                str(period),
                                self.branch_name,
                            )
                            macro.set_cache_value(macro.get_cache_path(), result)
                    break
                previous_transition = transition
                # An input set while it ran (by a formula, say), here or in a
                # simulation it read from, dropped values, so the result was
                # not kept (``_cache_result``). Calculate it again from the new
                # inputs, until a run changes none, and keep that result, as a
                # simulation given those inputs first would.
                frame.restart()
                result = self._calculate(variable_name, period)
            # Satisfies ``requires_computation_after`` from now on, even if a
            # branch input later drops the values.
            requested = self._requested_variables
            if requested is None:
                requested = self._get_requested_variables()
            requested.add(variable_name)
            if isinstance(result, EnumArray) and decode_enums:
                result = result.decode_to_str()
            self.tracer.record_calculation_result(result)
            if map_to is not None:
                source_entity = self.tax_benefit_system.get_variable(
                    variable_name
                ).entity.key
                result = self.map_result(result, source_entity, map_to)
            return result
        finally:
            try:
                # Also when the calculation fails: whether it fails can depend
                # on what it read, and a calling formula may catch the error.
                self._share_store_history_with_caller()
            finally:
                try:
                    self._calculations_in_flight -= 1
                    if frame is not None:
                        frame.__exit__(None, None, None)
                    if recording is not None:
                        recorder._close(recording)
                    self.tracer.record_calculation_end()
                    self.purge_cache_of_invalid_values()
                finally:
                    # Last, so an error here skips none of the cleanup above.
                    if counted is not None:
                        counts._end_calculation(counted, variable_name, period)

    def map_result(
        self,
        values: ArrayLike,
        source_entity: str,
        target_entity: str,
        how: str | None = None,
    ):
        """Map values from one entity to another.

        Args:
            values (np.array): The values in their original position.
            source_entity (str): The source entity key.
            target_entity (str): The target entity key.
            how (str, optional): A function to use when mapping. Defaults to None.
                From persons to a group: ``"sum"`` (used when ``how`` is
                ``None``), ``"any"``, ``"min"``, ``"max"``, ``"all"`` or
                ``"value_from_first_person"``. From a group to persons:
                ``None`` gives each person their group's value, ``"mean"``
                divides it equally among the group's persons, and any other
                value makes the method return ``None``. Between two group
                entities, ``how`` is ignored: each group's value is divided
                equally among its persons, then summed in the target group.
                Between an entity and itself, ``values`` is returned as is.

        Raises:
            ValueError: If ``how`` is not one of the functions above, only when
                mapping from persons to a group. No other mapping checks ``how``.

        Returns:
            np.array: The mapped values.

        """
        roots = _root_entity_keys(self.tax_benefit_system)
        if source_entity != target_entity and (
            source_entity in roots or target_entity in roots
        ):
            root = source_entity if source_entity in roots else target_entity
            message = (
                f"Cannot map values from {source_entity} to {target_entity}: "
                f"a {root} has no members, so its values map to no other "
                "entity, and no other entity's values map to it."
            )
            raise ValueError(message)
        entity_pop = self.populations[source_entity]
        target_pop = self.populations[target_entity]
        if (
            source_entity == "person"
            and target_entity in self.tax_benefit_system.group_entity_keys
        ):
            if how and how not in (
                "sum",
                "any",
                "min",
                "max",
                "all",
                "value_from_first_person",
            ):
                msg = "Not a valid function."
                raise ValueError(msg)
            return target_pop.__getattribute__(how or "sum")(values)
        if (
            source_entity in self.tax_benefit_system.group_entity_keys
            and target_entity == "person"
        ):
            if not how:
                return entity_pop.project(values)
            if how == "mean":
                return entity_pop.project(values / entity_pop.nb_persons())
        elif source_entity == target_entity:
            return values
        else:
            return self.map_result(
                self.map_result(
                    values,
                    source_entity,
                    self.tax_benefit_system.person_entity.key,
                    how="mean",
                ),
                "person",
                target_entity,
                how="sum",
            )
        return None

    def calculate_dataframe(
        self,
        variable_names: list[str],
        period: Period = None,
        map_to: str | None = None,
    ) -> pd.DataFrame:
        """Calculate ``variable_names`` for ``period``.

        Args:
            variable_names (List[str]): A list of variable names to calculate.
            period (Period): The period to calculate for.
            map_to (str): The key of the entity to map every variable to. If
                None, every variable is mapped to the first variable's entity.

        Returns:
            pd.DataFrame: A dataframe containing the calculated variables.

        """
        if period is not None and not isinstance(period, Period):
            period = periods.period(period)
        elif period is None and self.default_calculation_period is not None:
            period = periods.period(self.default_calculation_period)

        # Check each variable exists
        for variable_name in variable_names:
            if variable_name not in self.tax_benefit_system.variables:
                msg = f"Variable {variable_name} does not exist."
                raise ValueError(msg)
        df = pd.DataFrame()
        entities = [
            self.tax_benefit_system.get_variable(variable_name).entity.key
            for variable_name in variable_names
        ]
        # Check that all variables are from the same entity. If not, map values to the
        # entity of the first variable.
        entity = map_to or entities[0]
        if not all(entity == e for e in entities):
            map_to = entity
        for variable_name in variable_names:
            df[variable_name] = self.calculate(variable_name, period, map_to)
        return df

    def calculate_add(
        self,
        variable_name: str,
        period: Period | Instant | str | int = None,
        decode_enums: bool = False,
    ) -> ArrayLike:
        """Calculate ``variable_name`` over ``period`` as a sum over sub-periods.

        ``period`` is split into periods of the variable's definition period,
        the variable is calculated for each, and the values are added; a
        float32 sum is added up in float64 and returned as float32. The sum is
        cached at ``period`` only where a plain ``calculate`` there would
        return it (see ``_cache_option_result``). ``decode_enums`` is accepted
        and not used here.

        Raise ``ValueError`` if ``period``'s unit is shorter than the variable's
        definition period, whatever its length (a yearly variable over 24
        months raises), or if the variable isn't defined by day, month or year.
        """
        recorder = getattr(self, "_dependency_recorder", None)
        recording_frame = (
            recorder._open(
                self, variable_name, period, own_key=False, abolition_switch=False
            )
            if recorder is not None
            else None
        )
        try:
            variable = self.tax_benefit_system.get_variable(
                variable_name, check_existence=True
            )

            if period is not None and not isinstance(period, Period):
                period = periods.period(period)

            # Check that the requested period matches definition_period
            if periods.unit_weight(variable.definition_period) > periods.unit_weight(
                period.unit
            ):
                msg = (
                    f"Unable to compute variable '{variable.name}' for "
                    f"period {period}: '{variable.name}' can only be "
                    f"computed for {variable.definition_period}-long "
                    "periods. You can use the DIVIDE option to get an "
                    f"estimate of {variable.name} by dividing the yearly "
                    "value by 12, or change the requested period to "
                    "'period.this_year'."
                )
                raise ValueError(msg)

            if variable.definition_period not in [
                periods.DAY,
                periods.MONTH,
                periods.YEAR,
            ]:
                msg = (
                    f"Unable to sum constant variable '{variable.name}' "
                    f"over period {period}: only variables defined daily, "
                    "monthly, or yearly can be summed over time."
                )
                raise ValueError(msg)

            sub_periods = list(period.get_subperiods(variable.definition_period))

            def total() -> ArrayLike:
                running: np.ndarray | int = 0
                widen = variable.dtype == np.float32
                uncached = False
                for sub_period in sub_periods:
                    term = self.calculate(variable_name, sub_period)
                    widen &= (
                        type(term) is np.ndarray or isinstance(term, np.ma.MaskedArray)
                    ) and term.dtype == np.float32
                    # Promote float32 from the first addition without changing
                    # the input array or losing a mask on a later term.
                    start = (
                        np.float64(0) if widen and isinstance(running, int) else running
                    )
                    running = start + np.asanyarray(term)
                    # Preserve each returned term's status: a later term can
                    # recalculate an earlier period without changing this sum.
                    uncached |= self._fallback_is_uncached(variable_name, sub_period)
                self._set_fallback_cache_status(
                    variable_name, period, uncached=uncached
                )
                return (
                    running.astype(variable.dtype)
                    if widen and isinstance(running, np.ndarray)
                    else running
                )

            # As in ``calculate``: only an outermost sum runs again, and while it
            # sums it is in flight, so its terms do not run again on their own
            # (and a drop meanwhile keeps the records of what they read).
            outermost = not self._calculations_in_flight
            self._calculations_in_flight += 1
            frame = _frame_for(cast("Simulation", self), outermost)
            try:
                with frame if frame is not None else nullcontext():
                    input_state = self._calculation_start()
                    started_at = input_state[2]
                    result = total()
                    previous_transition = None
                    for _ in range(_RERUNS_AFTER_INPUT_CHANGE if outermost else 0):
                        if not frame.is_stale():
                            break
                        transition = frame.transition_signature(result)
                        if transition is not None and transition == previous_transition:
                            frame.settle_reads()
                            break
                        previous_transition = transition
                        # An input changed while summing: earlier terms may be
                        # obsolete (see ``calculate``). Sum again.
                        frame.restart()
                        input_state = self._calculation_start()
                        result = total()
                    return self._cache_option_result(
                        variable, period, result, input_state, started_at=started_at
                    )
            finally:
                self._calculations_in_flight -= 1
        finally:
            if recording_frame is not None and recorder is not None:
                recorder._close(recording_frame)

    def calculate_divide(
        self,
        variable_name: str,
        period: Period | Instant | str | int = None,
        decode_enums: bool = False,
    ) -> ArrayLike:
        """Calculate a yearly ``variable_name`` over a month or a year.

        For a one-month ``period``, return the value for the year that holds
        the month, divided by 12, cached at ``period`` only where a plain
        ``calculate`` there would return it (see ``_cache_option_result``).
        For a one-year ``period``, return the value for that year.
        ``decode_enums`` is accepted and not used here.

        Raise ``ValueError`` if the variable isn't defined by year, or if
        ``period`` isn't a single month or a single year.
        """
        recorder = getattr(self, "_dependency_recorder", None)
        recording_frame = (
            recorder._open(
                self, variable_name, period, own_key=False, abolition_switch=False
            )
            if recorder is not None
            else None
        )
        try:
            variable = self.tax_benefit_system.get_variable(
                variable_name, check_existence=True
            )

            if period is not None and not isinstance(period, Period):
                period = periods.period(period)

            # Check that the requested period matches definition_period
            if variable.definition_period != periods.YEAR:
                msg = (
                    f"Unable to divide the value of '{variable_name}' over "
                    f"time on period {period}: only variables defined "
                    "yearly can be divided over time."
                )
                raise ValueError(msg)

            if period.size != 1:
                msg = (
                    "DIVIDE option can only be used for a one-year or a "
                    "one-month requested period"
                )
                raise ValueError(msg)

            if period.unit == periods.MONTH:
                frame = _frame_for(cast("Simulation", self), outermost=False)
                with frame if frame is not None else nullcontext():
                    input_state = self._calculation_start()
                    computation_period = period.this_year
                    result = (
                        self.calculate(variable_name, period=computation_period) / 12.0
                    )
                    self._set_fallback_cache_status(
                        variable_name,
                        period,
                        uncached=self._fallback_is_uncached(
                            variable_name, computation_period
                        ),
                    )
                    return self._cache_option_result(
                        variable, period, result, input_state
                    )
            elif period.unit == periods.YEAR:
                return self.calculate(variable_name, period)

            msg = (
                f"Unable to divide the value of '{variable_name}' to match "
                f"period {period}."
            )
            raise ValueError(msg)
        finally:
            if recording_frame is not None and recorder is not None:
                recorder._close(recording_frame)

    def _cache_option_result(
        self,
        variable: Variable,
        period: Period,
        result: ArrayLike,
        input_state: tuple[int, int, int],
        *,
        started_at: int | None = None,
    ) -> ArrayLike:
        """Cache an ADD or DIVIDE result at ``period`` if a plain read would return it.

        A value cached at ``period`` is what every later ``calculate`` of the
        variable at ``period`` returns. ``_calculate`` computes a FLOW
        variable over a period of another unit with these same options (a
        monthly variable over a year with ``calculate_add``, a yearly one over
        a month with ``calculate_divide``), so their result is the plain value
        there and is cached. Anywhere else it is not:

        - A STOCK variable's plain value over a year is its last month's, and
          over a month the year's, not the sum or the twelfth.
        - Over several periods of the variable's own unit, a plain read
          raises instead.
        - A day variable's plain read over a month or a year does not sum.
        - Over a single period of its own unit, the sum is the value
          ``calculate`` has already stored.

        Caching there would make a later plain read depend on whether the
        option ran first. Nor is an option result cached when storing it would
        change it (the twelfth of an integer or a count of true months is
        stored as the variable's own type, so a later read would return the
        truncated value where the first returned the exact one).

        The result is cached as derived, so auto-carry-over and uprating
        never take it for an input, and ``put_in_cache`` keeps an input a
        plain read finds at ``period`` (in this branch, an ancestor or
        ``default``) instead of storing it. It does replace a value
        calculated there before, which may predate a change to the inputs.
        Whether the value read is an input comes from the storage's mark for
        the first visible value, which every write sets. The simulation's
        supplied-input record follows inputs across storage tiers for replay
        and export; it can name a disk input hidden by a derived memory value,
        and raw holder inputs need not be registered there. Accepted cache
        writes never register the aggregate as a supplied input.

        ``started_at`` preserves the full sum's input window across retries;
        ``input_state`` controls cache eligibility for the final attempt.
        """
        holder = self.get_holder(variable.name)
        # Resolve formula-time inputs before any cache rejection: returning
        # an uncached fallback (or a result of another dtype) must not hide
        # an input supplied for the requested period during conversion.
        stored_input = self._input_set_meanwhile(
            holder, period, input_state[2] if started_at is None else started_at
        )
        if stored_input is not None:
            self._set_fallback_cache_status(variable.name, period, uncached=False)
            return stored_input
        if variable.quantity_type == QuantityType.STOCK or self._fallback_is_uncached(
            variable.name, period
        ):
            return result
        if (
            not _converts_period(variable, period)
            or np.asarray(result).dtype != variable.dtype
        ):
            return result
        return self._cache_result(holder, result, period, input_state)

    def calculate_output(self, variable_name: str, period: Period = None) -> ArrayLike:
        """Calculate a variable's value with its ``calculate_output`` attribute."""
        variable = self.tax_benefit_system.get_variable(
            variable_name, check_existence=True
        )

        if variable.calculate_output is None:
            return self.calculate(variable_name, period)

        return variable.calculate_output(self, variable_name, period)
