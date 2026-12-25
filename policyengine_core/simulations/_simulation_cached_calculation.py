"""The part of ``Simulation`` that calculates a variable through its caches."""

from __future__ import annotations

import contextlib
import warnings
from typing import TYPE_CHECKING, ClassVar, cast
from weakref import WeakKeyDictionary

import numpy as np

from policyengine_core._calculation_counts import RETRY_RESULTS, STORED_VALUES
from policyengine_core.data.dataset import Dataset
from policyengine_core.data_storage.non_writable import make_non_writable
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.enums import Enum, EnumArray
from policyengine_core.errors import SpiralError, SpiralLimitWarning
from policyengine_core.parameters import get_parameter
from policyengine_core.periods.config import MONTH, YEAR
from policyengine_core.simulations._frames import (
    _calculation_frames,
    _dependency_recordings_open,
    _formula_simulation,
)
from policyengine_core.simulations._input_periods import (
    _latest_input_key,
    _uprating_index_value,
)
from policyengine_core.simulations._simulation_formula_runs import _FormulaRuns
from policyengine_core.simulations.simulation_macro_cache import (
    SimulationMacroCache,
)
from policyengine_core.tracers import FullTracer, TracingParameterNodeAtInstant
from policyengine_core.tracers.dependency_recorder import order_only_check
from policyengine_core.variables import QuantityType, Variable

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.holders.holder import Holder
    from policyengine_core.periods import Period
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem


def _untraced(parameters_at_instant: object) -> object:
    """Return the parameter tree at an instant, without a tracing view around it.

    A country package can trace its own parameter root, so reading it gives a
    tracing view. Core's own checks read the tree through this, so that they
    are not recorded as reads of the variable's formula.
    """
    if isinstance(parameters_at_instant, TracingParameterNodeAtInstant):
        return parameters_at_instant.parameter_node_at_instant
    return parameters_at_instant


def _is_abolished(
    system: TaxBenefitSystem, name: str, requested: Period | None
) -> bool:
    """Check the switch without recording it as a formula parameter."""
    # A system can lack the parameter tree or this variable's switch.
    with contextlib.suppress(Exception):
        # An ETERNITY variable can be requested without a date.
        if requested is None or system.parameters is None:
            return False
        gov = getattr(_untraced(system.parameters(requested.start)), "gov", None)
        if gov is not None and gov.abolitions[name]:
            return True
    return False


def _converts_period(variable: Variable, requested: Period) -> bool:
    """Check whether a plain read converts between months and years."""
    return (variable.definition_period == MONTH and requested.unit == YEAR) or (
        variable.definition_period == YEAR and requested.unit == MONTH
    )


class _CachedCalculation(_FormulaRuns):
    """Calculate a variable for a period, reading and writing the caches."""

    _macro_writes_stopped: ClassVar[bool] = False
    """Whether a calculation in this process has returned a spiral default.

    Results built on it can reach any simulation here, so none writes the
    macro cache again. Copies sent to another process don't carry this.
    """

    # Clones shallow-copy instance attributes. Track each simulation separately
    # without keeping it alive or copying its warnings into a new branch.
    _spiral_warnings: ClassVar[
        WeakKeyDictionary[_CachedCalculation, set[tuple[str, str]]]
    ] = WeakKeyDictionary()

    def _warn_spiral_limit(self, holder: Holder, name: str, period: Period) -> None:
        """Warn once if the default may have displaced an earlier input."""
        warned = self._spiral_warnings.setdefault(self, set())
        key = (self.branch_name, name)
        if key in warned:
            return
        inputs = holder.get_input_periods(self.branch_name)
        latest = max(
            (p for p in inputs if p.start < period.start),
            key=lambda p: p.start,
            default=None,
        )
        if latest is None:
            return
        warned.add(key)
        warnings.warn(
            f"Calculation of {name} stopped at {period} after reaching the "
            f"spiral limit of {self.max_spiral_loops}. The default was used "
            f"before reaching the latest earlier input ({latest}), so the result "
            "may be wrong. Set simulation.max_spiral_loops higher before calculating.",
            SpiralLimitWarning,
            stacklevel=3,
        )

    def _calculate(self, variable_name: str, period: Period = None) -> ArrayLike:
        """Calculate ``variable_name`` for ``period``, with its formula if it has one.

        Args:
            variable_name (str): The name of the variable to calculate.
            period (Period): The period to calculate the variable for.

        Returns:
            ArrayLike: The calculated variable.

        """
        # A wrapper would add a Python frame to every calculation.
        recorder = getattr(self, "_dependency_recorder", None)
        recording_frame = (
            recorder._open(
                self, variable_name, period, own_key=True, abolition_switch=True
            )
            if recorder is not None
            else None
        )
        try:
            if variable_name not in self.tax_benefit_system.variables:
                msg = f"Variable {variable_name} does not exist."
                raise ValueError(msg)
            counts = getattr(self, "_calculation_counts", None)  # see ``calculate``
            input_state = self._calculation_start()
            frames = _calculation_frames.get()
            self._set_fallback_cache_status(variable_name, period, uncached=False)
            # Lets a custom ``set_input`` handler tell whether it calculated.
            self._calculations_started = self._calculations_started + 1
            population = self.get_variable_population(variable_name)
            holder = population.get_holder(variable_name)
            variable = self.tax_benefit_system.get_variable(
                variable_name, check_existence=True
            )

            if variable.is_neutralized:
                return holder.default_array()

            # An exact input belongs to the requested period. A derived sum or
            # share already reflects the switches of its source periods.
            converting = _converts_period(variable, period)
            if not converting and _is_abolished(
                self.tax_benefit_system, variable_name, period
            ):
                return holder.default_array()

            cached_array = holder.get_array(period, self.branch_name)
            if counts is not None:
                counts._count_cache(self, STORED_VALUES, hit=cached_array is not None)
            if cached_array is not None:
                if (
                    converting
                    and not holder.is_derived(period, self.branch_name)
                    and _is_abolished(self.tax_benefit_system, variable_name, period)
                ):
                    return holder.default_array()
                return cached_array

            if frames and frames[-1].simulation is self:
                cached_array = frames[-1].recall(variable_name, period)
                if counts is not None:
                    counts._count_cache(
                        self, RETRY_RESULTS, hit=cached_array is not None
                    )
                if cached_array is not None:
                    return cached_array

            # Only source calculations check prerequisites and use the macro
            # cache. Its key omits the history of the automatic abolition switch.
            if converting:
                if variable.quantity_type == QuantityType.STOCK:
                    source = (
                        period.get_subperiods(MONTH)[-1]
                        if period.unit == YEAR
                        else period.this_year
                    )
                    values = self._calculate(variable_name, source)
                    self._set_fallback_cache_status(
                        variable_name,
                        period,
                        uncached=self._fallback_is_uncached(variable_name, source),
                    )
                elif period.unit == YEAR:
                    values = self.calculate_add(variable_name, period)
                else:
                    values = self.calculate_divide(variable_name, period)

                # A source formula can supply the requested period itself.
                stored_input = self._input_set_meanwhile(holder, period, input_state[2])
                if stored_input is not None:
                    self._set_fallback_cache_status(
                        variable_name, period, uncached=False
                    )
                    return stored_input
                return values

            # Check if cache can be used, if available, check if path exists
            is_cache_available = self.check_macro_cache(variable_name, str(period))
            if is_cache_available:
                smc = SimulationMacroCache(self.tax_benefit_system)
                smc.set_cache_path(
                    self.dataset.file_path.parent,
                    self.dataset.name,
                    variable_name,
                    str(period),
                    self.branch_name,
                )
                cache_path = smc.get_cache_path()
                if cache_path.exists():
                    if (
                        not self.macro_cache_read
                        or self.tax_benefit_system.data_modified
                    ):
                        value = None
                    else:
                        value = smc.get_cache_value(cache_path)

                    if value is not None:
                        # Served without being stored: record it, so values
                        # calculated from it count as later (see ``set_input``).
                        # What it was calculated from was never calculated here,
                        # so values from here on may depend on any input.
                        sequence_number = next_sequence_number()
                        holder._record_store(period, sequence_number)
                        self._get_store_history().record_unknown_sources(
                            sequence_number
                        )
                        if self.read_only:
                            # As a value read back from disk storage is.
                            make_non_writable(value)
                        return value

            if variable.requires_computation_after is not None:
                variables_in_stack = [node.get("name") for node in self.tracer.stack]
                variable_in_stack = (
                    variable.requires_computation_after in variables_in_stack
                )
                required_holder = self.get_holder(variable.requires_computation_after)
                if _dependency_recordings_open():
                    # Decides only whether to raise, not the value calculated.
                    with order_only_check():
                        required_is_known_periods = required_holder.get_known_periods()
                else:
                    required_is_known_periods = required_holder.get_known_periods()
                # A branch input may have dropped the prerequisite's values; it
                # was still requested.
                required_was_requested = (
                    variable.requires_computation_after
                    in self._get_requested_variables()
                )
                if (
                    (not variable_in_stack)
                    and (not len(required_is_known_periods) > 0)
                    and not required_was_requested
                ):
                    msg = (
                        f"Variable {variable_name} requires "
                        f"{variable.requires_computation_after} to be "
                        "requested first. That variable is known in: "
                        f"{required_is_known_periods}. The full stack is: "
                        f"{variables_in_stack}. "
                        f"{variable_in_stack, len(required_is_known_periods) > 0}"
                    )
                    raise ValueError(msg)

            self._check_period_consistency(period, variable)

            if variable.defined_for is not None:
                # Registration rejects a non-numeric defined_for variable (see
                # ``TaxBenefitSystem._check_defined_for``). This catches one set,
                # or a variable replaced, afterwards. It reads the variable's
                # type, not the values: mapped to a group entity, an Enum's
                # indices are summed into numbers, and str or date values fail
                # inside the mapping.
                defined_for_variable = self.tax_benefit_system.get_variable(
                    variable.defined_for
                )
                if defined_for_variable is not None:
                    variable.check_defined_for_variable(defined_for_variable)
                mask = (
                    self.calculate(
                        variable.defined_for, period, map_to=variable.entity.key
                    )
                    > 0
                )
                if np.all(~mask):
                    array = holder.default_array()
                    array = self._cast_formula_result(array, variable)
                    return self._cache_result(holder, array, period, input_state)

            array = None

            # First, try to run a formula
            try:
                self._check_for_cycle(variable.name, period)
                token = _formula_simulation.set(cast("Simulation", self))
                formula_run = None
                try:
                    if counts is not None:
                        formula_run = counts._start_formula(self, variable, period)
                    array = self._run_formula(variable, population, period)
                finally:
                    try:
                        _formula_simulation.reset(token)
                    finally:
                        if formula_run is not None:
                            counts._end_formula(formula_run, variable_name, period)

                # If no result, carry/uprate an input or use the default value.
                if array is None:
                    cross_period_fallback = variable.uprating is not None or (
                        self.tax_benefit_system.auto_carry_over_input_variables
                        and variable.calculate_output is None
                    )
                    if cross_period_fallback:
                        # The value is uprated or carried over from another
                        # period, or defaults for lack of one: an input set later
                        # for another period of the variable can change it.
                        self._get_store_history().record_derived(
                            variable_name, next_sequence_number()
                        )
                    # Check if the variable has a previously defined value.
                    # Only periods this branch can read count: a value stored
                    # only under a branch this one cannot read must not change
                    # what it calculates or caches (below, a later stored period
                    # leaves the default uncached).
                    known_periods = holder.get_known_periods(self.branch_name)
                    earlier_known_periods = [
                        known_period
                        for known_period in known_periods
                        if known_period.unit == variable.definition_period
                        and known_period.start < period.start
                    ]
                    # Uprate only from an input this branch reads (see
                    # ``Holder.get_input_periods``). Every value this simulation
                    # calculated is marked derived when cached, and uprating from
                    # one would make the result depend on which periods were
                    # calculated first: an integer truncated, or a float32
                    # rounded, at an intermediate period would compound, and a
                    # value masked by ``defined_for``, a default, or a value
                    # carried from another unit, cached there, would replace the
                    # input. A period stored only under a branch this one cannot
                    # read would read back as ``None``.
                    earlier_input_periods = []
                    if variable.uprating is not None:
                        input_periods = set(holder.get_input_periods(self.branch_name))
                        earlier_input_periods = [
                            known_period
                            for known_period in earlier_known_periods
                            if known_period in input_periods
                        ]
                    if earlier_input_periods:
                        # Registration rejects these; an ``uprating`` assigned
                        # past the setter gets the same message here.
                        variable.check_uprating_value_type()
                        # Take the latest period from the filtered list itself.
                        # Indexing ``known_periods`` with a position in the
                        # filtered list picked the wrong period whenever a later
                        # one was stored first. Two inputs can start on the same
                        # day: a yearly variable stores a ``year:2012:2`` input as
                        # given, beside one for ``2012``. Break that tie as
                        # auto-carry-over does (the one that ends last), so the
                        # source never depends on which was stored first. The
                        # factor below runs from the source's start either way.
                        latest_known_period = max(
                            earlier_input_periods,
                            key=lambda p: _latest_input_key(
                                p, variable.definition_period
                            ),
                        )
                        try:
                            uprating_parameter = get_parameter(
                                self.tax_benefit_system.parameters,
                                variable.uprating,
                            )
                        except Exception as error:
                            msg = (
                                "Could not find uprating parameter "
                                f"{variable.uprating} when trying to "
                                f"uprate {variable_name}."
                            )
                            raise ValueError(msg) from error
                        value_in_last_period = _uprating_index_value(
                            uprating_parameter, latest_known_period.start
                        )
                        value_in_this_period = _uprating_index_value(
                            uprating_parameter, period.start
                        )
                        if self.trace:
                            self._record_parameter_read(
                                uprating_parameter.name,
                                latest_known_period.start,
                                value_in_last_period,
                            )
                            self._record_parameter_read(
                                uprating_parameter.name,
                                period.start,
                                value_in_this_period,
                            )
                        if (
                            value_in_last_period is None
                            or value_in_this_period is None
                            or value_in_last_period == 0
                        ):
                            uprating_factor = 1
                        else:
                            uprating_factor = (
                                value_in_this_period / value_in_last_period
                            )

                        array = (
                            holder.get_array(latest_known_period, self.branch_name)
                            * uprating_factor
                        )
                    elif (
                        self.tax_benefit_system.auto_carry_over_input_variables
                        and variable.calculate_output is None
                        and len(known_periods) > 0
                    ):
                        # Carry over the latest input: of the stored periods that
                        # start no later than ``period``, the one that starts last
                        # (on a tie, the one that ends last, then the larger unit;
                        # see ``_latest_input_key``), preferring periods at the
                        # variable's own definition-period unit and using another
                        # unit only when there is none, as for an input to a
                        # variable with no ``set_input`` helper.
                        #
                        # Only inputs carry. Every value this simulation
                        # calculated is marked derived when cached (formula
                        # results, carried, uprated and default values, a twelfth
                        # cached by ``calculate_divide``, a sum cached by
                        # ``calculate_add``), and carrying one would make the
                        # result depend on what was calculated first: a later
                        # period's carried value would hide an earlier input, and
                        # a value already masked by ``defined_for``, or given by a
                        # formula that has since ended, would carry forward.
                        # A later input does not carry backwards.
                        last_known_period = max(
                            (
                                input_period
                                for input_period in holder.get_input_periods(
                                    self.branch_name
                                )
                                if input_period.start <= period.start
                            ),
                            key=lambda p: _latest_input_key(
                                p, variable.definition_period
                            ),
                            default=None,
                        )
                        if last_known_period is not None:
                            # Pass branch_name through so auto-carry-over respects
                            # the active branch instead of reaching for the
                            # "default" branch's cache (bug H2).
                            array = holder.get_array(
                                last_known_period, self.branch_name
                            )
                        elif any(
                            known_period.start > period.start
                            for known_period in known_periods
                        ):
                            # No input to carry, but a later period is stored: as
                            # before, return the default without caching it. A
                            # cached default would change what a formula testing
                            # whether a value is stored sees. (The uprating path
                            # above skips derived periods, so it would not uprate
                            # from one.)
                            return self._uncached_fallback(holder, period, input_state)
                    if array is None:
                        if (
                            cross_period_fallback
                            and getattr(self, "parent_branch", None) is None
                        ):
                            # Root inputs do not invalidate dependent values.
                            # Leave this fallback out of every cache so a later
                            # input for an earlier period takes effect. An input
                            # set by the formula for this period still wins.
                            return self._uncached_fallback(holder, period, input_state)
                        array = holder.default_array()

                if variable.defined_for is not None:
                    array = np.where(mask, array, variable.default_value)
                    if variable.value_type == Enum:
                        array = np.array(
                            [
                                item.index if isinstance(item, Enum) else item
                                for item in array
                            ]
                        )
                        array = EnumArray(array, variable.possible_values)

                array = self._cast_formula_result(array, variable)
                array = self._cache_result(holder, array, period, input_state)

            except SpiralError:
                _CachedCalculation._macro_writes_stopped = True
                self._warn_spiral_limit(holder, variable_name, period)
                array = holder.default_array()
                # Not stored, but what reads it is (see ``set_input``).
                holder._record_store(period, next_sequence_number())
            except RecursionError as error:
                if isinstance(self.tracer, FullTracer):
                    self.tracer.print_computation_log()
                stack = self.tracer.stack
                stack_formatted = "\n".join(
                    [
                        f"  - {node.get('name')} {node.get('period')}, "
                        f"{node.get('branch_name')}"
                        for node in stack
                    ]
                )
                msg = (
                    f"RecursionError while calculating {variable_name} for "
                    f"period {period}. The full computation stack "
                    f"is:\n{stack_formatted}"
                )
                raise Exception(msg) from error  # noqa: TRY002  # another type changes the error's type name or what except clauses catch

            # Neither cache keeps a result an input change may have made obsolete
            # (see ``_cache_result``).
            unchanged = self._may_keep(input_state)
            if (
                is_cache_available
                and unchanged
                and self._may_write_macro(variable_name)
            ):
                smc.set_cache_value(cache_path, array)

            if hasattr(self, "_fast_cache") and unchanged:
                if self.read_only:
                    # The default a spiral returns is kept here, not stored.
                    make_non_writable(array)
                self._fast_cache[(variable_name, period)] = array

            return array
        finally:
            if recording_frame is not None and recorder is not None:
                recorder._close(recording_frame)

    def _may_keep(self, input_state: tuple[int, int, int]) -> bool:
        """Whether a result calculated since ``input_state`` may be kept.

        See ``_cache_result``.
        """
        if input_state[0] != self._input_epoch or input_state[1] != self._inputs_set:
            return False
        frames = _calculation_frames.get()
        return not frames or frames[-1].may_keep()

    def _calculation_start(self) -> tuple[int, int, int]:
        """Return the state a calculation begins at, with a new sequence number.

        The tuple holds how many drops ran here (``_input_epoch``), how many
        inputs were set here (``_inputs_set``), and a sequence number
        (``next_sequence_number``).
        """
        return self._input_epoch, self._inputs_set, next_sequence_number()

    def _uncached_fallback(
        self, holder: Holder, period: Period, input_state: tuple[int, int, int]
    ) -> ArrayLike:
        """Return a default that must stay uncached even after convergence."""
        stored_input = self._input_set_meanwhile(holder, period, input_state[2])
        if stored_input is not None:
            return stored_input
        self._set_fallback_cache_status(holder.variable.name, period, uncached=True)
        return holder.default_array()

    def _set_fallback_cache_status(
        self, variable_name: str, period: Period, *, uncached: bool
    ) -> None:
        # A conversion helper or a stale caller can have its own frame. Keep
        # the returned value's eligibility visible after a nested frame exits,
        # including when a retry replaces a fallback with a real result.
        key = (variable_name, period)
        for frame in _calculation_frames.get():
            if frame.simulation is self:
                if uncached:
                    frame.uncached_fallbacks.add(key)
                else:
                    frame.uncached_fallbacks.discard(key)

    def _fallback_is_uncached(self, variable_name: str, period: Period) -> bool:
        key = (variable_name, period)
        return any(
            frame.simulation is self and key in frame.uncached_fallbacks
            for frame in _calculation_frames.get()
        )

    def _input_set_meanwhile(
        self, holder: Holder, period: Period, started_at: int
    ) -> ArrayLike | None:
        """Return an input supplied during this calculation or an earlier conversion.

        ADD and DIVIDE ignore pre-existing inputs, but a source formula
        can supply the requested period itself. Remember that store so it
        still wins when the source is cached, until another input replaces it.
        """
        stored_on = holder._branch_storing(period, self.branch_name)
        if stored_on is None or not holder._is_input(period, stored_on):
            return None
        stored_at = holder._stored_sequence_number(period, stored_on) or 0
        converting = _converts_period(holder.variable, period)
        if converting:
            if not holder._conversion_input_wins(
                period, stored_on, supplied=stored_at > started_at
            ):
                return None
        elif stored_at <= started_at:
            return None
        # Record the winning input even when abolition replaces it with the default.
        stored_input = holder.get_array(period, self.branch_name)
        if converting and _is_abolished(
            self.tax_benefit_system, holder.variable.name, period
        ):
            return holder.default_array()
        return stored_input

    def _cache_result(
        self,
        holder: Holder,
        array: ArrayLike,
        period: Period,
        input_state: tuple[int, int, int],
    ) -> ArrayLike:
        """Cache a calculated value, and return the value to use for it.

        ``input_state`` is :meth:`_calculation_start` when the calculation began.
        If an input for the same period was set meanwhile (by the formula
        itself, say), that input is the value, as it would be had it been set
        first. A calculation that was running when an input set on this
        simulation dropped values may have read the replaced value, so its
        result is returned but not kept (see ``_drop_computed``).

        In a read-only simulation the value returned is non-writable, as what
        is stored is: the caller, and the fast cache, may hold this array
        rather than the stored one (storing can convert it).
        """
        if self.read_only:
            make_non_writable(array)
        epoch, inputs_set, started_at = input_state
        if inputs_set != self._inputs_set:
            stored_input = self._input_set_meanwhile(holder, period, started_at)
            if stored_input is not None:
                return stored_input
        frames = _calculation_frames.get()
        may_keep = not frames or frames[-1].may_keep()
        if epoch == self._input_epoch and may_keep:
            holder.put_in_cache(array, period, self.branch_name, derived=True)
        else:
            # Not kept, but whatever reads it is stored after it all the same.
            holder._record_store(period, next_sequence_number())
            if (
                frames
                and frames[-1].simulation is self
                and epoch == self._input_epoch
                and inputs_set == self._inputs_set
            ):
                frames[-1].remember(holder.variable.name, period, array)
        return array

    def _may_write_macro(self, name: str) -> bool:
        # Any pending invalidation blocks the variable: one period can be
        # written several ways, so comparing periods would miss some.
        return not _CachedCalculation._macro_writes_stopped and not any(
            var == name for var, _ in getattr(self, "invalidated_caches", None) or ()
        )

    def purge_cache_of_invalid_values(self) -> None:
        """Delete marked values in the ``default`` branch once no calculation runs.

        Does nothing while the tracer's stack holds a calculation. Otherwise,
        for each ``(variable, period)`` in ``invalidated_caches`` (marked by
        :meth:`invalidate_cache_entry` or by a spiral), delete the holder's
        values for the period in the ``default`` branch and the fast-cache
        entry, then clear the marks. In each branch this simulation reads (its
        own, its ``parent_branch`` ancestors and ``default``), a core holder
        also deletes an input that won the conversion; any other value stored
        in a branch other than ``default`` stays, so on a branch simulation the
        branch's own marked value is kept.
        """
        # Wait for the outermost calculate() to finish before purging the cache.
        if self.tracer.stack:
            return
        _fast_cache = getattr(self, "_fast_cache", None)
        invalidated_caches = getattr(self, "invalidated_caches", None)
        if invalidated_caches is None:
            return
        for _name, _period in invalidated_caches:
            holder = self.get_holder(_name)
            # Core holders purge the default cache and any visible input that
            # won the conversion, even in read-only simulations. Other holders
            # may only provide delete_arrays.
            purge = getattr(holder, "_purge_invalidated", None)
            if purge is None:
                purge = holder.delete_arrays
            purge(_period)
            if _fast_cache is not None:
                _fast_cache.pop((_name, _period), None)
        self.invalidated_caches = set()

    def check_macro_cache(self, variable_name: str, period: str) -> bool:
        """Check if the variable is able to have cached value.

        Return ``True`` only if macro cache reading is on, the simulation runs
        over a dataset that isn't a flat file, and the variable lists its
        parameter dependencies (``exhaustive_parameter_dependencies``), none
        of them modified.
        """
        return _dataset_allows_macro_cache(self) and _parameters_unmodified(
            self, variable_name
        )


def _dataset_allows_macro_cache(simulation: _CachedCalculation) -> bool:
    """Check whether the simulation reads the macro cache over a cacheable dataset."""
    if not simulation.macro_cache_read:
        return False

    # Dataset should always exist, but just in case
    if not hasattr(simulation, "dataset"):
        return False

    # If no dataset, no need to cache
    if simulation.dataset is None:
        return False

    # If using a flat file dataset, we're unable to cache
    if simulation.dataset.data_format == Dataset.FLAT_FILE:
        return False

    return bool(simulation.is_over_dataset)


def _parameters_unmodified(simulation: _CachedCalculation, variable_name: str) -> bool:
    """Check whether the variable lists its parameters and none is modified."""
    variable = simulation.tax_benefit_system.get_variable(variable_name)
    parameter_deps = variable.exhaustive_parameter_dependencies

    if parameter_deps is None:
        return False

    for parameter in parameter_deps:
        param = get_parameter(simulation.tax_benefit_system.parameters, parameter)
        if param.modified:
            return False

    return True
