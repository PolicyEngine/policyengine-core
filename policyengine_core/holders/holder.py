"""Keep one variable's values for a population, by branch and period."""

from typing import TYPE_CHECKING, List, Optional, Tuple, cast

import numpy as np
from numpy.typing import ArrayLike

from policyengine_core import commons, periods
from policyengine_core.data_storage import InMemoryStorage
from policyengine_core.data_storage._memory_usage import (
    _add_fast_cache_bytes,
    _ByteCounter,
    _fast_cache_arrays,
)
from policyengine_core.data_storage.storage_keys import check_storable
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders import partial_inputs
from policyengine_core.holders._holder_partial_inputs import _HolderPartialInputs
from policyengine_core.holders._holder_storage import _memory_used_percent
from policyengine_core.holders._input_checks import (
    _check_input_length,
    _input_period,
    _selected_input_period,
    boolean_from_text,
    parse_boolean_input,
)
from policyengine_core.holders._stored_value import StoredValue
from policyengine_core.periods import Period
from policyengine_core.simulations._frames import _note_input_change

if TYPE_CHECKING:
    from collections.abc import Callable

    from policyengine_core.populations import Population
    from policyengine_core.variables import Variable


# Other modules and country packages import the input checks from here.
__all__ = [
    "Holder",
    "_check_input_length",
    "_input_period",
    "_selected_input_period",
    "boolean_from_text",
    "parse_boolean_input",
]


class Holder(_HolderPartialInputs):
    """A holder keeps a variable's values once calculated or set as an input."""

    # Formula inputs that won a conversion, by branch, storage period and tier.
    # Clones can share this immutable set. Reform replay keeps the same slots
    # even though it assigns the inputs new store sequence numbers.
    _conversion_inputs: frozenset[tuple[str, str, str]] = frozenset()

    def __init__(self, variable: "Variable", population: "Population") -> None:
        """Create the storage for ``variable``'s values for ``population``.

        Under ``simulation.memory_config``, a variable outside ``priority_variables``
        also gets disk storage, and ``put_in_cache`` stores nothing for one in
        ``variables_to_drop``. A read-only simulation's holder starts read-only.
        """
        self.population = population
        self.variable = variable
        self.simulation = population.simulation
        self._memory_storage = InMemoryStorage(
            is_eternal=(self.variable.definition_period == periods.ETERNITY)
        )
        # Partial inputs (see ``policyengine_core.holders.partial_inputs``):
        # ``{(period, branch_name): (supplied mask, values)}``.
        self._partial_inputs: dict[tuple[Period, str], tuple] = {}
        # For a partial input a ``set_input`` helper spread from a longer
        # period: that period, and the partial input as stored. An input for
        # the same whole period may replace it (see ``note_spread``).
        self._spread_partial_inputs: dict[tuple[Period, str], tuple] = {}
        # For an input of a variable without a formula: which records
        # supplied it, where some did not (see ``set_input_mask``).
        self._input_masks: dict[tuple[Period, str], np.ndarray] = {}

        # By default, do not activate on-disk storage, or variable dropping
        self._disk_storage = None
        self._on_disk_storable = False
        self._do_not_store = False
        if self.simulation and self.simulation.memory_config:
            if (
                self.variable.name
                not in self.simulation.memory_config.priority_variables
            ):
                self._disk_storage = self.create_disk_storage()
                self._on_disk_storable = True
            if self.variable.name in self.simulation.memory_config.variables_to_drop:
                self._do_not_store = True
        if getattr(self.simulation, "read_only", False):
            self._make_read_only()

    def _make_read_only(self) -> None:
        """Make every array this holder stores non-writable, now and from here on.

        See ``Simulation.make_read_only``.
        """
        self._memory_storage.make_read_only()
        if self._disk_storage is not None:
            self._disk_storage.make_read_only()

    def _follow_definition(self, variable: "Variable") -> None:
        """Take ``variable`` as this holder's definition when its storage fits.

        A definition for the same entity, with the same ``ETERNITY`` storage, replaces
        the holder's own, so reads and writes follow it: a neutralized definition reads
        its default and ignores new inputs, and a restored one stores them again. A
        change of entity or of ``ETERNITY`` storage needs a new holder, so this leaves
        the holder as it is; ``Simulation.apply_reform`` drops such holders when it
        binds them to the reformed system.
        """
        if variable is not self.variable and self.fits_definition(variable):
            self.variable = variable

    def fits_definition(self, variable: "Variable") -> bool:
        """Return whether ``variable`` fits this holder's entity and storage.

        The storage fits when both are, or both are not, ``ETERNITY``.
        """
        return (
            variable.entity.key == self.variable.entity.key
            and (variable.definition_period == periods.ETERNITY)
            == self._memory_storage.is_eternal
        )

    def clone(self, population: "Population", share_arrays: bool = False) -> "Holder":
        """Copy the holder just enough to run a new simulation, leaving this one as is.

        With ``share_arrays``, the new holder's in-memory storage shares
        this holder's arrays and copies each one when it is first read,
        instead of copying them all now (see :meth:`InMemoryStorage.clone`).
        """
        new = commons.empty_clone(self)
        new_dict = new.__dict__

        for key, value in self.__dict__.items():
            if key not in (
                "population",
                "formula",
                "simulation",
                "_memory_storage",
                "_disk_storage",
                "_user_input_storage",
            ):
                new_dict[key] = value
        # The partial inputs' masks and values are never written in place, so
        # the clone needs only its own index.
        new_dict["_partial_inputs"] = dict(new_dict.get("_partial_inputs", {}))
        new_dict["_spread_partial_inputs"] = dict(
            new_dict.get("_spread_partial_inputs", {})
        )
        new_dict["_input_masks"] = dict(new_dict.get("_input_masks", {}))

        new._memory_storage = (
            self._memory_storage.clone(share_arrays=True)
            if share_arrays
            else self._memory_storage.clone()
        )
        new._disk_storage = (
            self._disk_storage.clone() if self._disk_storage is not None else None
        )
        if hasattr(self, "_user_input_storage"):
            # Locations are immutable; only the holder's index needs copying.
            new._user_input_storage = self._user_input_storage.copy()

        new_dict["population"] = population
        new_dict["simulation"] = population.simulation

        return new

    def _input_unchanged(
        self, period: Period, array: ArrayLike, branch_name: str = "default"
    ) -> bool:
        """Return whether ``array`` is the input already read for ``period``.

        That is, whether :meth:`set_input` would store, for ``period`` itself, the input
        :meth:`get_array` already reads there for ``branch_name``. Then nothing
        calculated from that input changes. An input a ``set_input`` helper spreads over
        other periods never counts, nor does a value equal only after conversion to the
        variable's type (a float rounded to float32, say), nor ``-0.0`` for ``0.0``
        (``1 / x`` tells them apart).
        """
        if self.variable.set_input and period.unit != self.variable.definition_period:
            return False
        stored_on = self._branch_storing(period, branch_name)
        if stored_on is None or not self._is_input(period, stored_on):
            return False
        # Replacing the formula's input ends its precedence over ADD or DIVIDE.
        if self._conversion_input_wins(period, stored_on):
            return False
        try:
            stored = self._get_array_from_storage(period, stored_on)
            if any(isinstance(x, np.ma.MaskedArray) for x in (stored, array)):
                # The comparison below does not see the masks.
                return False
            given = np.asarray(array)
            return bool(
                np.array_equal(stored, given)
                and np.array_equal(np.signbit(stored), np.signbit(given))
            )
        except Exception:  # noqa: BLE001  # values that cannot be compared are not equal
            return False

    def _get_array_from_storage(
        self, period: Period, branch_name: str = "default"
    ) -> ArrayLike:
        value = self._memory_storage.get(period, branch_name)
        if value is None and self._disk_storage:
            value = self._disk_storage.get(period, branch_name)
        return value

    def get_array(self, period: Period, branch_name: str = "default") -> ArrayLike:
        """Get the value of the variable for the given period.

        If the value is not known, return ``None``.

        Raises:
            PartialInputError: if only some records supplied the value and the
                formula has not yet calculated the others (see
                ``policyengine_core.holders.partial_inputs``).

        """
        if self.variable.is_neutralized:
            return self.default_array()
        recorder = getattr(self.simulation, "_dependency_recorder", None)
        if recorder is not None:
            recorder._note_stored_read(self, period, branch_name)
        value = self._get_array_from_storage(period, branch_name)
        if value is not None:
            return value
        self._refuse_partial_read(period, branch_name)
        if value is None and branch_name != "default":
            # Walk up ``simulation.parent_branch`` so nested branches inherit
            # values from their parent (e.g. a ``no_salt`` branch cloned
            # from an ``itemizing`` branch still sees ``tax_unit_itemizes``
            # set on the ``itemizing`` branch). Fall back to ``default``
            # only if no ancestor branch has a value. Previously the
            # fallback returned the first branch in dict-insertion order
            # (bug C1) — silently swapping values between unrelated
            # sibling branches (reform vs baseline) and producing wrong
            # reform deltas. The post-C1 behavior only fell back to
            # ``default``, which broke country-package nested-branch
            # patterns that relied on the ancestor's input being visible.
            parent = (
                getattr(self.simulation, "parent_branch", None)
                if self.simulation
                else None
            )
            while parent is not None:
                ancestor_value = self._get_array_from_storage(
                    period,
                    parent.branch_name,
                )
                if ancestor_value is not None:
                    return ancestor_value
                parent = getattr(parent, "parent_branch", None)
            default_value = self._get_array_from_storage(period, "default")
            if default_value is not None:
                return default_value
        return None

    def get_memory_usage(self) -> dict:
        """Get data about the memory the holder's values keep in use.

        ``total_nb_bytes`` counts each block of memory once: an array stored for several
        periods, the whole array a view was made from, and each distinct object an
        ``object`` array refers to (see :meth:`InMemoryStorage.get_memory_usage`). It
        includes ``fast_cache_nb_bytes``, the memory that only the simulation's fast
        cache holds for this variable. Values held only on disk are not counted. Called
        on its own, the holder counts all the memory its values refer to.
        :meth:`Simulation.get_memory_usage` and :meth:`Population.get_memory_usage`
        count memory that several holders refer to in the first holder's
        ``total_nb_bytes`` only, and in the ``shared_nb_bytes`` of each later one.

        :returns: Memory usage data
        :rtype: dict

        Example:
        >>> holder.get_memory_usage()
        >>> {
        >>>    'nb_arrays': 12,  # Values for 12 different periods
        >>>    'nb_cells_by_array': 100, # 100 entities (e.g. persons) in the simulation
        >>>    'cell_size': 8,  # Each value takes 8B of memory
        >>>    'dtype': dtype('float64')  # Each value is a float 64
        >>>    'total_nb_bytes': 9600  # 12 distinct arrays of 800B, each counted once
        >>>    'shared_nb_bytes': 0  # None of it was counted for another holder
        >>>    'fast_cache_nb_bytes': 0  # The fast cache holds no more than the arrays
        >>>    'nb_requests': 24  # The variable has been computed 24 times
        >>>    'nb_requests_by_array': 2  # Each array was requested twice on average
        >>>    }

        """
        counter = _ByteCounter()
        usage = self._memory_usage(counter)
        name = self.variable.name
        _add_fast_cache_bytes(
            usage,
            counter,
            _fast_cache_arrays(self.simulation, (name,)).get(name, ()),
        )
        return usage

    def _memory_usage(self, counter: _ByteCounter) -> dict:
        """Return :meth:`get_memory_usage`'s dictionary for the stored values alone.

        Count with ``counter``: memory it counted before is reported in
        ``shared_nb_bytes`` (see :meth:`InMemoryStorage._memory_usage`).
        ``fast_cache_nb_bytes`` starts at zero; the caller adds the fast cache's arrays.
        """
        usage = {
            "nb_cells_by_array": self.population.count,
            "dtype": self.variable.dtype,
        }

        usage.update(self._memory_storage._memory_usage(counter))
        usage["fast_cache_nb_bytes"] = 0

        if self.simulation.trace:
            nb_requests = self.simulation.tracer.get_nb_requests(self.variable.name)
            usage.update(
                {
                    "nb_requests": nb_requests,
                    "nb_requests_by_array": (
                        nb_requests / float(usage["nb_arrays"])
                        if usage["nb_arrays"] > 0
                        else np.nan
                    ),
                }
            )

        return usage

    def get_known_periods(self, branch_name: str | None = None) -> list[Period]:
        """Get the list of periods the variable value is known for.

        With ``branch_name``, list each period ``get_array(period, branch_name)``
        reads a stored value for, once: those under that branch, its ``parent_branch``
        ancestors or ``default`` (see ``_readable_branches``). Without it, list the
        period of every value stored, under any branch; that branch may not read some.

        A period that only some records supplied a value for is listed too,
        before its formula has calculated the others: ``get_array`` raises for
        it until then (see ``policyengine_core.holders.partial_inputs``).
        """
        recorder = getattr(self.simulation, "_dependency_recorder", None)
        if recorder is not None:
            recorder._note_known_periods_read(self)
        if branch_name is not None:
            readable = set(self._readable_branches(branch_name))
            return list(
                dict.fromkeys(
                    period
                    for stored_branch, period in self.get_known_branch_periods()
                    if stored_branch in readable
                )
            )
        stored = list(self._memory_storage.get_known_periods()) + list(
            self._disk_storage.get_known_periods() if self._disk_storage else []
        )
        return stored + [period for _, period in self._pending_partial_inputs()]

    def get_known_branch_periods(self) -> list[tuple[str, Period]]:
        """Get the list of periods the variable value is known for."""
        stored = list(self._memory_storage.get_known_branch_periods()) + list(
            self._disk_storage.get_known_branch_periods() if self._disk_storage else []
        )
        return stored + self._pending_partial_inputs()

    def set_input(
        self,
        period: Period,
        array: ArrayLike,
        branch_name: str = "default",
        supplied: ArrayLike | None = None,
    ) -> None:
        """Set a variable's value (``array``) for a given period (``period``).

        :param array: the input value for the variable
        :param period: the period at which the value is setted

        Example :

        >>> holder.set_input([12, 14], '2018-04')
        >>> holder.get_array('2018-04')
        >>> [12, 14]

        If a ``set_input`` property has been set for the variable, this method may
        accept inputs for periods not matching the ``definition_period`` of the
        variable. To read more about this, check the `documentation
        <https://openfisca.org/doc/coding-the-legislation/35_periods.html#set-input-automatically-process-variable-inputs-defined-for-periods-not-matching-the-definition-period>`_.

        Custom handlers store replayable inputs with ``holder._set`` or
        ``holder.set_input``. Values written through ``put_in_cache`` are excluded from
        input export and reform replay. Raises ``ReadOnlySimulationError`` for a
        read-only simulation's holder (see ``Simulation.make_read_only``).

        A partial input supplies the value for some records only, and the
        variable's formula calculates it for the others (see
        ``policyengine_core.holders.partial_inputs``): ``supplied`` gives the
        mask of those that do. Only root entities' variables take one. A
        missing value (``NaN`` or ``None``) without a mask raises.
        """
        refuse_on_read_only(getattr(self, "simulation", None), "set_input")

        period = _input_period(self.variable, period)
        if self.variable.is_neutralized:
            return self._ignore_neutralized_input(array)
        array, mask, input_mask = self._split_supplied(period, array, supplied)
        if mask is not None and partial_inputs.spreads(self.variable, period):
            return self._set_spread_partial_input(period, array, mask, branch_name)
        array, values = self._checked_input_values(period, array, mask, branch_name)
        simulation = getattr(self, "simulation", None)

        def invalidate() -> None:
            self._replace_spread(period, values, branch_name)
            self._invalidate_before_input(period, array, branch_name)

        self._enter_input_context(branch_name)
        try:
            from policyengine_core.holders.helpers import (  # noqa: PLC0415  # import cycle: helpers imports this module
                PERIOD_HANDLERS,
                _drop_calculated_over_own_period,
            )

            if mask is not None:
                self._check_storable(period, branch_name)
                invalidate()
                return self._set_partial_input(period, values, mask, branch_name)
            if (
                self.variable.set_input
                and period.unit != self.variable.definition_period
            ):
                if self.variable.set_input in PERIOD_HANDLERS:
                    return self.variable.set_input(
                        self, period, array, before_store=invalidate
                    )
                return self._run_custom_handler(
                    period, array, before_store=invalidate, branch_name=branch_name
                )
            # Refuse a bad value before anything changes. Countries replace
            # ``_set``, so it takes the same arguments as ever.
            value = self._to_array(array, validate_nan=True)
            self._check_storable(period, branch_name)
            invalidate()
            self._set(period, value, branch_name, validate_nan=True)
            if self.variable.definition_period != periods.ETERNITY:
                _drop_calculated_over_own_period(self, period, branch_name)
            if input_mask is not None:
                self.set_input_mask(period, input_mask, branch_name)
        finally:
            if simulation is not None:
                simulation._user_input_contexts.pop()

    def _check_storable(self, period: Period, branch_name: str) -> None:
        """Raise if storage cannot key an input for ``period``.

        An ``ETERNITY`` variable's input is stored whatever period it is for.
        """
        if self.variable.definition_period != periods.ETERNITY:
            check_storable(branch_name, period)

    def _enter_input_context(self, branch_name: str) -> None:
        """Note that ``set_input`` stores for ``branch_name`` until it returns."""
        simulation = getattr(self, "simulation", None)
        if simulation is None:
            return
        if not hasattr(simulation, "_user_input_keys"):
            simulation._user_input_keys = set()
        if not hasattr(simulation, "_user_input_contexts"):
            simulation._user_input_contexts = []
        simulation._user_input_contexts.append(branch_name)

    def _invalidate_before_input(
        self, period: Period, array: ArrayLike, branch_name: str
    ) -> None:
        """Prepare the simulation for the input ``set_input`` is about to store.

        On a branch, drop what may have been calculated from the value this
        input replaces (see ``Simulation.set_input``), unless it replaces the
        same input. Either way the branch stops reading macro-cache files,
        which are keyed by branch name and period, not by inputs: a file for
        its name (written by this branch, or by another simulation's branch of
        the same name) may hold values calculated without this input, even
        before the branch read any. Then count the input.
        """
        simulation = getattr(self, "simulation", None)
        if simulation is None:
            return
        if getattr(simulation, "parent_branch", None) is None:
            simulation._drop_values_that_may_depend_on(self.variable.name, period)
        else:
            simulation.macro_cache_read = False
            if not self._input_unchanged(period, array, branch_name):
                simulation._drop_values_that_may_depend_on(self.variable.name, period)
        # A calculation running meanwhile looks for inputs set for its own
        # period (``Simulation._cache_result``).
        simulation._inputs_set += 1

    def _run_custom_handler(
        self,
        period: Period,
        array: ArrayLike,
        *,
        before_store: "Callable[[], None]",
        branch_name: str,
    ) -> None:
        # The helper may refuse the input: the partial inputs that
        # ``before_store`` deletes to spread anew are put back then.
        spread = self._spread_records(period, branch_name)
        before_store()
        # ``set_input`` runs this only for a variable with its own helper.
        helper = cast("Callable[..., None]", self.variable.set_input)

        def handler(holder: "Holder", when: Period, given: ArrayLike) -> None:
            try:
                return helper(holder, when, given)
            except Exception:
                self._restore_spread(spread)
                raise

        return self._run_custom_input_handler(handler, period, array)

    def _run_custom_input_handler(
        self, handler: "Callable[..., None]", period: Period, array: ArrayLike
    ) -> None:
        """Run ``handler``, the variable's own ``set_input``; return what it returns.

        If the handler calculated, maybe between its stores, from inputs it
        had not yet replaced, drop what may depend on the variable at
        ``period``; also if it then failed, since the inputs it stored stay.
        """
        simulation = getattr(self, "simulation", None)
        started = getattr(simulation, "_calculations_started", 0)
        try:
            return handler(self, period, array)
        finally:
            if simulation is not None and simulation._calculations_started != started:
                simulation._drop_values_that_may_depend_on(self.variable.name, period)

    def mark_supplied(
        self, period: Period, mask: ArrayLike, branch_name: str = "default"
    ) -> None:
        """Mark which records supplied the input just stored for ``period``.

        The records outside ``mask`` did not: a variable that can be
        calculated gets its formula's value for them (a partial input), one
        that cannot keeps the default and records the mask
        (``set_input_mask``). Core stores the input first with a plain
        ``set_input`` and then calls this, so a package that replaces
        ``Holder.set_input`` with a function that takes no ``supplied``
        still sees every input.

        Raises:
            ValueError: if ``branch_name`` stores no input for ``period``, or
                the mask does not fit (see ``set_input``).

        """
        mask = np.asarray(mask, dtype=bool)
        if mask.all() or self.variable.is_neutralized:
            return
        partial_inputs.check_takes_mask(self.variable)
        if not partial_inputs.can_calculate(self.variable):
            self.set_input_mask(period, mask, branch_name)
            return
        if not (
            self._stores(period, branch_name) and self._is_input(period, branch_name)
        ):
            message = (
                f"{self.variable.name} has no input for {period} on the "
                f"{branch_name} branch to mark supplied records of."
            )
            raise ValueError(message)
        values = self._get_array_from_storage(period, branch_name)
        _CORE_SET_INPUT(self, period, values, branch_name, supplied=mask)

    def _set(
        self,
        period: Period,
        value: ArrayLike,
        branch_name: str = "default",
        validate_nan: bool = False,
        derived: bool = False,
        is_input: bool | None = None,
        sequence_number: int | None = None,
    ) -> None:
        simulation = getattr(self, "simulation", None)
        is_input, branch_name = self._input_kind_and_branch(
            branch_name, derived=derived, is_input=is_input
        )
        value = self._to_array(value, validate_nan=validate_nan)
        if self.variable.definition_period != periods.ETERNITY and period is None:
            msg = (
                "A period must be specified to set values, except for variables "
                "with periods.ETERNITY as as period_definition."
            )
            raise ValueError(msg)

        recorder = getattr(simulation, "_dependency_recorder", None)
        previous = None if recorder is None else self._stored_value(period, branch_name)
        should_store_on_disk = (
            self._on_disk_storable
            # numpy.save cannot serialize the mask.
            and not isinstance(value, np.ma.MaskedArray)
            and self._memory_storage.get(period, branch_name) is None
            # If there is already a value in memory, replace it and don't put a new
            # value in the disk storage
            and _memory_used_percent()
            >= self.simulation.memory_config.max_memory_occupation_pc
        )

        stored_period = self._input_storage_period(
            period, branch_name, is_input=is_input, derived=derived
        )

        if sequence_number is None or not derived:
            # Inputs are always numbered when stored: a calculation running
            # meanwhile looks for inputs stored after it began.
            sequence_number = next_sequence_number()
        storage = self._disk_storage if should_store_on_disk else self._memory_storage
        storage.put(
            value,
            period,
            branch_name,
            derived=derived,
            sequence_number=sequence_number,
        )
        self._forget_replaced_supply(period, branch_name, derived=derived)
        earlier_setting = None
        if recorder is not None:
            # The recorder files this record with the value (below).
            earlier_setting = recorder._setting
            recorder._setting = self
        try:
            self._record_store(period, sequence_number)
        finally:
            if recorder is not None:
                # Restored also when a replacement of ``_record_store``
                # stores another value first, or does not reach the recorder.
                recorder._setting = earlier_setting
        self._evict_fast_cache(period, branch_name)
        if stored_period is not None:
            tier = "disk" if should_store_on_disk else "memory"
            self._record_stored_input_tier(
                stored_period, branch_name, tier, is_input=is_input
            )
        if not derived and simulation is not None:
            # Raw cache writes are effects a stale caller must repeat, even
            # though they are not supplied inputs for replay or export.
            _note_input_change(
                simulation,
                "set",
                self.variable.name,
                stored_period or self._storage_period(period),
                branch_name,
                value,
            )
        if is_input and simulation is not None:
            if not hasattr(simulation, "_user_input_keys"):
                simulation._user_input_keys = set()
            # Record the period as storage keys the value (eternity for an
            # eternal variable, whatever period it was set for; the year for
            # twelve months starting on the first of a month), so each entry
            # names one stored value.
            simulation._user_input_keys.add(
                (self.variable.name, branch_name, stored_period)
            )
        if recorder is not None:
            recorder._note_value_stored(
                self, StoredValue(period, branch_name, value, previous, is_input)
            )

    def _stored_value(self, period: Period, branch_name: str) -> ArrayLike | None:
        """Return the value stored for ``period`` under ``branch_name`` itself.

        Read memory, then disk, and return ``None`` if neither holds one.
        """
        value = self._memory_storage.get(period, branch_name)
        if value is None and self._disk_storage is not None:
            value = self._disk_storage.get(period, branch_name)
        return value

    def put_in_cache(
        self,
        value: ArrayLike,
        period: Period,
        branch_name: str = "default",
        derived: bool = False,
    ) -> None:
        """Cache ``value`` for ``period``.

        ``derived`` marks a value the simulation calculated rather than took as input: a
        formula result, a carried, uprated or default value, a twelfth of a yearly flow
        cached at a month by ``calculate_divide``, or a sum over several sub-periods
        cached by ``calculate_add``. Auto-carry-over never carries such a value into
        another period (see ``is_derived``). The mark is stored with the value, for the
        (branch, period) key written, and any later write to that key replaces it. A
        derived value never replaces an input that ``get_array(period, branch_name)``
        reads: the input is kept and nothing is stored.
        """
        if self._do_not_store or (
            self.simulation.opt_out_cache
            and self.simulation.tax_benefit_system.cache_blacklist
            and self.variable.name in self.simulation.tax_benefit_system.cache_blacklist
        ):
            # Not kept, but whatever reads it is stored after it all the same.
            self._record_store(period, next_sequence_number())
            return

        if (
            derived
            and self._branch_storing(period, branch_name) is not None
            and not self.is_derived(period, branch_name)
        ):
            return

        self._set(period, value, branch_name, is_input=False, derived=derived)

    def default_array(self) -> ArrayLike:
        """Return a new array of the entity's length holding the variable's default."""
        return self.variable.default_array(self.population.count)


# Core's own ``set_input``, kept for ``mark_supplied``: a package may replace
# ``Holder.set_input`` with a function that takes no ``supplied``.
_CORE_SET_INPUT = Holder.set_input
