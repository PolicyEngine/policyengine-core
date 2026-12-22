"""Keep one variable's values for a population, by branch and period.

The module's functions check the inputs a holder or a situation builder receives.
"""

import os
import tempfile
import warnings
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import numpy
import psutil
from numpy.typing import ArrayLike

from policyengine_core import commons, holders, periods, tools
from policyengine_core.data_storage import InMemoryStorage, OnDiskStorage
from policyengine_core.data_storage._memory_usage import (
    _add_fast_cache_bytes,
    _ByteCounter,
    _fast_cache_arrays,
)
from policyengine_core.data_storage.storage_keys import check_storable
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.enums import Enum
from policyengine_core.errors import PeriodMismatchError, SituationParsingError
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders._holder_inputs import _HolderInputs
from policyengine_core.periods import Period

if TYPE_CHECKING:
    from policyengine_core.populations import Population
    from policyengine_core.variables import Variable


def _selected_input_period(variable: "Variable", period: Period) -> Period:
    """Return the whole period the helper writes, including for short selectors."""
    unit = variable.definition_period
    start = period.start
    end = start.offset(period.size, period.unit)
    # A date, or a span of months within a year, selects the period starting there.
    date = period.unit == periods.DAY and period.size == 1
    months = period.unit == periods.MONTH and end < start.offset(1, periods.YEAR)
    whole = end.day == 1 and (
        unit == periods.MONTH or months or end.month == start.month
    )
    known = unit in (periods.MONTH, periods.YEAR)
    if not known or period.size < 1 or start.day != 1 or not (date or whole):
        name = variable.name
        message = f"{name} needs whole {unit}s, got {period} starting on {start}."
        raise PeriodMismatchError(name, period, unit, message)
    if date or (months and unit == periods.YEAR):
        return start.period(unit)
    return period


def _input_period(variable: "Variable", date: str | int | Period) -> Period:
    """Validate the period before a builder or holder changes the simulation."""
    when = periods.period(date)
    if when is None:
        message = f"Missing period for {variable.name}."
        raise ValueError(message)
    if when.unit == periods.ETERNITY and variable.definition_period != periods.ETERNITY:
        message = (
            f"Unable to set a value for variable {variable.name} for periods.ETERNITY."
            f"{os.linesep}{variable.name} is only defined for "
            f"{variable.definition_period}s. Please adapt your input."
        )
        raise PeriodMismatchError(
            variable.name, when, variable.definition_period, message
        )
    if variable.is_neutralized or (
        variable.end is not None and when.start.date > variable.end
    ):
        return when
    # Builders must check the same period the holder will write before
    # replacing any populations. Custom handlers choose their own periods.
    if variable.set_input and when.unit != variable.definition_period:
        if variable.set_input in (
            holders.set_input_dispatch_by_period,
            holders.set_input_divide_by_period,
        ):
            _selected_input_period(variable, when)
    elif variable.definition_period != periods.ETERNITY:
        check_storable("default", when)
    return when


def _check_input_length(
    variable: "Variable", value: numpy.ndarray, count: int, period: Period | None = None
) -> None:
    """Check the number of values before an input can invalidate results."""
    length = len(value) if value.ndim else 1
    if length == count:
        return
    # Only a custom handler can expand compact inputs. _to_array checks
    # each array it stores without passing a period.
    if period is not None and period.unit != variable.definition_period:
        handler = variable.set_input
        if handler and handler not in (
            holders.set_input_dispatch_by_period,
            holders.set_input_divide_by_period,
        ):
            return
    message = (
        f'Unable to set value "{value}" for variable "{variable.name}", '
        f"as its length is {length} while there are {count} "
        f"{variable.entity.plural} in the simulation."
    )
    raise ValueError(message)


def boolean_from_text(text: str | bytes) -> bool | None:
    """Return the flag that ``text`` spells, or None if it spells neither."""
    word = text.decode(errors="replace") if isinstance(text, bytes) else text
    return {"true": True, "1": True, "false": False, "0": False}.get(
        word.strip().lower()
    )


def parse_boolean_input(
    variable: "Variable",
    period: Period | str | int,
    value: ArrayLike,
    path: list[object] | None = None,
) -> ArrayLike:
    """Use the variable's input checks and locate unreadable text in the situation."""
    if getattr(variable, "value_type", None) is not bool:
        return value
    try:
        parsed = variable.parse_boolean_input(value)
    except ValueError as error:
        # Preserve the missing-value error, including for masked text.
        if numpy.ma.is_masked(value):
            raise
        for item in numpy.asarray(value, dtype=object).flat:
            if (
                not isinstance(item, (str, bytes))
                or boolean_from_text(item) is not None
            ):
                continue
            raw = f" ({item!r})" if isinstance(item, bytes) else ""
            message = f"'{variable.name}' in {period}{raw}: {error} Use true or false."
            if path is not None:
                raise SituationParsingError(path, message) from error
            raise ValueError(message) from error
        raise
    return parsed.item() if parsed.ndim == 0 else parsed


class Holder(_HolderInputs):
    """A holder keeps tracks of a variable values after they have been calculated, or set as an input."""

    # Formula inputs that won a conversion, by branch, storage period and tier.
    # Clones can share this immutable set. Reform replay keeps the same slots
    # even though it assigns the inputs new store sequence numbers.
    _conversion_inputs: frozenset[tuple[str, str, str]] = frozenset()

    def __init__(self, variable: "Variable", population: "Population"):
        """Create the storage for ``variable``'s values for ``population``.

        Under the simulation's ``memory_config``, a variable outside its
        ``priority_variables`` also gets disk storage, and ``put_in_cache``
        stores nothing for one in its ``variables_to_drop``. A read-only
        simulation's holder starts read-only.
        """
        self.population = population
        self.variable = variable
        self.simulation = population.simulation
        self._memory_storage = InMemoryStorage(
            is_eternal=(self.variable.definition_period == periods.ETERNITY)
        )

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

        A definition for the same entity, with the same ``ETERNITY`` storage,
        replaces the holder's own, so reads and writes follow it: a
        neutralized definition reads its default and ignores new inputs, and
        a restored one stores them again. A change of entity or of
        ``ETERNITY`` storage needs a new holder, so this leaves the holder as
        it is; ``Simulation.apply_reform`` drops such holders when it binds
        them to the reformed system.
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
        """Copy the holder just enough to be able to run a new simulation without modifying the original simulation.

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

    def create_disk_storage(
        self, directory: str = None, preserve: bool = False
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
            storage_dir = os.path.join(directory, self.variable.name)
            os.makedirs(storage_dir, exist_ok=True)
        # In the temporary folder the simulation made, the storage (and every
        # clone or copy of it) keeps the folder until it is collected, so the
        # folder outlives the simulation while a clone still reads it (see
        # ``OnDiskStorage``).
        return OnDiskStorage(
            storage_dir,
            is_eternal=(self.variable.definition_period == periods.ETERNITY),
            preserve_storage_dir=preserve,
        )

    def _input_unchanged(
        self, period: Period, array: ArrayLike, branch_name: str = "default"
    ) -> bool:
        """Return whether ``array`` is the input already read for ``period``.

        That is, whether :meth:`set_input` would store, for ``period`` itself,
        the input :meth:`get_array` already reads there for ``branch_name``.
        Then nothing calculated from that input changes. An input a
        ``set_input`` helper spreads over other periods never counts, nor
        does a value equal only after conversion to the variable's type (a
        float rounded to float32, say), nor ``-0.0`` for ``0.0`` (``1 / x``
        tells them apart).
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
            if any(isinstance(x, numpy.ma.MaskedArray) for x in (stored, array)):
                # The comparison below does not see the masks.
                return False
            given = numpy.asarray(array)
            return bool(
                numpy.array_equal(stored, given)
                and numpy.array_equal(numpy.signbit(stored), numpy.signbit(given))
            )
        except Exception:  # values that cannot be compared are not equal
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
        """
        if self.variable.is_neutralized:
            return self.default_array()
        recorder = getattr(self.simulation, "_dependency_recorder", None)
        if recorder is not None:
            recorder._note_stored_read(self, period, branch_name)
        value = self._get_array_from_storage(period, branch_name)
        if value is not None:
            return value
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

    def get_memory_usage(self) -> dict:
        """Get data about the memory the holder's values keep in use.

        ``total_nb_bytes`` counts each block of memory once: an array stored
        for several periods, the whole array a view was made from, and each
        distinct object an ``object`` array refers to (see
        :meth:`InMemoryStorage.get_memory_usage`). It includes
        ``fast_cache_nb_bytes``, the memory that only the simulation's fast
        cache holds for this variable. Values held only on disk are not
        counted.

        Called on its own, the holder counts all the memory its values refer
        to. :meth:`Simulation.get_memory_usage` and
        :meth:`Population.get_memory_usage` count memory that several holders
        refer to in the first holder's ``total_nb_bytes`` only, and in the
        ``shared_nb_bytes`` of each later one.

        :returns: Memory usage data
        :rtype: dict

        Example:
        >>> holder.get_memory_usage()
        >>> {
        >>>    'nb_arrays': 12,  # The holder contains the variable values for 12 different periods
        >>>    'nb_cells_by_array': 100, # There are 100 entities (e.g. persons) in our simulation
        >>>    'cell_size': 8,  # Each value takes 8B of memory
        >>>    'dtype': dtype('float64')  # Each value is a float 64
        >>>    'total_nb_bytes': 9600  # 12 distinct arrays of 800B; an array stored for several periods counts once
        >>>    'shared_nb_bytes': 0  # No memory it refers to was counted for another holder
        >>>    'fast_cache_nb_bytes': 0  # The fast cache holds nothing beyond the stored arrays
        >>>    'nb_requests': 24  # The variable has been computed 24 times
        >>>    'nb_requests_by_array': 2  # Each array stored has been on average requested twice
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
        ``fast_cache_nb_bytes`` starts at zero; the caller adds the fast
        cache's arrays.
        """
        usage = dict(
            nb_cells_by_array=self.population.count,
            dtype=self.variable.dtype,
        )

        usage.update(self._memory_storage._memory_usage(counter))
        usage["fast_cache_nb_bytes"] = 0

        if self.simulation.trace:
            nb_requests = self.simulation.tracer.get_nb_requests(self.variable.name)
            usage.update(
                dict(
                    nb_requests=nb_requests,
                    nb_requests_by_array=(
                        nb_requests / float(usage["nb_arrays"])
                        if usage["nb_arrays"] > 0
                        else numpy.nan
                    ),
                )
            )

        return usage

    def get_known_periods(self, branch_name: str = None) -> list[Period]:
        """Get the list of periods the variable value is known for.

        With ``branch_name``, list each period ``get_array(period,
        branch_name)`` reads a stored value for, once: those stored under
        that branch, its ``parent_branch`` ancestors or ``default`` (see
        ``_readable_branches``). Without it, list the period of every value
        stored, under any branch; that branch may not read some of them.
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
        return list(self._memory_storage.get_known_periods()) + list(
            self._disk_storage.get_known_periods() if self._disk_storage else []
        )

    def get_known_branch_periods(self) -> list[tuple[str, Period]]:
        """Get the list of periods the variable value is known for."""
        return list(self._memory_storage.get_known_branch_periods()) + list(
            self._disk_storage.get_known_branch_periods() if self._disk_storage else []
        )

    def set_input(
        self, period: Period, array: ArrayLike, branch_name: str = "default"
    ) -> None:
        """Set a variable's value (``array``) for a given period (``period``).

        :param array: the input value for the variable
        :param period: the period at which the value is setted

        Example :

        >>> holder.set_input([12, 14], '2018-04')
        >>> holder.get_array('2018-04')
        >>> [12, 14]


        If a ``set_input`` property has been set for the variable, this method may accept inputs for periods not matching the ``definition_period`` of the variable. To read more about this, check the `documentation <https://openfisca.org/doc/coding-the-legislation/35_periods.html#set-input-automatically-process-variable-inputs-defined-for-periods-not-matching-the-definition-period>`_.

        Custom handlers store replayable inputs with ``holder._set`` or
        ``holder.set_input``. Values written through ``put_in_cache`` are
        excluded from input export and reform replay.

        Raises ``ReadOnlySimulationError`` for a read-only simulation's
        holder (see ``Simulation.make_read_only``).
        """
        refuse_on_read_only(getattr(self, "simulation", None), "set_input")

        period = _input_period(self.variable, period)
        if self.variable.is_neutralized:
            warning_message = f"You cannot set a value for the variable {self.variable.name}, as it has been neutralized. The value you provided ({array}) will be ignored."
            return warnings.warn(warning_message, Warning)
        array = parse_boolean_input(self.variable, period, array)
        if self.variable.value_type in (float, int) and isinstance(array, str):
            array = tools.eval_expression(array)
        values = numpy.asarray(array)
        self._raise_if_input_contains_nan(values)
        _check_input_length(self.variable, values, self.population.count, period)
        simulation = getattr(self, "simulation", None)

        def invalidate() -> None:
            if simulation is None:
                return
            # On a branch, drop what may have been calculated from the value
            # this input replaces (see ``Simulation.set_input``), unless it
            # replaces the same input. Either way the branch stops reading
            # macro-cache files, which are keyed by branch name and period,
            # not by inputs: a file for its name (written by this branch, or
            # by another simulation's branch of the same name) may hold values
            # calculated without this input, even before the branch read any.
            if getattr(simulation, "parent_branch", None) is None:
                simulation._drop_values_that_may_depend_on(self.variable.name, period)
            else:
                simulation.macro_cache_read = False
                if not self._input_unchanged(period, array, branch_name):
                    simulation._drop_values_that_may_depend_on(
                        self.variable.name, period
                    )
            # A calculation running meanwhile looks for inputs set for its own
            # period (``Simulation._cache_result``).
            simulation._inputs_set += 1

        if simulation is not None:
            if not hasattr(simulation, "_user_input_keys"):
                simulation._user_input_keys = set()
            if not hasattr(simulation, "_user_input_contexts"):
                simulation._user_input_contexts = []
            simulation._user_input_contexts.append(branch_name)
        try:
            from policyengine_core.holders.helpers import (
                PERIOD_HANDLERS,
                _drop_calculated_over_own_period,
            )

            if (
                self.variable.set_input
                and period.unit != self.variable.definition_period
            ):
                if self.variable.set_input in PERIOD_HANDLERS:
                    return self.variable.set_input(
                        self, period, array, before_store=invalidate
                    )
                invalidate()
                started = getattr(simulation, "_calculations_started", 0)
                try:
                    return self.variable.set_input(self, period, array)
                finally:
                    if (
                        simulation is not None
                        and simulation._calculations_started != started
                    ):
                        # The handler calculated, maybe between its stores,
                        # from inputs it had not yet replaced (also if it
                        # then failed: the inputs it stored stay).
                        simulation._drop_values_that_may_depend_on(
                            self.variable.name, period
                        )
            # Refuse a bad value before anything changes. Countries replace
            # ``_set``, so it takes the same arguments as ever.
            value = self._to_array(array, validate_nan=True)
            if self.variable.definition_period != periods.ETERNITY:
                check_storable(branch_name, period)
            invalidate()
            self._set(period, value, branch_name, validate_nan=True)
            if self.variable.definition_period != periods.ETERNITY:
                _drop_calculated_over_own_period(self, period, branch_name)
        finally:
            if simulation is not None:
                simulation._user_input_contexts.pop()

    def _raise_if_input_contains_nan(self, value: ArrayLike) -> None:
        if self.variable.value_type not in (float, int):
            return
        value = numpy.asarray(value)
        try:
            if value.dtype.kind in ("O", "S", "U"):
                value = value.astype(float)
            contains_nan = numpy.isnan(value).any()
        except (TypeError, ValueError):
            return
        if contains_nan:
            raise ValueError(
                f'Unable to set value for variable "{self.variable.name}", as the input contains NaN values.'
            )

    def _to_array(
        self, value: Any, validate_nan: bool = False, *, divide: bool = False
    ) -> numpy.ndarray:
        if validate_nan and self.variable.value_type is bool:
            value = self.variable.parse_boolean_input(value)
        if not isinstance(value, numpy.ndarray):
            value = numpy.asarray(value)
        if value.ndim == 0:
            # 0-dim arrays are casted to scalar when they interact with float. We don't want that.
            value = value.reshape(1)
        _check_input_length(self.variable, value, self.population.count)
        if validate_nan:
            self._raise_if_input_contains_nan(value)
        if self.variable.value_type == Enum:
            original_value = value
            value = self.variable.possible_values.encode(value)
            if value.shape != original_value.shape:
                value = self.variable.possible_values.encode(original_value.astype("O"))
        # Keep float32 totals identifiable when replaying a calculated sum.
        wide = divide and (
            self.variable.value_type is int
            or (self.variable.value_type is float and value.dtype != numpy.float32)
        )
        dtype = numpy.float64 if wide else self.variable.dtype
        if value.dtype != dtype:
            try:
                value = value.astype(dtype)
            except ValueError:
                raise ValueError(
                    f'Unable to set value "{value}" for variable "{self.variable.name}", as the variable dtype "{self.variable.dtype}" does not match the value dtype "{value.dtype}".'
                )
        if validate_nan:
            self._raise_if_input_contains_nan(value)
        return value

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
        user_input_contexts = (
            None if derived else getattr(simulation, "_user_input_contexts", None)
        )
        # A value is an input when stored while ``set_input`` runs, unless the
        # caller says otherwise: ``put_in_cache`` stores calculated values,
        # including those a custom ``set_input`` handler calculates.
        if is_input is None:
            is_input = bool(user_input_contexts)
        if is_input and user_input_contexts and branch_name == "default":
            branch_name = user_input_contexts[-1]
        value = self._to_array(value, validate_nan=validate_nan)
        if self.variable.definition_period != periods.ETERNITY:
            if period is None:
                raise ValueError(
                    "A period must be specified to set values, except for variables with periods.ETERNITY as as period_definition."
                )

        recorder = getattr(simulation, "_dependency_recorder", None)
        previous = None if recorder is None else self._stored_value(period, branch_name)
        should_store_on_disk = (
            self._on_disk_storable
            # numpy.save cannot serialize the mask.
            and not isinstance(value, numpy.ma.MaskedArray)
            and self._memory_storage.get(period, branch_name) is None
            and psutil.virtual_memory().percent  # If there is already a value in memory, replace it and don't put a new value in the disk storage
            >= self.simulation.memory_config.max_memory_occupation_pc
        )

        stored_period = (
            self._storage_period(period)
            if is_input
            or hasattr(self, "_user_input_storage")
            or (not derived and getattr(simulation, "_user_input_keys", None))
            else None
        )
        if stored_period is not None:
            self._seed_input_storage(stored_period, branch_name)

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
            if self._conversion_inputs:
                self._conversion_inputs -= {(branch_name, str(stored_period), tier)}
            self._record_input_storage(
                stored_period, branch_name, tier, is_input=is_input
            )
        if not derived and simulation is not None:
            from policyengine_core.simulations.simulation import _note_input_change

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
                self, period, branch_name, value, previous, is_input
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

        ``derived`` marks a value the simulation calculated rather than took
        as input: a formula result, a carried, uprated or default value, a
        twelfth of a yearly flow cached at a month by ``calculate_divide``,
        or a sum over several sub-periods cached by ``calculate_add``.
        Auto-carry-over never carries such a value into another period (see
        ``is_derived``). The mark is stored with the value, for the (branch,
        period) key written, and any later write to that key replaces it.

        A derived value never replaces an input that ``get_array(period,
        branch_name)`` reads: the input is kept and nothing is stored.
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
        """Return a new array of the appropriate length for the entity, filled with the variable default values."""
        return self.variable.default_array(self.population.count)
