import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from policyengine_core import periods
from policyengine_core.data_storage.store_history import _period_from_storage_key
from policyengine_core.errors import PeriodMismatchError
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders.holder import Holder, parse_boolean_input
from policyengine_core.periods import Period

if TYPE_CHECKING:
    from policyengine_core.variables import Variable

log = logging.getLogger(__name__)


def get_input_branch(holder: Holder) -> str:
    simulation = getattr(holder, "simulation", None)
    user_input_contexts = getattr(simulation, "_user_input_contexts", None)
    if user_input_contexts:
        return user_input_contexts[-1]
    return "default"


def get_stored_array(holder: Holder, period: Period, branch_name: str) -> ArrayLike:
    return holder._get_array_from_storage(period, branch_name)


def _is_input(
    holder: Holder, period: Period, branch_name: str, storage_name: str
) -> bool:
    """Whether the value stored for ``period`` under ``branch_name`` was set
    as an input, rather than calculated by the simulation (a formula result,
    or a default, carried-over or uprated value).

    Use the same supplied-input tier record as reform replay. A cache write
    can leave a registry entry behind or hide an input in another tier, and
    its carry-over mark (``derived=False``) does not make it a supplied input.
    A holder with no simulation, or a simulation with no record, keeps the
    legacy behavior: every stored value counts as an input there.
    """
    simulation = getattr(holder, "simulation", None)
    input_keys = getattr(simulation, "_user_input_keys", None)
    if input_keys is None:
        return True
    period = holder._storage_period(period)
    if (holder.variable.name, branch_name, period) not in input_keys:
        return False
    holder._seed_input_storage(period, branch_name)
    return holder._stores_user_input(period, branch_name, storage_name)


def get_stored_input(
    holder: Holder, period: Period, branch_name: str
) -> ArrayLike | None:
    """The supplied input under this exact branch, preferring memory to disk.

    A surviving disk input is still known when a non-input memory cache
    hides it; overlap cleanup removes that cache after the helper succeeds.
    """
    # Checked before reading, so that a calculated value a branch still
    # shares with its parent is not copied only to be replaced.
    for storage_name, storage in (
        ("memory", holder._memory_storage),
        ("disk", holder._disk_storage),
    ):
        if storage is not None and _is_input(holder, period, branch_name, storage_name):
            value = storage.get(period, branch_name)
            if value is not None:
                return value
    return None


def _store_input(
    holder: Holder, period: Period, array: ArrayLike, branch_name: str
) -> None:
    """Store ``array`` as the input for ``period``, replacing any value the
    simulation calculated for it.

    The value is added to the simulation's record of inputs even when the
    helper is called directly instead of through ``Holder.set_input``, and
    ``calculate``'s fast cache drops the value it held for the period.
    Raises ``ReadOnlySimulationError`` for a read-only simulation's holder.
    """
    simulation = getattr(holder, "simulation", None)
    refuse_on_read_only(simulation, "set_input")
    input_keys = getattr(simulation, "_user_input_keys", None)
    # Let the holder normalize and record the supplied-input tier, including
    # direct helper calls. Keep a legacy holder without an input record in
    # that mode for the whole call, rather than creating a partial record.
    holder._set(period, array, branch_name, is_input=input_keys is not None)


def _evict_fast_cache(holder: Holder, changed_periods, branch_name: str) -> None:
    """Drop ``calculate``'s fast-cache entries for the variable's
    ``changed_periods``, if the simulation reads ``branch_name``.

    The fast cache holds what this simulation's ``calculate`` returned; a
    value stored under a branch it does not read changes none of that.
    """
    simulation = getattr(holder, "simulation", None)
    fast_cache = getattr(simulation, "_fast_cache", None)
    if not fast_cache:
        return
    get_visible_branch_names = getattr(simulation, "_get_visible_branch_names", None)
    if (
        get_visible_branch_names is not None
        and branch_name not in get_visible_branch_names()
    ):
        return
    for changed_period in changed_periods:
        fast_cache.pop((holder.variable.name, changed_period), None)


def _branches_read_with(holder: Holder, branch_name: str) -> list[str]:
    """``branch_name`` and the branches whose values the holder's simulation
    reads when ``branch_name`` stores none: its ancestors, then ``default``.
    """
    simulation = getattr(holder, "simulation", None)
    get_visible_branch_names = getattr(simulation, "_get_visible_branch_names", None)
    if get_visible_branch_names is not None:
        visible_branch_names = get_visible_branch_names()
        if branch_name in visible_branch_names:
            return visible_branch_names
    return [branch_name]


def _drop_calculated_overlapping(
    holder: Holder, period: Period, branch_name: str
) -> None:
    """Drop what the simulation calculated for the variable over ``period``,
    once a helper has set inputs for its sub-periods.

    Besides the sub-periods the helper replaced, the simulation may hold
    values it calculated from them: ``calculate_add`` caches the sum of a
    variable over a longer period (a monthly variable's ``2013``), and
    ``calculate_divide`` a twelfth of a yearly variable at a month. Any such
    value for a period that overlaps ``period`` is out of date, and
    ``calculate`` would return it instead of adding up or dividing the
    input. Inputs are kept.

    This holder's storage is searched under ``branch_name`` and under the
    branches read with it (see ``_branches_read_with``): a branch starts with
    its own index of what its parent calculated, and reads those values
    until they are dropped. The simulation the branch was created from keeps
    its values.
    """
    branch_names = set(_branches_read_with(holder, branch_name))
    dropped_periods = set()
    # Memory keys are "{branch}:{period}"; branch names cannot contain ":".
    # Disk keys are "{branch}_{period}"; branch names can contain "_", but
    # period strings cannot, so the period follows the last "_".
    memory = holder._memory_storage
    for key in list(memory._arrays):
        stored_branch_name, period_string = key.split(":", 1)
        if _is_calculated_overlapping(
            holder, stored_branch_name, period_string, branch_names, period, "memory"
        ):
            del memory._arrays[key]
            dropped_periods.add(_period_from_storage_key(period_string))
    memory._stop_sharing_dropped_keys()
    memory._unmark_dropped_keys()
    memory._forget_dropped_numbers()
    disk = holder._disk_storage
    if disk is not None:
        for key in list(disk._files):
            stored_branch_name, period_string = key.rsplit("_", 1)
            if _is_calculated_overlapping(
                holder, stored_branch_name, period_string, branch_names, period, "disk"
            ):
                del disk._files[key]
                dropped_periods.add(_period_from_storage_key(period_string))
        disk._forget_dropped_keys()
    _evict_fast_cache(holder, dropped_periods, branch_name)


def _drop_calculated_over_own_period(
    holder: Holder, period: Period, branch_name: str
) -> None:
    """Drop what the simulation calculated for the variable over periods
    that overlap the variable's own periods covered by an input.

    ``calculate`` adds up a monthly flow over a year, or divides a yearly
    flow into a month, and caches the result at that period. The value the
    input replaced went into it, so it is out of date, and ``calculate``
    would return it instead of adding up or dividing the input. Inputs are kept.

    ``calculate``'s fast cache also drops what it holds for the variable at
    periods that overlap ``period``, ``period`` included, so an input set
    through the holder rather than ``Simulation.set_input`` is read back too.
    """
    _drop_calculated_overlapping(holder, period, branch_name)
    simulation = getattr(holder, "simulation", None)
    fast_cache = getattr(simulation, "_fast_cache", None)
    if not fast_cache:
        return
    name = holder.variable.name
    _evict_fast_cache(
        holder,
        [
            cached_period
            for cached_name, cached_period in list(fast_cache)
            if cached_name == name
            and isinstance(cached_period, Period)
            and cached_period.unit != periods.ETERNITY
            and _periods_overlap(cached_period, period)
        ],
        branch_name,
    )


def _periods_overlap(first: Period, second: Period) -> bool:
    """Compare extents even when a period ends beyond datetime's last date."""
    try:
        return not (first.start > second.stop or first.stop < second.start)
    except OverflowError:
        from policyengine_core.simulations.simulation import _end_order

        return first.start.date.toordinal() < _end_order(
            second
        ) and second.start.date.toordinal() < _end_order(first)


def _is_calculated_overlapping(
    holder: Holder,
    stored_branch_name: str,
    period_string: str,
    branch_names: set,
    period: Period,
    storage_name: str,
) -> bool:
    if stored_branch_name not in branch_names:
        return False
    try:
        stored_period = _period_from_storage_key(period_string)
    except ValueError:
        # Not a key ``put`` wrote (say, a file ``restore`` found).
        return False
    if stored_period.unit == periods.ETERNITY:
        return False
    if not _periods_overlap(stored_period, period):
        return False
    return not _is_input(holder, stored_period, stored_branch_name, storage_name)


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


def _check_one_value_each(holder: Holder, value: np.ndarray) -> None:
    """Refuse shapes that would spread one entity's amount over the others."""
    population = holder.population
    if value.shape != (population.count,):
        message = (
            f"{holder.variable.name} needs one value per {population.entity.key}, "
            f"got shape {value.shape}."
        )
        raise ValueError(message)


def set_input_dispatch_by_period(
    holder: Holder,
    period: Period,
    array: ArrayLike,
    *,
    before_store: Callable[[], None] = lambda: None,
) -> None:
    """This function can be declared as a ``set_input`` attribute of a variable.

    Copy across whole periods. A date or a span of months can select the period
    that starts there.

    Only inputs count as already known. A sub-period whose value the
    simulation calculated (a formula result, or a default, carried-over or
    uprated value) takes the new input like a sub-period with no value, so
    the result does not depend on what was calculated before the input was
    set.

    A sub-period that already has an input keeps it, and that input, not the
    value given for the larger period, is applied to the sub-periods after
    it that have none: with ``3`` set for March, setting ``7`` for the year
    gives ``7`` in January and February and ``3`` from March to December.
    The value of a stock known at some month holds for the rest of the
    period. (Setting the two inputs in the other order gives ``7`` in every
    month but March.)

    To read more about ``set_input`` attributes, check the `documentation <https://openfisca.org/doc/coding-the-legislation/35_periods.html#set-input-automatically-process-variable-inputs-defined-for-periods-not-matching-the-definition-period>`_.
    """
    # Before anything is dropped or stored (see ``Simulation.make_read_only``).
    refuse_on_read_only(getattr(holder, "simulation", None), "set_input")
    array = parse_boolean_input(holder.variable, period, array)
    array = holder._to_array(array, validate_nan=True)

    selected = _selected_input_period(holder.variable, period)
    stop = selected.stop
    before_store()

    # Store the input data, skipping the sub-periods that already have an input
    branch_name = get_input_branch(holder)
    sub_period = period.start.period(holder.variable.definition_period)
    while sub_period.start <= stop:
        existing_input = get_stored_input(holder, sub_period, branch_name)
        if existing_input is None:
            _store_input(holder, sub_period, array, branch_name)
        else:
            # The input of the current sub-period is applied to the next
            # ones (see the docstring).
            array = existing_input
        sub_period = sub_period.offset(1)
    _drop_calculated_over_own_period(holder, selected, branch_name)


def _matches_float_total(
    total: np.ndarray,
    known: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Allow storage rounding and replay of Core's own float32 sum."""
    matches = (lower <= total) & (total <= upper)
    if total.dtype == np.float32:
        matches |= total == known.astype(np.float32)
    return matches & np.isfinite(total)


def set_input_divide_by_period(
    holder: Holder,
    period: Period,
    array: ArrayLike,
    *,
    before_store: Callable[[], None] = lambda: None,
) -> None:
    """This function can be declared as a ``set_input`` attribute of a variable.

    Divide over whole periods. A date or a span of months can select the period
    that starts there.
    Integers need exact shares. Booleans count as zero or one after
    conversion. Use dispatch to repeat a flag.

    Sub-periods that already have an input keep it, and what is left of the
    value is divided between the others. Only inputs count as already known.
    A sub-period whose value the simulation calculated (a formula result, or
    a default, carried-over or uprated value) takes its share of the new
    input like a sub-period with no value, so the result does not depend on
    what was calculated before the input was set.

    To read more about ``set_input`` attributes, check the `documentation <https://openfisca.org/doc/coding-the-legislation/35_periods.html#set-input-automatically-process-variable-inputs-defined-for-periods-not-matching-the-definition-period>`_.
    """
    # Before anything is dropped or stored (see ``Simulation.make_read_only``).
    refuse_on_read_only(getattr(holder, "simulation", None), "set_input")
    array = parse_boolean_input(holder.variable, period, array)
    variable = holder.variable
    selected = _selected_input_period(variable, period)
    stop = selected.stop
    total = holder._to_array(array, validate_nan=True, divide=True)
    _check_one_value_each(holder, total)
    branch_name = get_input_branch(holder)
    known = np.zeros_like(total, dtype=np.float64)
    lower = upper = known
    sub_period = period.start.period(variable.definition_period)
    sub_periods_to_set = []
    while sub_period.start <= stop:
        existing_input = get_stored_input(holder, sub_period, branch_name)
        if existing_input is not None:
            value = np.asanyarray(existing_input, dtype=np.float64)
            _check_one_value_each(holder, value)
            known = known + value
            if variable.value_type is float:
                # At powers of two the two float32 neighbours are unequally
                # spaced. Take each midpoint in float64, including at zero.
                below = np.nextafter(value, -np.inf, dtype=np.float32)
                above = np.nextafter(value, np.inf, dtype=np.float32)
                lower = lower + (value + below) / 2
                upper = upper + (value + above) / 2
        else:
            sub_periods_to_set.append(sub_period)
        sub_period = sub_period.offset(1)

    remaining = total - known
    count = len(sub_periods_to_set)
    name, unit = variable.name, variable.definition_period
    share = remaining
    if count:
        # Cast once. A whole, representable share must recover the balance.
        with np.errstate(invalid="ignore"):
            share = (remaining / count).astype(variable.dtype)
        if variable.value_type in (int, bool):
            recovered = share.astype(np.float64) * count + known
            invalid = recovered != total
            if invalid.any():
                message = f"Cannot split {name} at {period} equally for {array}."
                raise PeriodMismatchError(
                    name, period, unit, message, input_index=int(invalid.argmax())
                )
        if isinstance(share, np.ma.MaskedArray):
            share = np.ma.masked_invalid(share)
    else:
        invalid = (
            ~_matches_float_total(total, known, lower, upper)
            if variable.value_type is float
            else remaining != 0
        )
        if invalid.any():
            message = f"Inconsistent input for {name} at {period}: {array} != {known}."
            raise PeriodMismatchError(
                name, period, unit, message, input_index=int(invalid.argmax())
            )
    before_store()
    for sub_period in sub_periods_to_set:
        _store_input(holder, sub_period, share, branch_name)
    _drop_calculated_over_own_period(holder, selected, branch_name)


PERIOD_HANDLERS = (set_input_dispatch_by_period, set_input_divide_by_period)
