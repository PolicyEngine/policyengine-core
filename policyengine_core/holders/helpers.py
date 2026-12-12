import logging
from collections.abc import Iterator
from math import copysign, inf, isfinite, isnan, ldexp
from typing import List

import numpy
from numpy.typing import ArrayLike

from policyengine_core import periods
from policyengine_core.data_storage import InMemoryStorage, OnDiskStorage
from policyengine_core.data_storage.store_history import _period_from_storage_key
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders.holder import (
    Float32InputAllocationKey,
    Float32InputRetry,
    Holder,
)
from policyengine_core.periods import Period

log = logging.getLogger(__name__)

_Float32Value = float | numpy.floating | numpy.integer


def get_input_branch(holder: Holder) -> str:
    simulation = getattr(holder, "simulation", None)
    user_input_contexts = getattr(simulation, "_user_input_contexts", None)
    if user_input_contexts:
        return user_input_contexts[-1]
    return "default"


def get_stored_array(holder: Holder, period: Period, branch_name: str) -> ArrayLike:
    return holder._get_array_from_storage(period, branch_name)


def _input_slot(holder: Holder, period: Period) -> Period:
    return holder._storage_period(period)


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
    period = _input_slot(holder, period)
    if (holder.variable.name, branch_name, period) not in input_keys:
        return False
    holder._seed_input_storage(period, branch_name)
    return holder._stores_user_input(period, branch_name, storage_name)


def get_stored_input(holder: Holder, period: Period, branch_name: str) -> ArrayLike:
    """The supplied input under this exact branch, preferring memory to disk.

    A surviving disk input is still known when a non-input memory cache
    hides it; overlap cleanup removes that cache after the helper succeeds.
    """
    for _, storage in _input_storages(holder, period, branch_name):
        value = storage.get(period, branch_name)
        if value is not None:
            return value
    return None


def _input_storages(
    holder: Holder, period: Period, branch_name: str
) -> Iterator[tuple[str, InMemoryStorage | OnDiskStorage]]:
    # Check input status before reading so a branch need not copy a shared
    # calculated value about to be replaced.
    for storage_name, storage in (
        ("memory", holder._memory_storage),
        ("disk", holder._disk_storage),
    ):
        if storage is not None and _is_input(holder, period, branch_name, storage_name):
            yield storage_name, storage


def _stored_input_number(
    holder: Holder, period: Period, branch_name: str
) -> int | None:
    for storage_name, storage in _input_storages(holder, period, branch_name):
        if storage.has(period, branch_name):
            return holder.stored_sequence_number_for_tier(
                period, branch_name, storage_name
            )
    return None


def _store_input(
    holder: Holder, period: Period, array: ArrayLike, branch_name: str
) -> int:
    """Store ``array`` as the input for ``period``, replacing any value the
    simulation calculated for it.

    The value is added to the simulation's record of inputs even when the
    helper is called directly instead of through ``Holder.set_input``, and
    ``calculate``'s fast cache drops the value it held for the period. Return
    the sequence number assigned to this write.
    Raises ``ReadOnlySimulationError`` for a read-only simulation's holder.
    """
    simulation = getattr(holder, "simulation", None)
    refuse_on_read_only(simulation, "set_input")
    input_keys = getattr(simulation, "_user_input_keys", None)
    # Let the holder normalize and record the supplied-input tier, including
    # direct helper calls. Keep a legacy holder without an input record in
    # that mode for the whole call, rather than creating a partial record.
    return holder._set(period, array, branch_name, is_input=input_keys is not None)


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
    that overlap ``period``, once an input is set for ``period``, one of the
    variable's own periods (policyengine-core#579).

    ``calculate`` adds up a monthly flow over a year, or divides a yearly
    flow into a month, and caches the result at that period. The value the
    input replaced went into it, so it is out of date, and ``calculate``
    would return it instead of adding up or dividing the input. The rule is
    the one the ``set_input`` helpers follow (``_drop_calculated_overlapping``),
    applied to an input that needs no helper. Inputs are kept.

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


def set_input_dispatch_by_period(holder: Holder, period: Period, array: ArrayLike):
    """This function can be declared as a ``set_input`` attribute of a variable.

    In this case, the variable will accept inputs on larger periods that its definition period, and the value for the larger period will be applied to all its subperiods.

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
    array = holder._to_array(array, validate_nan=True)

    period_size = period.size
    period_unit = period.unit

    if holder.variable.definition_period == periods.MONTH:
        cached_period_unit = periods.MONTH
    elif holder.variable.definition_period == periods.YEAR:
        cached_period_unit = periods.YEAR
    else:
        raise ValueError(
            "set_input_dispatch_by_period can be used only for yearly or monthly variables."
        )

    after_instant = period.start.offset(period_size, period_unit)

    # Store the input data, skipping the sub-periods that already have an input
    branch_name = get_input_branch(holder)
    sub_period = period.start.period(cached_period_unit)
    while sub_period.start < after_instant:
        existing_input = get_stored_input(holder, sub_period, branch_name)
        if existing_input is None:
            _store_input(holder, sub_period, array, branch_name)
        else:
            # The input of the current sub-period is applied to the next
            # ones (see the docstring).
            array = existing_input
        sub_period = sub_period.offset(1)
    _drop_calculated_overlapping(holder, period, branch_name)


def _float32_units(value: _Float32Value) -> int | float:
    # Every finite float32 is an integer multiple of the smallest subnormal.
    return int(ldexp(value, 149)) if isfinite(value) else float(value)


def _round_float32_units(units: float, divisor: int) -> float:
    if not isinstance(units, int):
        return units  # An infinity or NaN from a nonfinite stored value.
    magnitude = abs(units)
    shift = max(0, (magnitude // divisor).bit_length() - 24)
    quantum = divisor << shift
    significand, remainder = divmod(magnitude, quantum)
    if 2 * remainder > quantum or (2 * remainder == quantum and significand % 2):
        significand += 1
    rounded = ldexp(significand, shift - 149)
    if rounded >= 2.0**128:
        rounded = inf
    return -rounded if units < 0 else rounded


def _divide_float32_without_known_inputs(
    array: numpy.ndarray, missing: int
) -> tuple[numpy.ndarray, dict[int, Float32InputRetry]]:
    # With one float32 numerator and an exactly representable period count,
    # NumPy can round the quotient directly to float32.
    share = array / numpy.float32(missing)
    # Multiplying a float32 share by the period count (bounded by the
    # calendar) is exact in float64. Compare only after rounding the total.
    stored = numpy.asarray(share, dtype=numpy.float64) * missing
    with numpy.errstate(over="ignore"):
        changed = numpy.asarray(array) != stored.astype(numpy.float32)
    changed &= ~numpy.ma.getmask(share)
    retries = {
        int(index): (
            float(array.flat[index]),
            _float32_units(share.flat[index]) * missing,
            float(share.flat[index]),
        )
        for index in numpy.flatnonzero(changed)
    }
    return share, retries


def _float32_input_mask(
    array: numpy.ndarray, known_inputs: dict[Period, numpy.ndarray]
) -> numpy.ndarray:
    mask = numpy.ma.getmaskarray(array)
    for value in known_inputs.values():
        mask = mask | numpy.broadcast_to(numpy.ma.getmask(value), array.shape)
    return mask


def _float32_share(
    value: _Float32Value, terms: list[_Float32Value], remainder: float, missing: int
) -> float:
    if (
        remainder == 0
        and value == 0
        and copysign(1, value) < 0
        and all(term == 0 and copysign(1, term) > 0 for term in terms)
    ):
        return -0.0
    return _round_float32_units(remainder, missing)


def _matches_float32_retry(
    value: _Float32Value,
    total: float,
    terms: list[_Float32Value],
    allocated_indices: list[int],
    retry: Float32InputRetry | None,
) -> bool | numpy.bool_:
    if retry is None:
        return False
    previous_value, previous_total, previous_share = retry
    return (
        value == previous_value
        and total == previous_total
        and all(terms[entry] == previous_share for entry in allocated_indices)
    )


def _divide_float32_input(
    array: numpy.ndarray,
    known_inputs: dict[Period, numpy.ndarray],
    missing: int,
    previous_allocation: tuple[frozenset[Period], dict[int, Float32InputRetry]],
) -> tuple[
    numpy.ndarray,
    bool | numpy.bool_ | numpy.ma.MaskedArray,
    dict[int, Float32InputRetry],
]:
    """Return the share or rounded total, consistency, and any retry records."""
    if missing and not known_inputs:
        share, retries = _divide_float32_without_known_inputs(array, missing)
        return share, True, retries

    result = array.copy()
    data = numpy.asarray(result)
    known = [numpy.broadcast_to(value, array.shape) for value in known_inputs.values()]
    allocated_periods, retry_values = previous_allocation
    allocated_indices = [
        index
        for index, period in enumerate(known_inputs)
        if period in allocated_periods
    ]
    masked = isinstance(result, numpy.ma.MaskedArray)
    mask = (
        _float32_input_mask(array, known_inputs)
        if masked
        else numpy.zeros(array.shape, dtype=bool)
    )

    matches = numpy.ones(array.shape, dtype=bool)
    retries = {}
    # Each known value and the mask have been broadcast to the request shape.
    for index, (value, skip, *terms) in enumerate(
        zip(
            numpy.asarray(array).flat,
            mask.flat,
            *(value.flat for value in known),
            strict=True,
        )
    ):
        if skip:
            continue
        total = sum(map(_float32_units, terms))
        if missing:
            remainder = _float32_units(value) - total
            if masked and not isfinite(remainder):
                mask.flat[index] = True
                continue
            share = _float32_share(value, terms, remainder, missing)
            data.flat[index] = share
            stored = total + _float32_units(share) * missing
            if not isnan(stored) and _round_float32_units(stored, 1) != value:
                retries[index] = (float(value), stored, share)
        else:
            rounded = _round_float32_units(total, 1)
            data.flat[index] = rounded
            matches.flat[index] = value == rounded or _matches_float32_retry(
                value, total, terms, allocated_indices, retry_values.get(index)
            )
    if masked:
        result.mask = mask
        matches = numpy.ma.array(matches, mask=mask, copy=False)
    return result, matches.all(), retries


def _divide_subperiods(period: Period, unit: str) -> Iterator[Period]:
    after_instant = period.start.offset(period.size, period.unit)
    sub_period = period.start.period(unit)
    while sub_period.start < after_instant:
        yield sub_period
        sub_period = sub_period.offset(1)


def _divide_input(
    holder: Holder, subperiods: Iterator[Period], array: numpy.ndarray, branch_name: str
) -> numpy.ndarray | None:
    remaining = array.copy()
    missing = []
    for sub_period in subperiods:
        existing_input = get_stored_input(holder, sub_period, branch_name)
        if existing_input is None:
            missing.append(sub_period)
        else:
            remaining -= existing_input
    if missing:
        share = remaining / len(missing)
        for sub_period in missing:
            _store_input(holder, sub_period, share, branch_name)
    elif not (remaining == 0).all():
        return array - remaining
    return None


def _get_float32_retry(
    holder: Holder, key: Float32InputAllocationKey
) -> tuple[frozenset[Period], dict[int, Float32InputRetry]]:
    allocations = getattr(holder, "float32_input_allocations", {})
    numbers, allocated, retries = allocations.get(key, ({}, frozenset(), {}))
    branch_name, _, _ = key
    if any(
        _stored_input_number(holder, slot, branch_name) != number
        for slot, number in numbers.items()
    ):
        return frozenset(), {}
    return allocated, retries


def _store_float32_shares(
    holder: Holder,
    key: Float32InputAllocationKey,
    missing: list[tuple[Period, Period]],
    share: numpy.ndarray,
    retries: dict[int, Float32InputRetry],
) -> None:
    branch_name, slots, _ = key
    numbers = {}
    allocated = frozenset(slot for _, slot in missing)
    if retries:
        for slot in slots:
            if slot not in allocated:
                number = _stored_input_number(holder, slot, branch_name)
                if number is not None:
                    numbers[slot] = number
    for sub_period, slot in missing:
        number = _store_input(holder, sub_period, share, branch_name)
        if retries:
            numbers[slot] = number
    if retries:
        # Publish only after every share is stored. Clones can share this
        # record because later allocations and cache replay replace it.
        allocations = getattr(holder, "float32_input_allocations", {})
        holder.float32_input_allocations = allocations | {
            key: (numbers, allocated, retries)
        }


def _divide_float32_periods(
    holder: Holder, subperiods: Iterator[Period], array: numpy.ndarray, branch_name: str
) -> numpy.ndarray | None:
    slots = []
    known_inputs = {}
    missing = []
    for sub_period in subperiods:
        slot = _input_slot(holder, sub_period)
        slots.append(slot)
        existing_input = get_stored_input(holder, sub_period, branch_name)
        if existing_input is None:
            missing.append((sub_period, slot))
        else:
            known_inputs[slot] = existing_input

    key = (branch_name, tuple(slots), array.shape)
    previous = (frozenset(), {}) if missing else _get_float32_retry(holder, key)
    result, consistent, retries = _divide_float32_input(
        array, known_inputs, len(missing), previous
    )
    if missing:
        _store_float32_shares(holder, key, missing, result, retries)
    elif not consistent:
        return result
    return None


def set_input_divide_by_period(holder: Holder, period: Period, array: ArrayLike):
    """This function can be declared as a ``set_input`` attribute of a variable.

    In this case, the variable will accept inputs on larger periods that its definition period, and the value for the larger period will be divided between its subperiods.

    Sub-periods that already have an input keep it, and what is left of the
    value is divided between the others. Only inputs count as already known.
    For float32 inputs, an exact remainder is divided and rounded to float32
    for storage. If every sub-period already has an input, the total is
    checked after rounding to float32. A repeated total also succeeds when
    it still matches the allocation in the same elementary storage slots.
    A sub-period whose value the simulation calculated (a formula result, or
    a default, carried-over or uprated value) takes its share of the new
    input like a sub-period with no value, so the result does not depend on
    what was calculated before the input was set.

    To read more about ``set_input`` attributes, check the `documentation <https://openfisca.org/doc/coding-the-legislation/35_periods.html#set-input-automatically-process-variable-inputs-defined-for-periods-not-matching-the-definition-period>`_.
    """
    # Before anything is dropped or stored (see ``Simulation.make_read_only``).
    refuse_on_read_only(getattr(holder, "simulation", None), "set_input")
    if not isinstance(array, numpy.ndarray):
        array = numpy.array(array)
    array = holder._to_array(array, validate_nan=True)
    if holder.variable.definition_period == periods.MONTH:
        cached_period_unit = periods.MONTH
    elif holder.variable.definition_period == periods.YEAR:
        cached_period_unit = periods.YEAR
    else:
        raise ValueError(
            "set_input_divide_by_period can be used only for yearly or monthly variables."
        )

    subperiods = _divide_subperiods(period, cached_period_unit)
    branch_name = get_input_branch(holder)
    if array.dtype == numpy.float32:
        total = _divide_float32_periods(holder, subperiods, array, branch_name)
    else:
        total = _divide_input(holder, subperiods, array, branch_name)
    if total is not None:
        raise ValueError(
            f"Inconsistent input: variable {holder.variable.name} has already been set for all months contained in period {period}, and value {array} provided for {period} doesn't match the total ({total}). This error may also be thrown if you try to call set_input twice for the same variable and period."
        )
    _drop_calculated_overlapping(holder, period, branch_name)
