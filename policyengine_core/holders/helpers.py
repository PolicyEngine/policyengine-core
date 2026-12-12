from __future__ import annotations

import logging
from bisect import bisect_left
from typing import TYPE_CHECKING

import numpy

from policyengine_core import periods
from policyengine_core.data_storage.joint_input import _JointInput
from policyengine_core.data_storage.store_history import _period_from_storage_key
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.periods import Period

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator
    from typing import NoReturn

    from numpy.typing import ArrayLike

    from policyengine_core.holders.holder import Holder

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
    holder: Holder, overlaps: Callable[[Period], bool], branch_name: str
) -> None:
    """Drop what the simulation calculated over periods matching ``overlaps``,
    once a helper has set inputs for its sub-periods.

    Besides the sub-periods the helper replaced, the simulation may hold
    values it calculated from them: ``calculate_add`` caches the sum of a
    variable over a longer period (a monthly variable's ``2013``), and
    ``calculate_divide`` a twelfth of a yearly variable at a month. Any such
    value for a period that overlaps a changed period is out of date, and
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
            holder, stored_branch_name, period_string, branch_names, overlaps, "memory"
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
                holder,
                stored_branch_name,
                period_string,
                branch_names,
                overlaps,
                "disk",
            ):
                del disk._files[key]
                dropped_periods.add(_period_from_storage_key(period_string))
        disk._forget_dropped_keys()
    _evict_fast_cache(holder, dropped_periods, branch_name)


def _drop_calculated_over_own_periods(
    holder: Holder, changed_periods: Collection[Period], branch_name: str
) -> None:
    """Drop what the simulation calculated for periods that overlap the
    changed inputs, each at one of the variable's own periods.

    ``calculate`` adds up a monthly flow over a year, or divides a yearly
    flow into a month, and caches the result at that period. The value the
    input replaced went into it, so it is out of date, and ``calculate``
    would return it instead of adding up or dividing the input. The rule is
    the one the ``set_input`` helpers follow (``_drop_calculated_overlapping``),
    applied to an input that needs no helper. Inputs are kept.

    ``calculate``'s fast cache also drops what it holds for the variable at
    periods that overlap a changed period, so an input set
    through the holder rather than ``Simulation.set_input`` is read back too.
    """
    overlaps = _overlaps_any(changed_periods)
    _drop_calculated_overlapping(holder, overlaps, branch_name)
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
            and overlaps(cached_period)
        ],
        branch_name,
    )


def _drop_calculated_over_own_period(
    holder: Holder,
    period: Period,
    branch_name: str,
    written_periods: list[Period] | None = None,
) -> None:
    if written_periods is None:
        _drop_calculated_over_own_periods(holder, (period,), branch_name)
    else:
        written_periods.append(period)


def _overlaps_any(changed_periods: Collection[Period]) -> Callable[[Period], bool]:
    """Index the union of changed dates for the storage and cache scans."""
    if len(changed_periods) == 1:
        changed = next(iter(changed_periods))
        return lambda period: _periods_overlap(period, changed)

    end_order = _period_end_order()
    extents = sorted(
        (period.start.date.toordinal(), end_order(period)) for period in changed_periods
    )
    # Consecutive elementary periods collapse to a single extent. Keep gaps
    # so an unrelated calculation between two allocations remains cached.
    union: list[tuple[int, float]] = []
    for start, end in extents:
        if union and start <= union[-1][1]:
            previous_start, previous_end = union[-1]
            union[-1] = (previous_start, max(previous_end, end))
        else:
            union.append((start, end))
    starts = [start for start, _ in union]

    def overlaps(period: Period) -> bool:
        index = bisect_left(starts, end_order(period)) - 1
        return index >= 0 and period.start.date.toordinal() < union[index][1]

    return overlaps


def _periods_overlap(first: Period, second: Period) -> bool:
    """Compare extents even when a period ends beyond datetime's last date."""
    try:
        return not (first.start > second.stop or first.stop < second.start)
    except OverflowError:
        end_order = _period_end_order()
        return first.start.date.toordinal() < end_order(
            second
        ) and second.start.date.toordinal() < end_order(first)


def _period_end_order() -> Callable[[Period], float]:
    from policyengine_core.simulations.simulation import _end_order

    return _end_order


def _is_calculated_overlapping(
    holder: Holder,
    stored_branch_name: str,
    period_string: str,
    branch_names: set,
    overlaps: Callable[[Period], bool],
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
    if not overlaps(stored_period):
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
    _drop_calculated_overlapping(holder, _overlaps_any((period,)), branch_name)


def set_input_divide_by_period(holder: Holder, period: Period, array: ArrayLike):
    """This function can be declared as a ``set_input`` attribute of a variable.

    In this case, the variable will accept inputs on larger periods that its definition period, and the value for the larger period will be divided between its subperiods.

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
    if not isinstance(array, numpy.ndarray):
        array = numpy.array(array)
    array = numpy.asanyarray(holder._to_array(array, validate_nan=True))

    if holder.variable.definition_period == periods.MONTH:
        cached_period_unit = periods.MONTH
    elif holder.variable.definition_period == periods.YEAR:
        cached_period_unit = periods.YEAR
    else:
        raise ValueError(
            "set_input_divide_by_period can be used only for yearly or monthly variables."
        )

    branch_name = get_input_branch(holder)
    remaining, vacant = _divide_balance(
        holder, period, cached_period_unit, array, branch_name
    )

    if _is_partial_input(array) or any(map(_is_partial_input, vacant.values())):
        divided = _divide_partial_inputs(
            holder.variable.name, period, array, remaining, vacant
        )
    else:
        divided = _divide_full_inputs(
            holder.variable.name,
            period,
            array,
            remaining.astype(array.dtype, copy=False),
            vacant,
        )
    for bucket, value in divided:
        _store_input(holder, bucket, value, branch_name)
    _drop_calculated_overlapping(holder, _overlaps_any((period,)), branch_name)


def _divide_balance(
    holder: Holder,
    period: Period,
    bucket_unit: str,
    array: numpy.ndarray,
    branch_name: str,
) -> tuple[numpy.ndarray, dict[Period, ArrayLike | None]]:
    """Subtract stored rows and keep only the slots with vacancies."""
    incoming_partial = _is_partial_input(array)
    supplied = _supplied_rows(array)
    data = numpy.ma.getdata(array) if incoming_partial else array
    # The difference of int32 inputs can exceed int32 even when each share
    # fits. The dense path casts back before applying its existing split.
    remaining = data.astype(numpy.int64) if data.dtype == numpy.int32 else data.copy()
    vacant = {}
    after_instant = period.start.offset(period.size, period.unit)
    bucket = period.start.period(bucket_unit)
    while bucket.start < after_instant:
        value = get_stored_input(holder, bucket, branch_name)
        partial = _is_partial_input(value)
        if value is None or partial:
            vacant[bucket] = value
        if value is not None:
            if partial or incoming_partial:
                numpy.subtract(
                    remaining,
                    numpy.ma.getdata(value),
                    out=remaining,
                    where=supplied & _supplied_rows(value),
                )
            else:
                remaining -= value
        bucket = bucket.offset(1)
    return remaining, vacant


def _divide_full_inputs(
    variable_name: str,
    period: Period,
    array: numpy.ndarray,
    remaining: numpy.ndarray,
    vacant: dict[Period, ArrayLike | None],
) -> Iterator[tuple[Period, numpy.ndarray]]:
    if vacant:
        divided_array = remaining / len(vacant)
        for sub_period in vacant:
            yield sub_period, divided_array
    elif not (remaining == 0).all():
        _raise_inconsistent_divide(variable_name, period, array, remaining)


def _is_partial_input(value: ArrayLike | None) -> bool:
    return numpy.ma.isMaskedArray(value) and isinstance(value, _JointInput)


def _supplied_rows(value: ArrayLike | None) -> numpy.ndarray | bool:
    if isinstance(value, _JointInput):
        return ~numpy.ma.getmaskarray(value)
    return value is not None


def _divide_partial_inputs(
    variable_name: str,
    period: Period,
    array: numpy.ndarray,
    remaining: numpy.ndarray,
    vacant: dict[Period, ArrayLike | None],
) -> Iterator[tuple[Period, numpy.ndarray]]:
    """Divide each supplied row's remainder over its vacant periods."""
    supplied = _supplied_rows(array)
    data = numpy.ma.getdata(array)
    vacancies = numpy.zeros(array.shape, dtype=numpy.intp)
    for value in vacant.values():
        vacancies += numpy.logical_not(_supplied_rows(value))
    if numpy.any(supplied & (vacancies == 0) & (remaining != 0)):
        _raise_inconsistent_divide(variable_name, period, data, remaining)

    divisors = numpy.maximum(vacancies, 1)
    extras = None
    if numpy.issubdtype(data.dtype, numpy.integer):
        share, extras = numpy.divmod(remaining, divisors)
        bounds = numpy.iinfo(data.dtype)
        if numpy.any(
            supplied & ((share < bounds.min) | (share + (extras > 0) > bounds.max))
        ):
            message = (
                f"Inconsistent input: variable {variable_name} cannot store "
                f"the remaining amounts for {period} in {data.dtype}."
            )
            raise ValueError(message)
    else:
        share = remaining / divisors

    for sub_period, existing in vacant.items():
        known = _supplied_rows(existing)
        fill = numpy.logical_and(supplied, numpy.logical_not(known))
        if not numpy.any(fill):
            continue
        value = (
            numpy.zeros_like(data)
            if existing is None
            else numpy.ma.getdata(existing).copy()
        )
        if extras is None:
            numpy.copyto(value, share, where=fill, casting="unsafe")
        else:
            # As in the joint allocator, the first vacant periods get the
            # extra units, including when the quotient is negative.
            extra = fill & (extras > 0)
            numpy.copyto(value, share + extra, where=fill, casting="unsafe")
            extras -= extra
        missing = numpy.logical_not(known | fill)
        yield sub_period, _JointInput(value, mask=missing) if missing.any() else value


def _raise_inconsistent_divide(
    variable_name: str,
    period: Period,
    array: numpy.ndarray,
    remaining: numpy.ndarray,
) -> NoReturn:
    raise ValueError(
        f"Inconsistent input: variable {variable_name} has already been set for all months contained in period {period}, and value {array} provided for {period} doesn't match the total ({array - remaining}). This error may also be thrown if you try to call set_input twice for the same variable and period."
    )
