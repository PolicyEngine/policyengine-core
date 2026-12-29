"""Set inputs that different records gave for different periods."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from policyengine_core import periods
from policyengine_core.data_storage.store_history import next_sequence_number
from policyengine_core.errors import PeriodMismatchError, SituationParsingError
from policyengine_core.holders.helpers import (
    PERIOD_HANDLERS,
    _drop_calculated_over_own_period,
    _store_input,
    get_input_branch,
    get_stored_array,
    get_stored_input,
)
from policyengine_core.holders.holder import _selected_input_period
from policyengine_core.holders.partial_inputs import (
    left_out_is_calculated,
    takes_partial_input,
)
from policyengine_core.parameters import get_parameter
from policyengine_core.populations import GroupPopulation, Population
from policyengine_core.simulations._input_periods import _uprating_index_value

if TYPE_CHECKING:
    from policyengine_core.holders.holder import Holder
    from policyengine_core.periods import Period
    from policyengine_core.simulations._builder_entities import _BuilderState
    from policyengine_core.variables import Variable


class _Joined(NamedTuple):
    """Hold one period's values, and which rows have a value of their own."""

    values: np.ndarray
    own: np.ndarray


def set_mixed_inputs(
    builder: _BuilderState, holder: Holder, ordered: list[Period], stride: int
) -> bool:
    """Set the variable's inputs if records gave it for different periods.

    Return False, and set nothing, when they all gave the same periods, or none
    longer or shorter than the variable's own, or when nothing can calculate
    from them: the variable is neutralized, or its population is in no
    simulation.

    A ``set_input`` helper takes a month with an array as known for every row.
    So each group of rows with the same periods is set on a copy of the
    population, as if the group were alone, and only the group's own rows are
    taken from it. A copy holds every variable, because a country can record
    more about an input than its value. The copy's simulation is the real one,
    which doesn't see what is stored on the copy: a helper that reads or sets
    another variable should do so through ``holder.population``.
    """
    population, variable = holder.population, holder.variable
    if holder.simulation is None or variable.is_neutralized:
        return False
    if all(
        (when.unit, when.size) == (variable.definition_period, 1) for when in ordered
    ):
        return False  # No helper runs, so no row's value reaches another's.
    # The formula calculates a record for each period it doesn't give. Each
    # record's own periods are known below, so ``null`` needs no refusal.
    partial = takes_partial_input(variable) and left_out_is_calculated(
        population.entity
    )
    rows = _rows_by_period(builder, variable, stride, partial=partial)
    if rows and not partial:
        _refuse_null(builder, population, variable)
    joined: dict[tuple[str, str, Period], _Joined] = {}
    for keys, positions in _positions_by_periods(
        rows, population.count, stride
    ).items():
        given = [
            when
            for when in ordered
            if str(when) in keys
            and (variable.end is None or when.start.date <= variable.end)
        ]
        members = (
            (population.members,) if isinstance(population, GroupPopulation) else ()
        )
        alone = population.clone(holder.simulation, *members, share_arrays=True)
        # The other rows repeat one of the group's, in what they give and in what
        # they already hold, so none adds an error.
        source = np.full(population.count, positions[0])
        source[positions] = positions
        # Numbered after the copy is made, so it doesn't list what a handler
        # calculated on the simulation itself for an earlier group.
        before = next_sequence_number()
        try:
            _repeat_stored_inputs(alone.get_holder(variable.name), source)
            began = next_sequence_number()
            _set_rows(alone.get_holder(variable.name), builder, given, source, stride)
        finally:
            # What the copy stored was never the simulation's. Without this, an
            # input set later would look like a replacement for it.
            for name, _, when in alone.stored_after(before):
                holder.simulation.forget_store(name, when, before)
        _join_rows(population, alone, began, positions, joined)
    _hold_earlier_values(holder, ordered, joined)

    for (name, branch, when), (values, own) in joined.items():
        target = population.get_holder(name)
        _store_input(target, when, values, branch)
        if target.variable.definition_period != periods.ETERNITY:
            _drop_calculated_over_own_period(target, when, branch)
        if partial and name == variable.name:
            # The formula calculates the rows that gave nothing for this period,
            # as it would if each were alone.
            target.mark_supplied(when, own, branch)
    return bool(rows)


def supplied_records(
    builder: _BuilderState,
    variable: Variable,
    period: Period | None,
    values: np.ndarray,
) -> np.ndarray | None:
    """Mark the records that supply ``values``; ``None`` when all of them do.

    A record that gives ``null`` doesn't, nor does one the situation leaves out
    where ``left_out_is_calculated``. The formula calculates those, or without
    one they keep the default.
    """
    if period is None:
        return None
    # An axis's variable holds a copy of the records for each point on the
    # axes; the situation's records are the first copy.
    step = (getattr(builder, "entity_counts", None) or {}).get(
        variable.entity.plural, len(values)
    )
    if not step or len(values) % step:
        step = len(values)
    supplied = np.ones(step, dtype=bool)
    recorded = getattr(builder, "_supplied_records", None) or {}
    # A value for a longer period than the variable's is spread by its
    # ``set_input`` helper, and each period it stores keeps the mask.
    for index, given in recorded.get(variable.name, {}).get(str(period), {}).items():
        if not given and index < step:
            supplied[index] = False
    if left_out_is_calculated(variable.entity):
        noted = getattr(builder, "input_rows", {}).get(variable.name, {})
        array, rows = noted.get(str(period), (None, set()))
        # Without a note of this array, nothing says who gave its values.
        if array is values:
            supplied[:] = False
            supplied[list(rows)] = True
            # A country's hook can store a value without noting its row.
            filled = np.asarray(values) != np.asarray(
                variable.default_array(len(values))
            )
            supplied[np.flatnonzero(filled) % step] = True
    if supplied.all():
        return None
    return np.tile(supplied, len(values) // step)


def _refuse_null(
    builder: _BuilderState, population: Population, variable: Variable
) -> None:
    """Refuse a record's ``null`` for the variable, before anything is stored.

    Set together, the rows keep no record of who gave ``null`` (see
    ``supplied_records``), so a ``null`` would be read as the
    default. Any ``null`` for the variable is refused, also for a period no
    other record gives.
    """
    recorded = getattr(builder, "_supplied_records", None) or {}
    for period_key, by_index in recorded.get(variable.name, {}).items():
        for index, given in by_index.items():
            if given:
                continue
            plural = population.entity.plural
            record_id = builder.get_ids(plural)[index]
            msg = (
                f"{variable.name} is null here, but other {plural} give it for "
                "different periods. A null is read only when every record gives "
                "the variable for the same periods: give it for the same "
                "periods, or give a value."
            )
            raise SituationParsingError(
                [plural, record_id, variable.name, period_key], msg
            )


def _rows_by_period(
    builder: _BuilderState, variable: Variable, stride: int, *, partial: bool
) -> dict[str, set[int]]:
    """Find which rows gave the variable for each period, if they differ.

    With ``partial``, rows that gave nothing differ from rows that gave several
    periods: a longer one can't be spread over a shorter one that only some
    rows supply.

    Return nothing when every row gave the same periods, or when nothing says
    who gave a value: a country's hook can store or change several rows' at
    once.
    """
    buffer = builder.input_buffer[variable.name]
    # A country can bind the build methods to a builder with fewer fields.
    noted = getattr(builder, "input_rows", {}).get(variable.name, {})
    if any(
        key not in noted or noted[key][0] is not array for key, array in buffer.items()
    ):
        return {}
    rows = {key: noted[key][1] for key in buffer}
    if all(one == other for one, other in pairwise(rows.values())):
        given = next(iter(rows.values()), set())
        if not (partial and len(rows) > 1 and len(given) < stride):
            return {}
    for key, array in buffer.items():
        filled = np.asarray(array) != np.asarray(variable.default_array(len(array)))
        if not rows[key].issuperset((np.flatnonzero(filled) % stride).tolist()):
            return {}
    return rows


def _positions_by_periods(
    rows: dict[str, set[int]], count: int, stride: int
) -> dict[tuple[str, ...], list[int]]:
    """Group the population's positions by the periods their record gave."""
    keys_given: dict[int, tuple[str, ...]] = {}
    for key, given in rows.items():
        for row in given:
            keys_given[row] = (*keys_given.get(row, ()), key)
    groups: dict[tuple[str, ...], list[int]] = {}
    for row, keys in keys_given.items():
        # Axes repeat the same records, with different values in each cell.
        groups.setdefault(keys, []).extend(range(row, count, stride))
    return groups


def _repeat_stored_inputs(holder: Holder, source: np.ndarray) -> None:
    """Give each row the inputs its ``source`` row already has."""
    branch = get_input_branch(holder)
    for when in holder.get_input_periods(branch):
        kept = get_stored_input(holder, when, branch)
        if kept is not None:
            _store_input(holder, when, np.asanyarray(kept)[source], branch)


def _set_rows(
    holder: Holder,
    builder: _BuilderState,
    given: list[Period],
    source: np.ndarray,
    stride: int,
) -> None:
    """Set the inputs of each row's ``source`` row, in the order ``given``."""
    for when in given:
        values = builder.input_buffer[holder.variable.name][str(when)]
        # Without an axis of its own, a variable has one value for each record.
        repeated = len(values) != len(source)
        try:
            holder.set_input(when, values[source % stride if repeated else source])
        except PeriodMismatchError as error:
            if error.input_index is not None:
                error.input_index = int(source[error.input_index])
            raise


def _join_rows(
    population: Population,
    alone: Population,
    began: int,
    positions: list[int],
    joined: dict[tuple[str, str, Period], _Joined],
) -> None:
    """Take the group's own rows of every value its copy stored since ``began``."""
    for name, branch, when in alone.stored_after(began):
        slot = name, branch, when
        if slot not in joined:
            holder = population.get_holder(name)
            kept = get_stored_input(holder, when, branch)
            joined[slot] = _Joined(
                np.array(holder.default_array() if kept is None else kept, subok=True),
                np.full(population.count, kept is not None),
            )
        values = np.asanyarray(get_stored_array(alone.get_holder(name), when, branch))
        joined[slot].values[positions] = values[positions]
        joined[slot].own[positions] = True


def _hold_earlier_values(
    holder: Holder,
    ordered: list[Period],
    joined: dict[tuple[str, str, Period], _Joined],
) -> None:
    """Keep a row's earlier value in the months only a longer input filled.

    An array has a value for every row. So when Ann gives a year and Bob gives
    January, Ann's year also stores a value for Bob in the other months. Where
    inputs carry over, or are uprated, Bob's January would have reached those
    months without her, so it does here too.

    A month that someone gave on its own still leaves the other rows at the
    default, there and until the end of the longer input, as it does when
    nobody gives a longer one. So does a longer input that the variable's own
    handler spreads: only the handler knows what its other values mean.
    """
    variable, simulation = holder.variable, holder.simulation
    if variable.set_input is not None and variable.set_input not in PERIOD_HANDLERS:
        return
    carries = (
        simulation.tax_benefit_system.auto_carry_over_input_variables
        and variable.calculate_output is None
    )
    if variable.uprating is None and not carries:
        return
    branch = get_input_branch(holder)
    filled = {
        when: slot
        for (name, stored_branch, when), slot in joined.items()
        if (name, stored_branch) == (variable.name, branch)
    }
    settled = {
        when: np.asanyarray(get_stored_input(holder, when, branch))
        for when in holder.get_input_periods(branch)
        if when not in filled and when.unit == variable.definition_period
    }
    for given in ordered:  # Shortest first, the order in which they are set.
        if variable.end is not None and given.start.date > variable.end:
            continue  # It isn't set.
        # Only an input in another unit is spread over the variable's periods. A
        # date selects the one that starts there.
        spread = (
            variable.set_input is not None and given.unit != variable.definition_period
        )
        covered = _selected_input_period(variable, given) if spread else given
        inside = [
            when
            for when in {*filled, *settled}
            if when == covered or (spread and covered.contains(when))
        ]
        source = None
        # Where two start together, the one that ends last carries over.
        for when in sorted(
            inside, key=lambda one: (one.start, one not in settled, one.size)
        ):
            if when in settled:
                source = when
                continue
            values, own = filled[when]
            if source is not None:
                held = settled[source][~own]
                if variable.uprating is not None:
                    held = held * _uprating_factor(holder, source, when)
                values[~own] = held
            settled[when] = values


def _uprating_factor(holder: Holder, source: Period, when: Period) -> float:
    """Compute the factor that ``Simulation.calculate`` would uprate by."""
    parameters = holder.simulation.tax_benefit_system.parameters
    name = holder.variable.uprating
    if parameters is None or name is None:
        return 1
    index = get_parameter(parameters, name)
    before = _uprating_index_value(index, source.start)
    now = _uprating_index_value(index, when.start)
    return 1 if now is None or not before else now / before
