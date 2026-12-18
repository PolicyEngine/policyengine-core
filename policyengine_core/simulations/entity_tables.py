"""One entity's inputs as a table: one row per record of the entity.

``Simulation.set_inputs_from_table`` loads such a table and
``Simulation.to_entity_dataframe`` writes one. They work for any entity, and
they are how a root entity (see ``RootEntity``), which has no members and so
no place in a table of people, gets its data in and out.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from policyengine_core import periods
from policyengine_core.enums import Enum
from policyengine_core.holders import partial_inputs
from policyengine_core.periods import Period

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.holders import Holder
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem
    from policyengine_core.variables import Variable


def _column_name_and_period(column: str, period: Period | None) -> tuple[str, Period]:
    """Give the variable a column names and the period of its values.

    From ``variable__period``, or the table's ``period`` for a bare name.
    """
    name, _, suffix = str(column).partition("__")
    if suffix:
        when = periods.period(suffix)
        if when is None:
            message = f"The column {column} names no period after '__'."
            raise ValueError(message)
        return name, when
    if period is None:
        message = (
            f"The column {column} names no period (as variable__period), and "
            "no period was given for the table."
        )
        raise ValueError(message)
    return name, period


def _row_order(
    simulation: "Simulation", entity_key: str, table: pd.DataFrame
) -> np.ndarray:
    """Give the table's rows in the order of the population's records.

    By its ``<key>_id`` column, or as given.
    """
    population = simulation.populations[entity_key]
    id_columns = [
        column
        for column in table.columns
        if str(column).partition("__")[0] == f"{entity_key}_id"
    ]
    if not id_columns:
        if len(table) != population.count:
            message = (
                f"The {entity_key} table has {len(table)} row(s) and no "
                f"{entity_key}_id column, but the simulation has "
                f"{population.count} {population.entity.plural}."
            )
            raise ValueError(message)
        return np.arange(len(table))
    ids = table[id_columns[0]].to_numpy()
    for column in id_columns[1:]:
        # Ids match rows to records, the same in every period: a column
        # giving other ids for a period would renumber them.
        if not np.array_equal(table[column].to_numpy(), ids):
            message = (
                f"The {entity_key} table's column {column} gives other ids "
                f"than {id_columns[0]}. An entity's ids do not change by period."
            )
            raise ValueError(message)
    position = pd.Series(np.arange(len(ids)), index=ids)
    if position.index.has_duplicates:
        unique, counts = np.unique(ids, return_counts=True)
        repeated = unique[counts > 1].tolist()
        message = (
            f"The {entity_key} table gives {entity_key}_id values more than "
            f"once: {', '.join(map(str, repeated[:5]))}."
        )
        raise ValueError(message)
    expected = np.asarray(population.ids)
    if len(ids) != len(expected) or set(ids.tolist()) != set(expected.tolist()):
        message = (
            f"The {entity_key} table must give each of the simulation's "
            f"{population.count} {population.entity.plural} once, by "
            f"{entity_key}_id; it gives {len(ids)} row(s) with other ids."
        )
        raise ValueError(message)
    return position.loc[expected].to_numpy()


def _check_columns(
    system: "TaxBenefitSystem", entity_key: str, table: pd.DataFrame
) -> None:
    """Raise an error if the table gives another entity's variables."""
    others = []
    for column in table.columns:
        variable = system.variables.get(str(column).partition("__")[0])
        if variable is not None and variable.entity.key != entity_key:
            others.append(str(column))
    if others:
        message = (
            f"The {entity_key} table gives variables of other entities: "
            f"{', '.join(sorted(others)[:5])}."
        )
        raise ValueError(message)


def _input_period(
    column: str, variable: "Variable", entity_key: str, table_period: Period | None
) -> Period | None:
    """Give the period a column's values are an input for.

    ``None`` for the ids column without a period, as ``to_entity_dataframe``
    writes it: the ids match rows to records, and are no input.
    """
    if "__" not in column:
        if variable.name == f"{entity_key}_id":
            return table_period
        if variable.definition_period == periods.ETERNITY:
            return periods.period(periods.ETERNITY)
    return _column_name_and_period(column, table_period)[1]


def set_inputs_from_table(
    simulation: "Simulation",
    entity_key: str,
    table: pd.DataFrame,
    period: object = None,
) -> list[str]:
    """See :meth:`Simulation.set_inputs_from_table`."""
    system = simulation.tax_benefit_system
    if entity_key not in simulation.populations:
        message = f"The simulation has no {entity_key} population."
        raise ValueError(message)
    table_period = None if period is None else periods.period(period)
    _check_columns(system, entity_key, table)
    order = _row_order(simulation, entity_key, table)
    skipped = []
    for column in table.columns:
        variable = system.variables.get(str(column).partition("__")[0])
        if variable is None:
            skipped.append(str(column))
            continue
        when = _input_period(str(column), variable, entity_key, table_period)
        if when is None:
            continue
        # Missing values are kept as such (object), so that the variable's
        # holder reads them as records that do not supply it.
        values = table[column].to_numpy(dtype=object)[order]
        missing = partial_inputs.missing_values(values)
        if missing is None:
            simulation.set_input(variable.name, when, table[column].to_numpy()[order])
        elif partial_inputs.can_calculate(variable):
            partial_inputs.check_takes_mask(variable)
            # The missing values mark the records the formula calculates; with
            # none supplied, it calculates every record.
            if not missing.all():
                simulation.set_input(variable.name, when, values)
        else:
            _set_unsupplied_plain_input(simulation, variable, when, values, ~missing)
    return skipped


def _set_unsupplied_plain_input(
    simulation: "Simulation",
    variable: "Variable",
    when: "Period",
    values: np.ndarray,
    supplied: np.ndarray,
) -> None:
    """Give the records outside ``supplied`` the default, marked not supplied.

    Through ``set_input`` without a mask, so a subclass that overrides it
    still sees the input, then ``Holder.set_input_mask``.
    """
    if when.unit != variable.definition_period:
        message = (
            f"{variable.name} has no formula, so a missing value marks a record "
            f"as not supplying it, which needs a column for its own period "
            f"({variable.definition_period}), not {when}."
        )
        raise ValueError(message)
    filled = partial_inputs.fill_missing(variable, values, supplied)
    simulation.set_input(variable.name, when, filled)
    if variable.is_neutralized or (
        variable.end is not None and when.start.date > variable.end
    ):
        # ``set_input`` stored nothing, so there is nothing to mark.
        return
    simulation.get_holder(variable.name).set_input_mask(
        when, supplied, simulation.branch_name
    )


@dataclass(frozen=True)
class ExportMode:
    """Which values ``to_entity_dataframe`` writes.

    See :meth:`Simulation.to_entity_dataframe`.
    """

    include_computed_variables: bool = False
    projected: bool = False


InputReaders = tuple[
    Callable[[str], list[Period]], Callable[[str, Period], "ArrayLike | None"]
]


def _exported_values(
    simulation: "Simulation",
    holder: "Holder",
    when: Period,
    *,
    computed: bool,
    recorded_input: Callable[[str, Period], "ArrayLike | None"],
) -> "np.ndarray | None":
    """Give a variable's column for ``when``, or ``None`` with no input."""
    variable = holder.variable
    partial = holder.get_partial_input(when, simulation.branch_name)
    if partial is not None:
        return partial_inputs.exported(holder, partial, decode_enums=True)
    if computed:
        return np.asarray(simulation.calculate(variable.name, when, decode_enums=True))
    values = recorded_input(variable.name, when)
    if values is None:
        return None
    mask = holder.get_input_mask(when, simulation.branch_name)
    if mask is not None:
        # Records that did not supply an input without a formula.
        return partial_inputs.exported(
            holder, (mask, np.asarray(values)), decode_enums=True
        )
    if variable.value_type == Enum:
        return partial_inputs.enum_names(variable, values)
    return np.asarray(values)


def to_entity_dataframe(
    simulation: "Simulation",
    entity_key: str,
    period: object = None,
    *,
    export: "ExportMode",
    input_readers: InputReaders,
) -> pd.DataFrame:
    """See :meth:`Simulation.to_entity_dataframe`.

    ``input_readers`` are the simulation's own readers of its inputs: the
    periods a variable has an input for, and the input it recorded.
    """
    input_periods, recorded_input = input_readers
    include_computed_variables = export.include_computed_variables
    projected = export.projected
    population = simulation.populations[entity_key]
    only = None if period is None else periods.period(period)
    if projected and (only is None or include_computed_variables):
        message = (
            "A projected table is as of one period: give time_period, and "
            "not include_computed_variables."
        )
        raise ValueError(message)
    id_name = f"{entity_key}_id"
    columns: dict[str, object] = {id_name: np.asarray(population.ids)}
    for name, variable in simulation.tax_benefit_system.variables.items():
        if variable.entity.key != entity_key or name == id_name:
            continue
        holder = population.get_holder(name)
        if include_computed_variables:
            known = holder.get_known_periods()
        else:
            known = input_periods(name)
        for when in known:
            key = _column_key(name, variable, when, only, projected=projected)
            if key is None:
                continue
            values = _exported_values(
                simulation,
                holder,
                when,
                computed=include_computed_variables,
                recorded_input=recorded_input,
            )
            if values is None:
                continue
            columns[key] = np.asarray(values)
        if projected and only is not None and name not in columns:
            values = _projected_values(simulation, holder, only)
            if values is not None:
                columns[name] = values
    table = pd.DataFrame(columns)
    return _later_columns_last(table) if projected else table


def _later_columns_last(table: pd.DataFrame) -> pd.DataFrame:
    """Put later periods' columns after this period's, as a reader expects."""
    bare = [column for column in table.columns if "__" not in str(column)]
    return table.reindex(
        columns=bare + [column for column in table.columns if column not in bare]
    )


def _column_key(
    name: str,
    variable: "Variable",
    when: Period,
    only: Period | None,
    *,
    projected: bool,
) -> str | None:
    """Give the column a variable's value for ``when`` is written to.

    ``None`` if the table leaves it out: a period of another unit, or, for a
    table of one period, another period (a projected table keeps later ones).
    """
    if variable.definition_period != when.unit:
        return None
    if only is None:
        return f"{name}__{when}"
    if when == only or when.unit == periods.ETERNITY:
        return name
    if projected and when.start > only.start:
        return f"{name}__{when}"
    return None


def _projected_values(
    simulation: "Simulation", holder: "Holder", when: Period
) -> "np.ndarray | None":
    """Give the value uprated or carried to ``when`` from an earlier input.

    Missing for the records that did not supply its source; ``None`` if the
    variable has no such value there (see ``Holder.value_source``).
    """
    variable = holder.variable
    if variable.definition_period != when.unit:
        return None
    if holder.value_source(when, simulation.branch_name) is None:
        return None
    # Names, not indices: a country's ``calculate`` may decode enums anyway.
    values = np.asarray(simulation.calculate(variable.name, when, decode_enums=True))
    mask = holder.supplied(when, simulation.branch_name, follow_inputs=True)
    if not mask.any():
        return None
    if mask.all():
        return values
    return partial_inputs.exported(holder, (mask, values))
