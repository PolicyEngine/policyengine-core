"""One entity's inputs as a table: one row per record of the entity.

``Simulation.set_inputs_from_table`` loads such a table and
``Simulation.to_entity_dataframe`` writes one. They work for any entity, and
they are how a root entity (see ``RootEntity``), which has no members and so
no place in a table of people, gets its data in and out.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from policyengine_core import periods
from policyengine_core.enums import Enum
from policyengine_core.errors import UnknownColumnWarning
from policyengine_core.holders import partial_inputs
from policyengine_core.periods import Instant, Period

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
    period: Period | Instant | str | int | None = None,
    *,
    missing: str = "error",
) -> list[str]:
    """See :meth:`Simulation.set_inputs_from_table`."""
    partial_inputs.check_missing_option(missing)
    system = simulation.tax_benefit_system
    if entity_key not in simulation.populations:
        message = f"The simulation has no {entity_key} population."
        raise ValueError(message)
    table_period = None if period is None else periods.period(period)
    _check_columns(system, entity_key, table)
    order = _row_order(simulation, entity_key, table)
    columns, skipped = _input_columns(system, entity_key, table, table_period)
    # Every column is checked before any input is stored.
    with_gaps = [column for column, *_ in columns if _has_missing(table, column)]
    if missing == "error":
        _refuse_missing_values(table, entity_key, with_gaps)
    for column, variable, _ in columns:
        if column in with_gaps:
            partial_inputs.check_takes_mask(variable)
    _warn_of_unknown_columns(entity_key, skipped)
    for column, variable, when in columns:
        values = table[column].to_numpy(dtype=object)[order]
        unsupplied = partial_inputs.missing_values(values)
        if unsupplied is None:
            simulation.set_input(variable.name, when, table[column].to_numpy()[order])
        else:
            # A column with every value missing too: it replaces an earlier
            # input, as ``supplied`` with no record marked does.
            set_supplied(simulation, variable, when, values, ~unsupplied)
    return skipped


def _input_columns(
    system: "TaxBenefitSystem",
    entity_key: str,
    table: pd.DataFrame,
    table_period: Period | None,
) -> tuple[list[tuple[object, "Variable", Period]], list[str]]:
    """Give the columns that set inputs, and those that name no variable."""
    columns = []
    skipped = []
    for column in table.columns:
        variable = system.variables.get(str(column).partition("__")[0])
        if variable is None:
            skipped.append(str(column))
            continue
        when = _input_period(str(column), variable, entity_key, table_period)
        if when is not None:
            columns.append((column, variable, when))
    return columns, skipped


def _has_missing(table: pd.DataFrame, column: object) -> bool:
    return bool(np.asarray(pd.isna(table[column])).any())


def _warn_of_unknown_columns(entity_key: str, skipped: list[str]) -> None:
    # The ids column matches rows to records, with or without a variable.
    unknown = [
        column for column in skipped if column.partition("__")[0] != f"{entity_key}_id"
    ]
    if unknown:
        message = (
            f"The {entity_key} table's column(s) {', '.join(unknown[:5])} name "
            "no variable of the system, and are skipped."
        )
        warnings.warn(message, UnknownColumnWarning, stacklevel=4)


def _refuse_missing_values(table: pd.DataFrame, entity_key: str, columns: list) -> None:
    """Raise if a column has a missing value, by default a fault in the data.

    Raises:
        ValueError: naming the columns with missing values.

    """
    counts = {
        str(column): int(np.count_nonzero(np.asarray(pd.isna(table[column]))))
        for column in columns
    }
    if counts:
        listed = ", ".join(f"{name} ({count})" for name, count in counts.items())
        message = (
            f"The {entity_key} table has missing values in {listed}. Give each "
            'record a value, or pass missing="not_supplied" to leave the '
            "records without one to the formula, or to the default for a "
            "variable without one."
        )
        raise ValueError(message)


def set_supplied(
    simulation: "Simulation",
    variable: "Variable",
    when: "Period",
    values: "ArrayLike",
    supplied: np.ndarray,
) -> None:
    """Store a column's values, the default outside ``supplied``, then mark them.

    Through ``Simulation.set_input`` without a mask, as a package may replace it
    with one that takes none, then ``Holder.mark_supplied``.
    """
    filled = partial_inputs.fill_missing(variable, values, supplied)
    if variable.is_neutralized or (
        variable.end is not None and when.start.date > variable.end
    ):
        # ``set_input`` stores nothing (and says so for a neutralized
        # variable), so there is nothing to mark.
        simulation.set_input(variable.name, when, filled)
        return
    holder = simulation.get_holder(variable.name)
    holder.check_partial_input(when, filled, supplied)
    partial_inputs.set_supplied(
        holder,
        when,
        (supplied, filled),
        lambda period, given: simulation.set_input(variable.name, period, given),
        simulation.branch_name,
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
    period: Period | Instant | str | int | None = None,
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
        # A variable with no holder has no value to export, and asking must
        # not make one.
        if (
            variable.entity.key != entity_key
            or name == id_name
            or not population.has_holder(name)
        ):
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
