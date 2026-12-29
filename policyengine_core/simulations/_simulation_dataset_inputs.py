"""The part of ``Simulation`` that builds from a dataset and exports inputs."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from policyengine_core import periods
from policyengine_core.data.dataset import Dataset
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders import partial_inputs, set_input_divide_by_period
from policyengine_core.holders.holder import (
    _check_input_length,
    _input_period,
    parse_boolean_input,
)
from policyengine_core.simulations import entity_tables
from policyengine_core.simulations._root_entities import _root_entity_keys
from policyengine_core.simulations._simulation_calculation import _Calculation

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from numpy.typing import ArrayLike

    from policyengine_core.periods import Instant, Period
    from policyengine_core.populations import GroupPopulation, Population
    from policyengine_core.simulations.simulation import Simulation
    from policyengine_core.taxbenefitsystems import TaxBenefitSystem

log = logging.getLogger(__name__)

# Keep this with the frame so rewrapping a sample in a Dataset keeps its IDs.
_PRESERVE_GROUP_IDS = "policyengine_preserve_group_ids"

# The most unmatched dataset columns the warning names; it counts the rest.
_UNKNOWN_COLUMNS_SHOWN = 10


def _prepare_inputs(
    system: TaxBenefitSystem,
    inputs: list[tuple[str, str | int | Period, ArrayLike]],
    sizes: int | dict[str, Population],
) -> list[tuple[str, Period, ArrayLike]]:
    """Check periods and flags before replacing populations or writing inputs."""
    prepared: list[tuple[str, Period, ArrayLike]] = []
    for name, date, raw in inputs:
        variable = system.get_variable(name, check_existence=True)
        when = _input_period(variable, date)
        value = raw
        if (
            variable.value_type is bool
            and not variable.is_neutralized
            and (variable.end is None or when.start.date <= variable.end)
        ):
            count = (
                sizes if isinstance(sizes, int) else sizes[variable.entity.key].count
            )
            if isinstance(sizes, int):
                # Flat situations can report the caller's original period key.
                value = np.asarray(
                    parse_boolean_input(variable, date, raw, [name, date])
                )
            else:
                value = variable.parse_boolean_input(raw)
            _check_input_length(variable, value, count, when)
        prepared.append((name, when, value))
    return prepared


class _DatasetInputs(_Calculation):
    """Build the simulation from a dataset, and export its inputs."""

    def build_from_dataset(self) -> None:
        """Build a simulation from a dataset.

        Entity-specific role columns take precedence over a generic ``role``
        column, including period-suffixed entity role columns in flat files.
        Without either, each person receives the literal ``default_role``
        key. Only flattened-role keys match: unmatched and compound keys remain
        unrecognized rather than selecting a first role or subrole.

        A recognized implicit default with a finite role maximum must fit every
        group's membership count. Otherwise an explicit role column is required.
        Explicit dataset role columns do not validate role capacity.
        ``default_role=None`` requires a role column.
        """
        refuse_on_read_only(self, "build_from_dataset")
        from policyengine_core.simulations.simulation_builder import (  # noqa: PLC0415  # import cycle: simulation_builder imports simulation, which imports this module
            SimulationBuilder,
        )

        builder = SimulationBuilder()
        builder.populations = self.tax_benefit_system.instantiate_entities()

        try:
            data = self.dataset.load()
        except FileNotFoundError as e:
            msg = (
                f"The dataset file {self.dataset.name} could not be found. "
                "Make sure you have downloaded or built it using the "
                "`policyengine-core data` command."
            )
            raise FileNotFoundError(msg) from e

        preserve_group_ids = (
            isinstance(data, pd.DataFrame)
            and data.attrs.get(_PRESERVE_GROUP_IDS) is True
        )
        if self.dataset.data_format == Dataset.FLAT_FILE:
            data_copy = {col: data[col].values for col in data.copy().columns}  # noqa: PD011  # to_numpy() changes categorical and other extension columns
            data = {col: data[col].values for col in data.columns}  # noqa: PD011  # to_numpy() changes categorical and other extension columns

        person_entity = self.tax_benefit_system.person_entity
        entity_id_field = f"{person_entity.key}_id"
        structural_columns = set()

        def get_eternity_array(name: str) -> Any:  # noqa: ANN401  # the dataset's column, of any array type the file holds
            if self.dataset.data_format == Dataset.FLAT_FILE:
                # Look for any column with variablename__timeperiod
                for col in data:
                    if col.split("__")[0] == name:
                        structural_columns.add(col)
                        return data[col]
            structural_columns.add(name)
            if self.dataset.data_format == Dataset.TIME_PERIOD_ARRAYS:
                time_periods = list(data[name].keys())
                return data[name][time_periods[0]]
            return data[name]

        if self.dataset.data_format != Dataset.FLAT_FILE:
            if entity_id_field not in data:
                msg = (
                    f"Missing {entity_id_field} column in the dataset. Each "
                    "person entity must have an ID array defined for ETERNITY."
                )
                raise AssertionError(msg)
        elif entity_id_field not in data:
            data[entity_id_field] = np.arange(len(get_eternity_array("person_id")))

        entity_ids = get_eternity_array(entity_id_field)
        builder.declare_person_entity(person_entity.key, entity_ids)

        for group_entity in self.tax_benefit_system.group_entities:
            entity_id_field = f"{group_entity.key}_id"
            person_membership_id_field = f"{person_entity.key}_{group_entity.key}_id"
            if self.dataset.data_format != Dataset.FLAT_FILE:
                assert entity_id_field in data, (  # noqa: S101  # rewriting it makes Pyright report two more errors in this function
                    f"Missing {entity_id_field} column in the dataset. "
                    "Each group entity must have an ID array defined for "
                    "ETERNITY."
                )
                entity_ids = get_eternity_array(entity_id_field)
                if person_membership_id_field not in data:
                    msg = (
                        f"Missing {person_membership_id_field} column in the "
                        "dataset. Each group entity must have a person "
                        "membership array defined for ETERNITY."
                    )
                    raise AssertionError(msg)
                person_membership_ids = get_eternity_array(person_membership_id_field)
            else:
                # A flat file has one row per person, so it declares each
                # group only through its members' rows: their membership
                # column or, failing that, the group's ID column repeated on
                # each member's row. Ordinary flat files number groups from
                # zero. A sample already has group IDs to keep.
                membership_field = next(
                    (
                        field
                        for field in (person_membership_id_field, entity_id_field)
                        if any(column.split("__")[0] == field for column in data)
                    ),
                    person_membership_id_field,
                )
                membership_values = get_eternity_array(membership_field)
                if pd.isna(membership_values).any():
                    # np.unique would merge every missing membership into one
                    # group.
                    msg = (
                        f"{int(pd.isna(membership_values).sum())} person(s) "
                        f"have no {membership_field} in the dataset."
                    )
                    raise ValueError(msg)
                distinct_ids, person_membership_ids = np.unique(
                    membership_values, return_inverse=True
                )
                if preserve_group_ids:
                    entity_ids = distinct_ids
                    person_membership_ids = membership_values
                else:
                    entity_ids = np.arange(len(distinct_ids))

            builder.declare_entity(group_entity.key, entity_ids)

            person_role_field = f"{person_entity.key}_{group_entity.key}_role"
            if any(column.split("__")[0] == person_role_field for column in data):
                person_roles = get_eternity_array(person_role_field)
            elif "role" in data:
                person_roles = get_eternity_array("role")
            elif self.default_role is not None:
                default_role = next(
                    (
                        role
                        for role in group_entity.flattened_roles
                        if role.key == self.default_role
                    ),
                    None,
                )
                if default_role is not None and default_role.max is not None:
                    membership_counts = np.unique(
                        person_membership_ids, return_counts=True
                    )[1]
                    if np.any(membership_counts > default_role.max):
                        msg = (
                            f"Cannot assign default role {self.default_role!r} "
                            f"to every person in {group_entity.key}: at most "
                            f"{default_role.max} member(s) per group may hold it; "
                            f"provide an explicit {person_role_field} column."
                        )
                        raise ValueError(msg)
                # Preserve master's one literal default key per declared person.
                person_roles = np.full(
                    builder.populations[person_entity.key].count, self.default_role
                )
            else:
                msg = (
                    f"Missing {person_role_field} column in the dataset. "
                    "Each group entity must have a person role array "
                    "defined for ETERNITY."
                )
                raise ValueError(msg)
            builder.join_with_persons(
                builder.populations[group_entity.key],
                person_membership_ids,
                person_roles,
            )

        # A root population (see ``RootPopulation``) has its own records,
        # given by its ``<key>_id`` array; without one it has none.
        variables = self.tax_benefit_system.variables
        for root_entity in getattr(self.tax_benefit_system, "root_entities", ()):
            root_id_field = f"{root_entity.key}_id"
            root_columns: list[str] = []
            for column in data:
                name = str(column).split("__")[0]
                variable = variables.get(name)
                if name == root_id_field or (
                    variable is not None and variable.entity.key == root_entity.key
                ):
                    root_columns.append(str(column))
            root_columns.sort()
            root_tables = getattr(self.dataset, "root_tables", None) or {}
            if self.dataset.data_format == Dataset.FLAT_FILE:
                if root_entity.key in root_tables:
                    table = root_tables[root_entity.key]
                    ids = (
                        table[root_id_field].to_numpy()
                        if root_id_field in table.columns
                        else np.arange(len(table))
                    )
                    builder.declare_root_entity(root_entity.key, ids)
                if root_columns:
                    message = (
                        f"A flat file has one row per {person_entity.key}, so it "
                        f"cannot hold the {root_entity.plural} (a root entity, "
                        f"with no members), but it has the column(s) "
                        f"{', '.join(root_columns[:5])}. Give them in the "
                        "dataset's root_tables (one table per root entity) "
                        "instead."
                    )
                    raise ValueError(message)
            elif root_id_field in data:
                builder.declare_entity(
                    root_entity.key, np.asarray(get_eternity_array(root_id_field))
                )
            elif root_columns:
                message = (
                    f"The dataset gives {root_entity.key} variables "
                    f"({', '.join(root_columns[:5])}) but no {root_id_field} "
                    f"array, which sets the {root_entity.plural}."
                )
                raise ValueError(message)

        if self.dataset.data_format == Dataset.FLAT_FILE:
            # Ensure we're back to all person-level data.
            data = data_copy

        inputs = []
        unknown_columns = []
        if self.dataset.data_format != Dataset.FLAT_FILE:
            for variable in data:
                if variable in self.tax_benefit_system.variables:
                    if self.dataset.data_format == Dataset.TIME_PERIOD_ARRAYS:
                        inputs.extend(
                            (variable, date, data[variable][date])
                            for date in data[variable]
                        )
                    else:
                        inputs.append(
                            (variable, self.dataset.time_period, data[variable])
                        )
                else:
                    unknown_columns.append(variable)
        else:
            for variable in data:
                if "__" in variable:
                    variable_name, time_period = variable.split("__")
                else:
                    variable_name = variable
                    time_period = self.dataset.time_period or self.default_input_period

                if variable_name not in self.tax_benefit_system.variables:
                    unknown_columns.append(variable)
                    continue

                variable_meta = self.tax_benefit_system.get_variable(variable_name)
                entity = variable_meta.entity
                population = builder.populations[entity.key]

                # A flat file has one row per person, so a group variable's
                # column holds each member's copy: take the first member's.
                # (Treating a column as already per group whenever its length
                # matched the group count put values in row order, not group
                # order, when every group had one person.)
                # With no person rows there are no groups or first members;
                # pass the empty column through without member extraction.
                if (
                    not population.entity.is_person
                    and not getattr(population.entity, "is_root", False)
                    and population.count > 0
                ):
                    population: GroupPopulation
                    entity_level_data = population.value_from_first_person(
                        data[variable]
                    )
                else:
                    entity_level_data = data[variable]

                inputs.append((variable_name, time_period, entity_level_data))

        prepared = _prepare_inputs(self.tax_benefit_system, inputs, builder.populations)
        self.build_from_populations(builder.populations)
        # As written, like build_from_variables: an override may read it.
        missing = getattr(self.dataset, "missing", "error")
        partial_inputs.check_missing_option(missing)
        for (name, given, _), (_, when, values) in zip(inputs, prepared, strict=True):
            if not self._set_dataset_partial_input(name, when, values, missing):
                self.set_input(name, given, values)
        # A flat file's root tables (see ``Dataset.root_tables``), one row per
        # record of a root entity.
        if self.dataset.data_format == Dataset.FLAT_FILE:
            for key, table in (
                getattr(self.dataset, "root_tables", None) or {}
            ).items():
                self.set_inputs_from_table(
                    key,
                    table,
                    self.dataset.time_period or self.default_input_period,
                    missing=missing,
                )

        # A structural column can be used even without a matching variable.
        unknown_columns = [
            col for col in unknown_columns if col not in structural_columns
        ]
        if unknown_columns:
            # A skipped column usually means the dataset was built for a
            # different model version (e.g. an input variable was renamed or
            # removed), and its data is silently lost — say so instead of
            # loading as if nothing happened.
            shown = ", ".join(sorted(unknown_columns)[:_UNKNOWN_COLUMNS_SHOWN])
            if len(unknown_columns) > _UNKNOWN_COLUMNS_SHOWN:
                shown += f", … ({len(unknown_columns) - _UNKNOWN_COLUMNS_SHOWN} more)"
            log.warning(
                "The dataset contains %s column(s) that "
                "do not match any variable in the tax-benefit system and "
                "were ignored: %s",
                len(unknown_columns),
                shown,
            )

        self.default_calculation_period = (
            self.dataset.time_period or self.default_calculation_period
        )

        self.tax_benefit_system.data_modified = False

    def get_input_variables(self, include_computed_variables: bool = True) -> list[str]:
        """Return variable names stored as inputs on this simulation.

        Args:
            include_computed_variables: When ``True``, return the legacy
                runtime list of variables with stored values. When ``False``,
                return only structurally input variables that were populated
                through ``set_input`` on the current branch.

        Returns:
            List[str]: Stored input variable names.

        """
        if include_computed_variables:
            return list(self.input_variables)

        return [
            variable_name
            for variable_name in self.tax_benefit_system.variables
            if len(
                self._get_exportable_input_periods(
                    variable_name,
                    include_computed_variables=False,
                )
            )
            > 0
        ]

    @property
    def true_input_variables(self) -> list[str]:
        """Stored variables that are safe to reload as source inputs."""
        return self.get_input_variables(include_computed_variables=False)

    def _is_exportable_input_variable(self, variable_name: str) -> bool:
        variable = self.tax_benefit_system.get_variable(variable_name)
        return variable is not None and variable.is_input_variable()

    def _get_visible_branch_names(self) -> list[str]:
        branch_names = [getattr(self, "branch_name", "default")]
        parent = getattr(self, "parent_branch", None)
        while parent is not None:
            branch_names.append(parent.branch_name)
            parent = getattr(parent, "parent_branch", None)
        branch_names.append("default")
        return list(dict.fromkeys(branch_names))

    def _get_exportable_input_periods(
        self,
        variable_name: str,
        include_computed_variables: bool,
    ) -> list[Period]:
        if include_computed_variables:
            return self.get_holder(variable_name).get_known_periods()

        if not self._is_exportable_input_variable(variable_name):
            return []

        return self._get_set_input_periods(variable_name)

    def _get_set_input_periods(self, variable_name: str) -> list[Period]:
        """Periods of ``variable_name`` whose stored value the simulation was given.

        Use the holder's per-tier input record, including for variables with
        formulas. Storage's carry-over marks also include cache writes, which
        must not become source inputs when a simulation is rebuilt.
        """
        user_input_periods = {
            period
            for input_variable_name, branch_name, period in getattr(
                self, "_user_input_keys", set()
            )
            if input_variable_name == variable_name
            and branch_name in self._get_visible_branch_names()
            and self.get_holder(variable_name)._stores_user_input(period, branch_name)
        }
        # Partial inputs too: values some records supplied. A variable with no
        # holder has none, and asking must not make one.
        if self.get_variable_population(variable_name).has_holder(variable_name):
            holder = self.get_holder(variable_name)
            user_input_periods.update(
                when
                for when in holder.get_partial_input_periods(self.branch_name)
                if holder.get_partial_input(when, self.branch_name) is not None
            )
        return sorted(user_input_periods, key=str)

    def _get_recorded_input_array(
        self, variable_name: str, period: Period
    ) -> ArrayLike | None:
        """Read a surviving supplied value from the tier that still records it.

        Match input replay's branch and tier precedence. A cache in memory
        can shadow a recorded disk input, so ``calculate`` is not an input
        export operation even when the period remains in the input record.
        """
        holder = self.get_holder(variable_name)
        partial = holder.get_partial_input(period, self.branch_name)
        if partial is not None:
            return partial_inputs.exported(holder, partial)
        input_keys = getattr(self, "_user_input_keys", set())
        for branch_name in self._get_visible_branch_names():
            if (variable_name, branch_name, period) not in input_keys:
                continue
            for storage_name, storage in (
                ("memory", holder._memory_storage),
                ("disk", holder._disk_storage),
            ):
                if holder._stores_user_input(period, branch_name, storage_name):
                    return storage.get(period, branch_name)
        return None

    def to_input_dataframe(
        self,
        include_computed_variables: bool = False,
    ) -> pd.DataFrame:
        """Export a DataFrame that can be loaded back into a new Simulation.

        By default, only structurally input variables populated through
        ``set_input`` are exported from their recorded storage tiers. This
        avoids serializing pseudo-inputs and stale calculated values that
        would override formulas when reloaded.

        Args:
            include_computed_variables: If ``True``, export every variable with
                a known period, matching the historical unsafe behavior.

        Returns:
            pd.DataFrame: The DataFrame containing the input values.

        """
        return self._to_person_dataframe(
            lambda variable: self._get_exportable_input_periods(
                variable, include_computed_variables
            ),
            include_computed_variables=include_computed_variables,
        )

    def _to_person_dataframe(
        self,
        get_periods: Callable[[str], Iterable[Period]],
        *,
        include_computed_variables: bool = False,
    ) -> pd.DataFrame:
        """Person-level DataFrame of each variable at ``get_periods(variable)``."""
        df = pd.DataFrame()
        # A root population's values (see ``RootPopulation``) do not map to
        # people, so they are left out.
        roots = _root_entity_keys(self.tax_benefit_system)

        for variable in self.tax_benefit_system.variables:
            variable_meta = self.tax_benefit_system.variables[variable]
            if variable_meta.entity.key in roots:
                continue
            for period in get_periods(variable):
                # Test if period matches entity definition period
                if variable_meta.definition_period != period.unit:
                    continue
                if include_computed_variables:
                    values = self.calculate(variable, period, map_to="person")
                else:
                    values = self._get_recorded_input_array(variable, period)
                    if values is not None:
                        values = self.map_result(
                            values, variable_meta.entity.key, self.persons.entity.key
                        )
                if values is not None:
                    df[f"{variable}__{period}"] = values

        return df

    def to_input_dict(self, include_computed_variables: bool = False) -> dict:
        """Export a dictionary that can be loaded back into a new Simulation.

        By default, only structurally input variables populated through
        ``set_input`` are exported from their recorded storage tiers. This
        avoids serializing pseudo-inputs and stale calculated values that
        would override formulas when reloaded.

        Args:
            include_computed_variables: If ``True``, export every variable with
                a known period, matching the historical unsafe behavior.

        Returns:
            dict: The dictionary containing the input values.

        """
        data = {}
        # A root population's values (see ``RootPopulation``) do not map to
        # people, so they are left out.
        roots = _root_entity_keys(self.tax_benefit_system)

        for variable in self.tax_benefit_system.variables:
            if self.tax_benefit_system.variables[variable].entity.key in roots:
                continue
            data[variable] = {}
            for period in self._get_exportable_input_periods(
                variable, include_computed_variables
            ):
                key = str(period)
                if include_computed_variables:
                    values = self.calculate(variable, period, map_to="person")
                else:
                    values = self._get_recorded_input_array(variable, period)
                    if values is not None:
                        variable_meta = self.tax_benefit_system.get_variable(variable)
                        values = self.map_result(
                            values, variable_meta.entity.key, self.persons.entity.key
                        )
                        # Replay a compound input without dividing it as a year.
                        if (
                            period.unit == periods.YEAR
                            and variable_meta.definition_period == periods.MONTH
                            and variable_meta.value_type in (bool, int)
                            and variable_meta.set_input is set_input_divide_by_period
                        ):
                            key = f"month:{period.first_month}:12"
                if values is not None:
                    data[variable][key] = values.tolist()

            if len(data[variable]) == 0:
                del data[variable]

        return data

    def _set_dataset_partial_input(
        self, name: str, when: Period, values: ArrayLike, missing: str
    ) -> bool:
        """Set a dataset's array with missing values, if its entity allows.

        For an entity that takes partial inputs (a root entity, say; see
        ``Entity.takes_partial_inputs``), with
        ``Dataset.missing="not_supplied"``, the records whose
        value is missing do not supply it (see ``set_inputs_from_table``); with
        ``"error"``, a missing value raises. Otherwise this sets nothing and
        says so.
        """
        variable = self.tax_benefit_system.get_variable(name)
        if not getattr(variable.entity, "takes_partial_inputs", False):
            return False
        # Read a stored dataset's array (an h5py dataset, say) into memory.
        array = np.asarray(values)
        unsupplied = partial_inputs.missing_values(array)
        if unsupplied is None:
            return False
        if missing == "error":
            message = (
                f"The dataset's {name} has {int(unsupplied.sum())} missing "
                f"value(s) for {variable.entity.plural}. Give each record a "
                'value, or set the dataset\'s missing = "not_supplied" to '
                "leave the records without one to the formula, or to the "
                "default for a variable without one."
            )
            raise ValueError(message)
        entity_tables.set_supplied(
            cast("Simulation", self), variable, when, array, ~unsupplied
        )
        return True

    def set_inputs_from_table(
        self,
        entity_key: str,
        table: pd.DataFrame,
        time_period: Period | Instant | str | int | None = None,
        *,
        missing: str = "error",
    ) -> list[str]:
        """Set inputs from a table of one entity, one row per record.

        Each column that names a variable of the entity sets its input: for
        the column's own period (``variable__period``), or for
        ``time_period`` (any period, for an ``ETERNITY`` variable). Rows
        follow the table's ``<entity_key>_id`` column, which must give each
        of the population's records once; without one, the rows are the
        records in order.

        A missing value (``NaN`` or ``None``) raises, as it may be a fault in
        the data, unless ``missing="not_supplied"``. Then it marks a record
        that does not supply the variable: a variable with a formula is
        calculated for it (a partial input; see :meth:`set_input`) where its
        entity takes partial inputs (``Entity.takes_partial_inputs``: root
        entities, and people or groups built with
        ``takes_partial_inputs=True``), and any entity's variable without one
        takes its default. A missing value in a variable with a formula of an
        entity that takes no partial inputs still raises.
        ``to_entity_dataframe`` writes a missing value for each record that did
        not supply one, so its table loads back with ``missing="not_supplied"``.

        Returns:
            The columns that name no variable, which are skipped, with an
            ``UnknownColumnWarning``.

        Raises:
            ValueError: if a column names another entity's variable, the rows
                do not match the population's records, or (by default) a
                value is missing. No input is stored then.

        """
        return entity_tables.set_inputs_from_table(
            cast("Simulation", self), entity_key, table, time_period, missing=missing
        )

    def to_entity_dataframe(
        self,
        entity_key: str,
        time_period: Period | Instant | str | int | None = None,
        *,
        include_computed_variables: bool = False,
        projected: bool = False,
    ) -> pd.DataFrame:
        """Export one entity's inputs as a table, one row per record.

        :meth:`set_inputs_from_table` loads it back. The first column is
        ``<entity_key>_id``, the population's ids. Each input the simulation
        was given (including inputs of variables with a formula) is a
        ``variable__period`` column, or, for one ``time_period``, a column
        named by the variable alone. A partial input is missing (``NaN``, or
        ``None``) where the formula calculates the value. Enum
        values are their names.

        Args:
            entity_key: The entity, such as a root entity (see ``RootEntity``).
            time_period: Only this period's values, in columns named by the
                variable alone.
            include_computed_variables: Export every stored value, as
                calculated, not only inputs.
            projected: With ``time_period``, export the table as of that
                period, so that loading it once there, as the only data, gives
                the same values from then on. A variable with no input for
                ``time_period`` that the simulation uprates or carries from an
                earlier input (``uprating``, or
                ``auto_carry_over_input_variables``) gets that value, missing
                for the records that did not supply its source. A formula
                variable with no input there is left out, so its formula
                runs. Inputs for later periods are ``variable__period``
                columns, as given.

        """
        return entity_tables.to_entity_dataframe(
            cast("Simulation", self),
            entity_key,
            time_period,
            export=entity_tables.ExportMode(
                include_computed_variables=include_computed_variables,
                projected=projected,
            ),
            input_readers=(
                self._get_set_input_periods,
                self._get_recorded_input_array,
            ),
        )
