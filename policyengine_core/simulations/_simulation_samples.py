"""The part of ``Simulation`` that takes derivatives, samples and subsamples."""

from __future__ import annotations

import json
import random
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from policyengine_core import periods
from policyengine_core.data.dataset import Dataset
from policyengine_core.data_storage.store_history import StoreHistory
from policyengine_core.enums import Enum
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.periods import Instant, Period
from policyengine_core.periods.config import ETERNITY, MONTH, YEAR
from policyengine_core.simulations._root_entities import _root_entity_keys
from policyengine_core.simulations._simulation_branches import _Branches
from policyengine_core.simulations._simulation_current_law import _CurrentLawSource
from policyengine_core.simulations._simulation_dataset_inputs import (
    _PRESERVE_GROUP_IDS,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from policyengine_core.simulations.simulation import Simulation


def _checked_period(value: Period | Instant | str | int) -> Period:
    """Give the period ``value`` names, or raise an error if it names none."""
    when = periods.period(value)
    if when is None:
        message = f"{value!r} is not a period."
        raise ValueError(message)
    return when


def _is_whole_derivative_step(delta: float) -> bool:
    """Check the step without rounding extended-precision NumPy scalars."""
    if isinstance(delta, np.floating):
        return bool(np.isfinite(delta) and delta == np.trunc(delta))
    return float(delta).is_integer()


class _Samples(_Branches):
    """Take derivatives, person samples and subsamples of the simulation."""

    def derivative(
        self, variable: str, wrt: str, period: Period = None, delta: float = 1
    ) -> ArrayLike:
        """Compute the derivative of a variable w.r.t another variable.

        Args:
            variable (str): The variable to differentiate.
            wrt (str): The variable to differentiate with respect to.
            period (Period): The period for which to compute the derivative.
            delta (float): The scalar step size. Integer-valued inputs require a
                whole number.

        A simulation that compares with current law compares the changed
        copy with the current law of its own inputs: the current-law copy is
        built first if there is none, so the copy of this simulation gets a
        copy of it, without the change.

        Returns:
            ArrayLike: The derivative.

        Raises:
            TypeError: If the target variable is Boolean or an Enum, even
                when aggregating it over the period would give a number.

        """
        target = self.tax_benefit_system.get_variable(variable)
        if target is not None and target.value_type in (bool, Enum):
            message = (
                f"Cannot compute a derivative of categorical variable {variable!r}. "
                "Use a numeric target instead."
            )
            raise TypeError(message)

        if period is not None and not isinstance(period, Period):
            period = periods.period(period)
        elif period is None and self.default_calculation_period is not None:
            period = periods.period(self.default_calculation_period)

        wrt_variable = self.tax_benefit_system.get_variable(wrt)
        if wrt_variable is None:
            message = f"Variable {wrt} does not exist."
            raise ValueError(message)
        if wrt_variable.value_type is int and not _is_whole_derivative_step(delta):
            message = f"Derivative with respect to {wrt!r} requires an integer delta"
            raise ValueError(message)

        current_law = self._current_law_source()
        if current_law.compares and current_law.owner is self:
            # Otherwise the clone, which builds its own copy when it needs
            # one, would build it from the changed input.
            current_law.get(make_read_only=False)
        alt_sim = self.clone()
        alt_sim.drop_computed_arrays()
        alt_sim.set_input(wrt, period, self.calculate(wrt, period) + delta)
        original_value = self.calculate(variable, period)
        new_value = alt_sim.calculate(variable, period)
        difference = new_value - original_value
        return difference / delta

    def sample_person(self) -> dict:
        """Sample a person from the simulation.

        It returns a situation JSON with their inputs (including their containing
        entities).

        Returns:
            dict: A dictionary containing the person's values.

        """
        person_count = self.persons.count
        index = np.random.randint(person_count)  # noqa: NPY002  # a Generator would draw other values
        return self.extract_person(index)

    def extract_person(
        self,
        index: int = 0,
        exclude_entities: tuple = ("state",),
    ) -> dict:
        """Extract a person from the simulation.

        It returns a situation JSON with their inputs (including their containing
        entities).

        Args:
            index (int): The index of the person to extract.
            exclude_entities (tuple, optional): The keys of the group entities
                to leave out of the situation. Defaults to ("state",).

        Returns:
            dict: A dictionary containing the person's values.

        """
        situation = {}
        people_indices = []
        people_indices_by_entity = {}

        for population in self.populations.values():
            entity = population.entity
            if (
                not population.entity.is_person
                and not getattr(entity, "is_root", False)
                and entity.key not in exclude_entities
            ):
                situation[entity.plural] = {
                    entity.key: {
                        "members": [],
                    },
                }
                group_index = population.members_entity_id[index]
                other_people_indices = [
                    index
                    for index in range(len(population.members_entity_id))
                    if population.members_entity_id[index] == group_index
                ]

                people_indices.extend(other_people_indices)
                people_indices = list(set(people_indices))
                people_indices_by_entity[entity.key] = other_people_indices
                situation[entity.plural][entity.key].update(
                    self._first_known_inputs(entity.key, group_index)
                )

        person = self.populations["person"].entity
        situation[person.plural] = {}
        for person_index in people_indices:
            person_name = f"{person.key}_{person_index + 1}"
            for entity_key in people_indices_by_entity:
                entity = self.populations[entity_key].entity
                if person_index in people_indices_by_entity[entity.key]:
                    situation[entity.plural][entity.key]["members"].append(person_name)
            situation[person.plural][person_name] = self._first_known_inputs(
                person.key, person_index
            )

        return json.loads(json.dumps(situation, cls=NpEncoder))

    def _first_known_inputs(self, entity_key: str, row: int) -> dict:
        """Map an entity's inputs to their values in ``row`` at their first period."""
        inputs = {}
        for variable in self.input_variables:
            if self.tax_benefit_system.get_variable(variable).entity.key == entity_key:
                known_periods = self.get_holder(variable).get_known_periods()
                if len(known_periods) > 0:
                    first_known_period = known_periods[0]
                    value = self.calculate(variable, first_known_period)[row]
                    inputs[variable] = {str(known_periods[0]): value}
        return inputs

    def _subsample_weight_period(self, time_period: str | int | Period) -> Period:
        """Use dataset input weights if the requested period has no source.

        A calculated default is not evidence of available sampling weights.
        Check the input/formula paths, rather than comparing values with the
        default, so a formula intentionally returning uniform weights is kept.
        """
        requested = periods.period(time_period)
        variable = self.tax_benefit_system.get_variable("household_weight")
        calculation_period = (
            requested.this_year
            if variable.definition_period == YEAR and requested.unit == MONTH
            else requested
        )
        calculation_periods = (
            requested.get_subperiods(MONTH)
            if variable.definition_period == MONTH and requested.unit == YEAR
            else [calculation_period]
        )
        input_period = (
            periods.period(ETERNITY)
            if variable.definition_period == ETERNITY
            else calculation_period
        )
        inputs = self._get_set_input_periods("household_weight")
        has_formula = (
            any(
                variable.get_formula(value) is not None for value in calculation_periods
            )
            or variable.adds
            or variable.subtracts
            or variable.is_neutralized
        )
        can_uprate = variable.uprating is not None and any(
            source.unit == variable.definition_period
            and source.start < calculation_period.start
            for source in inputs
        )
        can_carry = (
            self.tax_benefit_system.auto_carry_over_input_variables
            and variable.calculate_output is None
            and any(source.start <= calculation_period.start for source in inputs)
        )
        if (
            requested in inputs
            or input_period in inputs
            or any(value in inputs for value in calculation_periods)
            or has_formula
            or can_uprate
            or can_carry
        ):
            return requested
        dataset_period = _checked_period(self.dataset.time_period).start.period(
            variable.definition_period
        )
        if dataset_period in inputs:
            return dataset_period
        msg = (
            f"No household_weight source is available for {requested}, "
            f"and no input weights exist for dataset period {dataset_period}."
        )
        raise ValueError(msg)

    def subsample(
        self,
        n: int | None = None,
        frac: float | None = None,
        seed: int | str | None = None,
        time_period: str | int | Period | None = None,
        quantize_weights: bool = True,
    ) -> Simulation:
        """Quantize the simulation to a smaller size by sampling households.

        Rebuild from the holder's recorded input tiers, including inputs of
        formula-backed variables. Calculate household weights for
        ``time_period`` to choose the sample, falling back to dataset-period
        input weights when that period has no input, formula, uprating or
        carry-over source. Rescale each input weight column to preserve its
        own entity's total using the memberships exported for the rebuild.
        Calculated weights and other formula results are recomputed on the
        sample. Calculation branches are recreated on its populations;
        baseline policy is kept.
        Recorded inputs take precedence. Otherwise the sample keeps the
        loaded person IDs, group memberships and roles, even when no
        variable represents them. Membership labels identify sampled groups.
        Reloading the sampled DataFrame preserves those labels while it
        retains its metadata. Ordinary flat files number groups from zero.

        Args:
            n (int, optional): The number of households to sample. Defaults to
                None; ``ValueError`` is raised if neither ``n`` nor ``frac`` is given.
            frac (float, optional): The fraction of households to sample. Defaults to
                None.
            seed (int, optional): The key used to seed the random number generator.
                Defaults to the dataset name.
            time_period (str, optional): Sample households based on their weight in this
                time period. Defaults to the default calculation period.
            quantize_weights (bool, optional): If True, draw households with
                probability proportional to their weight, and set each weight
                to the number of times its household was drawn; if False, draw
                households with equal probability, and multiply each weight by
                that number. Either way, each weight column is then rescaled
                to keep its entity's total. Defaults to True.

        Raises ``ReadOnlySimulationError`` on a read-only simulation (see
        :meth:`make_read_only`).

        Returns:
            Simulation: The quantized simulation.

        """
        refuse_on_read_only(self, "subsample")
        default_calculation_period = self.default_calculation_period
        # Set default key if not provided
        if seed is None:
            seed = self.dataset.name

        # Set default time period if not provided
        if time_period is None:
            time_period = self.default_calculation_period

        # Subsampling rebuilds the simulation from what it was given: every
        # value loaded from the dataset or set with ``set_input``, including
        # for variables that have a formula (structural IDs, for instance).
        # Calculated values are left out. Reloaded as inputs they would
        # replace their formulas for good, so later results (after a reform,
        # or carried over to another year) would depend on what happened to
        # be calculated before subsampling.
        df = self._to_person_dataframe(self._get_set_input_periods)

        # These are loaded population leaves, not calculated ID formulas.
        # A simulation built from populations may have no stored ID inputs.
        self._retain_population_structure(df)

        # Flat-file loading can infer households from membership IDs even
        # when the household ID variable has a formula. Use the same leaves
        # for selection without materializing a calculated ID input.
        household_id_columns = [
            column for column in df if column.startswith("household_id__")
        ]
        if not household_id_columns:
            household_id_columns = [
                column for column in df if column.startswith("person_household_id__")
            ]
        df_household_id_column = household_id_columns[0]

        # Sampling needs the requested year's weight even when it was
        # calculated rather than supplied as an input. Use it for selection
        # without adding it to the data that will be reloaded as inputs.
        sampling_df = df[[df_household_id_column]].copy()
        sampling_df["household_weight"] = np.asarray(
            self.calculate(
                "household_weight",
                self._subsample_weight_period(time_period),
                map_to="person",
            )
        )
        h_df = sampling_df.groupby(df_household_id_column).first()
        h_ids = pd.Series(h_df.index)
        if n is None and frac is None:
            msg = "Either n or frac must be provided."
            raise ValueError(msg)
        if n is None:
            n = int(len(h_ids) * frac)
        h_weights = pd.Series(h_df["household_weight"].values)

        frac = n / len(h_ids)

        # Seed the random number generators for reproducibility
        random.seed(str(seed))
        state = random.randint(0, 2**32 - 1)  # noqa: S311  # a seeded draw for a reproducible sample, not for security
        np.random.seed(state)  # noqa: NPY002  # a Generator would draw other values for the same seed

        h_ids = h_ids[h_weights > 0]
        h_weights = h_weights[h_weights > 0]

        # Sample household IDs based on their weights
        chosen_household_ids = pd.Series(
            np.random.choice(  # noqa: NPY002  # a Generator would draw other values
                h_ids,
                n,
                p=(
                    h_weights.to_numpy() / h_weights.to_numpy().sum()
                    if quantize_weights
                    else None
                ),
                replace=True,
            )
        )

        subset_df, household_counts = self._rows_of_households(
            df, df_household_id_column, chosen_household_ids
        )
        self._rescale_subsample_weights(
            subset_df, household_counts, quantize_weights=quantize_weights
        )

        df = subset_df

        self._rebuild_from_subsample(df)

        self.default_calculation_period = default_calculation_period
        return cast("Simulation", self)

    def _retain_population_structure(self, df: pd.DataFrame) -> None:
        """Add to ``df`` the person IDs, group memberships and roles it lacks."""
        person_key = self.persons.entity.key
        self._retain_structure_column(df, f"{person_key}_id", self.persons.ids)
        for entity in self.tax_benefit_system.group_entities:
            population = self.populations[entity.key]
            self._retain_structure_column(
                df,
                f"{person_key}_{entity.key}_id",
                population.ids[population.members_entity_id],
            )
            role_name = f"{person_key}_{entity.key}_role"
            role_variable = self.tax_benefit_system.get_variable(role_name)
            roles = np.broadcast_to(population.members_role, self.persons.count)
            if role_variable is not None and role_variable.value_type is int:
                role_values = [
                    entity.flattened_roles.index(role)
                    if role in entity.flattened_roles
                    else 0
                    for role in roles
                ]
            else:
                role_values = [getattr(role, "key", "") for role in roles]
            self._retain_structure_column(df, role_name, role_values)

    def _retain_structure_column(
        self, df: pd.DataFrame, name: str, values: ArrayLike
    ) -> None:
        """Add ``values`` to ``df`` as variable ``name``, unless it has it."""
        variable = self.tax_benefit_system.get_variable(name)
        if any(column.split("__")[0] == name for column in df):
            return
        structural_period = (
            ETERNITY
            if variable is None or variable.definition_period == ETERNITY
            else _checked_period(self.dataset.time_period).start.period(
                variable.definition_period
            )
        )
        df[f"{name}__{structural_period}"] = values

    def _rows_of_households(
        self,
        df: pd.DataFrame,
        household_id_column: str,
        chosen_household_ids: pd.Series,
    ) -> tuple[pd.DataFrame, pd.Series | pd.DataFrame]:
        """Return the chosen households' rows, and how often each was chosen."""
        household_id_to_count = {}
        for household_id in chosen_household_ids:
            if household_id not in household_id_to_count:
                household_id_to_count[household_id] = 0
            household_id_to_count[household_id] += 1

        subset_df = cast(
            "pd.DataFrame",
            df[df[household_id_column].isin(chosen_household_ids)].copy(),
        )

        household_counts = subset_df[household_id_column].map(
            lambda household_id: household_id_to_count.get(household_id, 0)
        )
        return subset_df, household_counts

    def _rescale_subsample_weights(
        self,
        subset_df: pd.DataFrame,
        household_counts: pd.Series | pd.DataFrame,
        *,
        quantize_weights: bool,
    ) -> None:
        """Rescale each weight column of ``subset_df`` to its input total."""
        # Conserve each source column's native entity total. Group weights
        # repeat on person rows, so summing those rows counts larger groups
        # more often. The loader reads each retained group's first member;
        # that member can differ from its original first member when another
        # group partition crosses the sampled households. Group by the same
        # exported membership the rebuild reads, including later overrides.

        for col in subset_df.columns:
            if "weight__" in col:
                self._rescale_weight_column(
                    subset_df, col, household_counts, quantize_weights=quantize_weights
                )

    def _rescale_weight_column(
        self,
        subset_df: pd.DataFrame,
        col: str,
        household_counts: pd.Series | pd.DataFrame,
        *,
        quantize_weights: bool,
    ) -> None:
        """Rescale weight column ``col`` to its entity's input total."""
        person_key = self.persons.entity.key
        variable_name, weight_period = col.split("__")
        entity = self.tax_benefit_system.get_variable(variable_name).entity
        target_total_weight = np.asarray(
            self._get_recorded_input_array(variable_name, periods.period(weight_period))
        ).sum()
        if target_total_weight == 0:
            subset_df[col] = 0.0
            return
        if not quantize_weights:
            subset_df[col] *= household_counts.to_numpy()
        else:
            subset_df[col] = household_counts.to_numpy()
        if entity.is_person:
            selected_total = subset_df[col].to_numpy().sum()
        else:
            membership_column = next(
                column
                for column in subset_df
                if column.split("__")[0] == f"{person_key}_{entity.key}_id"
            )
            memberships = subset_df[membership_column].to_numpy()
            _, first_retained = np.unique(memberships, return_index=True)
            selected_total = subset_df[col].to_numpy()[first_retained].sum()
        if selected_total == 0:
            msg = (
                f"Cannot preserve {col} total: the retained entities have "
                "zero weight. Use quantize_weights=True or a different sample."
            )
            raise ValueError(msg)
        subset_df[col] *= target_total_weight / selected_total

    def _rebuild_from_subsample(self, df: pd.DataFrame) -> None:
        """Rebuild the simulation, and its baseline, from the sampled rows."""
        # A root population (see ``RootPopulation``) has no members, so the
        # households drawn take none of its records with them: it is kept
        # whole, with its inputs and weights as they were.
        kept_roots = {
            key: self.populations[key]
            for key in sorted(_root_entity_keys(self.tax_benefit_system))
            if key in self.populations
        }
        kept_root_inputs = {
            entry
            for entry in getattr(self, "_user_input_keys", set())
            if self.tax_benefit_system.variables.get(entry[0]) is not None
            and self.tax_benefit_system.variables[entry[0]].entity.key in kept_roots
        }
        # Supplied current-law values were saved for the whole population and
        # no longer match its IDs.
        self._drop_supplied_current_law("the simulation was subsampled")
        # Rebuilding replaces storage, its input record, and store history.
        df.attrs[_PRESERVE_GROUP_IDS] = True
        self.dataset = Dataset.from_dataframe(df, self.dataset.time_period)
        self._store_history = StoreHistory()
        self._user_input_keys = set()
        self.build_from_dataset()
        for key, population in kept_roots.items():
            kept = population.clone(cast("Simulation", self))
            self.populations[key] = kept
            setattr(self, key, kept)
        self._user_input_keys.update(kept_root_inputs)

        # Purge ``_fast_cache`` entries populated by ``to_input_dataframe``
        # above. Those arrays were computed against the pre-subsample
        # populations, so their shapes (e.g. 41314 households) no longer
        # match the rebuilt populations (e.g. 669 after subsample).
        # ``build_from_dataset`` only rebuilds populations and holders;
        # the simulation-level fast cache is independent and must be
        # cleared explicitly or the stale entries bypass ``_calculate``
        # (see the short-circuit at the top of ``calculate``) and surface
        # as "size X != Y = count" projection errors.
        self._invalidate_all_caches()

        # Other branches still contain the pre-subsample populations. Forget
        # them so a formula's next ``get_branch`` starts from the new sample.
        # Keep the baseline long enough to preserve its policy below.
        self.branches = {
            name: branch for name, branch in self.branches.items() if name == "baseline"
        }
        self._rebuild_subsampled_baseline()

    def _rebuild_subsampled_baseline(self) -> None:
        """Rebuild a baseline branch that was built, from the new sample."""
        # Ensure a baseline branch that was built has the new data. A
        # current-law copy not built yet is built from the new sample when it
        # is first needed.
        current_law = self._current_law_source()
        replaced = self.branches.get("baseline")
        if (
            replaced is not None
            and current_law.owner is self
            and current_law.simulation is replaced
            and not current_law.assigned
        ):
            # The current-law copy core built: build it again from the new
            # sample, with ``_build_current_law_simulation`` (which a country
            # package may override), in a new record, as the other path makes.
            del self.branches["baseline"]
            current_law = _CurrentLawSource(cast("Simulation", self), compares=True)
            self.__dict__["_current_law"] = current_law
            current_law.get(make_read_only=False)
        elif replaced is not None:
            # A baseline branch assigned to ``baseline``, or registered under
            # the name: rebuild it from the subsampled simulation, keeping its
            # tax-benefit system. Previously the saved system was assigned to
            # ``self.branches["tax_benefit_system"]`` (a stray dict key), so the
            # rebuilt baseline branch kept the reform system and
            # reform-vs-baseline comparisons after ``subsample`` compared the
            # reform against itself.
            baseline_tax_benefit_system = replaced.tax_benefit_system
            del self.branches["baseline"]
            baseline = self._make_current_law_branch(baseline_tax_benefit_system)
            if current_law.compares:
                self.__dict__["_current_law"] = _CurrentLawSource(
                    cast("Simulation", self),
                    compares=True,
                    simulation=baseline,
                    assigned=current_law.assigned,
                )


class NpEncoder(json.JSONEncoder):
    def default(self, obj: object) -> object:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)
