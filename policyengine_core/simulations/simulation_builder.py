import copy
import operator
import typing
from collections.abc import Iterator
from datetime import datetime
from typing import TYPE_CHECKING, Any

import dpath.util
import numpy as np
from numpy.typing import ArrayLike

from policyengine_core import periods
from policyengine_core.data_storage.joint_input import _JointInput
from policyengine_core.entities import Entity, Role
from policyengine_core.errors import (
    PeriodMismatchError,
    SituationParsingError,
    VariableNotFoundError,
)
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders import set_input_divide_by_period
from policyengine_core.holders.holder import Holder
from policyengine_core.periods import Instant, Period
from policyengine_core.populations import GroupPopulation, Population
from policyengine_core.simulations.helpers import (
    _get_person_count,
    check_type,
    transform_to_strict_syntax,
)
from policyengine_core.simulations.period_input_allocation import (
    allocate_period_amounts,
)
from policyengine_core.simulations.simulation import Simulation
from policyengine_core.variables import Variable

if TYPE_CHECKING:
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )

_PeriodInputs = dict[Period, np.ndarray]
_PreparedInputs = tuple[_PeriodInputs, _PeriodInputs]


def group_positions(
    group_ids: ArrayLike, persons_group_ids: ArrayLike, entity_key: str = "group"
) -> np.ndarray:
    """Return the position in ``group_ids`` of each person's group.

    ``members_entity_id`` indexes the arrays of a group population, which
    follow the order ``group_ids`` were declared in. A person belongs to the
    group whose declared ID equals theirs, wherever that group sits in the
    declared order and whether or not other groups have members.

    IDs match only when they are equal as values: IDs of different kinds
    (say, 64-bit integers and floats, or signed and unsigned integers) are
    compared one by one, because converting them to a common NumPy type can
    make different IDs equal.

    Raises:
        ValueError: if the declared IDs repeat, or a person belongs to an ID
            that was not declared.

    """
    group_ids = np.asarray(group_ids)
    persons_group_ids = np.asarray(persons_group_ids)
    if (
        group_ids.dtype.kind == persons_group_ids.dtype.kind
        and group_ids.dtype.kind in "biufUS"
    ):
        # Within one kind, NumPy compares without losing precision.
        return _group_positions_by_sorting(group_ids, persons_group_ids, entity_key)
    return _group_positions_by_lookup(group_ids, persons_group_ids, entity_key)


def _group_positions_by_sorting(
    group_ids: np.ndarray, persons_group_ids: np.ndarray, entity_key: str
) -> np.ndarray:
    sorter = np.argsort(group_ids, kind="stable")
    sorted_ids = group_ids[sorter]
    repeated = sorted_ids[1:][sorted_ids[1:] == sorted_ids[:-1]]
    if len(repeated) > 0:
        _raise_repeated_group_ids(entity_key, np.unique(repeated).tolist())
    positions = np.searchsorted(sorted_ids, persons_group_ids)
    declared = positions < len(sorted_ids)
    declared[declared] = sorted_ids[positions[declared]] == persons_group_ids[declared]
    if not declared.all():
        _raise_undeclared_group_ids(
            entity_key,
            int((~declared).sum()),
            np.unique(persons_group_ids[~declared]).tolist(),
        )
    return sorter[positions]


def _group_positions_by_lookup(
    group_ids: np.ndarray, persons_group_ids: np.ndarray, entity_key: str
) -> np.ndarray:
    position_of = {}
    repeated = []
    try:
        for position, group_id in enumerate(group_ids.tolist()):
            if group_id in position_of:
                repeated.append(group_id)
            else:
                position_of[group_id] = position
        if repeated:
            _raise_repeated_group_ids(entity_key, list(dict.fromkeys(repeated)))
        positions = np.fromiter(
            (position_of.get(group_id, -1) for group_id in persons_group_ids.tolist()),
            dtype=np.intp,
            count=len(persons_group_ids),
        )
    except TypeError as error:
        raise ValueError(
            f"Person {entity_key} IDs ({persons_group_ids.dtype}) cannot be "
            f"matched with the declared {entity_key} IDs ({group_ids.dtype})."
        ) from error
    undeclared = positions < 0
    if undeclared.any():
        _raise_undeclared_group_ids(
            entity_key,
            int(undeclared.sum()),
            list(dict.fromkeys(persons_group_ids[undeclared].tolist())),
        )
    return positions


def _raise_repeated_group_ids(entity_key: str, repeated: list) -> None:
    raise ValueError(
        f"{entity_key} IDs must be unique, but these repeat: {repeated[:5]}."
    )


def _raise_undeclared_group_ids(entity_key: str, count: int, undeclared: list) -> None:
    raise ValueError(
        f"{count} person(s) belong to {entity_key} IDs that were not "
        f"declared: {undeclared[:5]}."
    )


def _divided_subperiods(period: Period, unit: str) -> Iterator[Period]:
    # Match the divide helper's start-anchored buckets, including when a shorter
    # input to a yearly variable occupies one whole yearly bucket.
    end = period.start.offset(period.size, period.unit)
    subperiod = period.start.period(unit)
    while subperiod.start < end:
        # Monthly and yearly storage keys ignore the day of the start.
        yield Instant((subperiod.start.year, subperiod.start.month, 1)).period(unit)
        subperiod = subperiod.offset(1)


def _uses_joint_divide(variable: Variable) -> bool:
    return (
        variable.set_input is set_input_divide_by_period
        and variable.value_type in (float, int)
        and not variable.is_neutralized
        and variable.definition_period in (periods.MONTH, periods.YEAR)
    )


def _joint_windows(
    variable: Variable, inputs: _PeriodInputs, holder: Holder | None
) -> tuple[list[Period], dict[Period, tuple[int, int]]]:
    """Find overlapping groups with no existing input on any of their buckets."""
    unit = variable.definition_period
    # Same-unit multi-period inputs currently go straight to holder storage.
    buckets = {
        period: tuple(
            bucket
            for bucket in _divided_subperiods(period, unit)
            if variable.end is None or bucket.start.date <= variable.end
        )
        for period in inputs
        if period.unit != unit or period.size == 1
    }
    subperiods = sorted(
        {bucket for span in buckets.values() for bucket in span},
        # Rolling yearly buckets only intersect other buckets starting in the
        # same month. Keep each such sequence contiguous.
        key=lambda bucket: (bucket.start.month if unit == periods.YEAR else 0, bucket),
    )
    positions = {period: index for index, period in enumerate(subperiods)}
    windows_by_period = {
        period: (positions[span[0]], positions[span[-1]] + 1)
        for period, span in buckets.items()
        if span
    }
    ordered = sorted(windows_by_period, key=windows_by_period.__getitem__)
    windows = [windows_by_period[period] for period in ordered]
    selected_buckets = []
    selected_windows = {}
    for start, end, group in _overlapping_runs(windows, list(range(len(windows)))):
        if len(group) == 1:
            continue
        span = subperiods[start:end]
        # The incremental helper preserves existing inputs in this group.
        if holder is not None and any(
            holder.has_stored_input(bucket) for bucket in span
        ):
            continue
        shift = start - len(selected_buckets)
        selected_buckets.extend(span)
        for index in group:
            left, right = windows[index]
            selected_windows[ordered[index]] = (left - shift, right - shift)
    return selected_buckets, selected_windows


def _allocate_overlapping_inputs(
    variable: Variable,
    inputs: _PeriodInputs,
    supplied: _PeriodInputs,
    size: int,
    holder: Holder | None,
) -> _PreparedInputs:
    """Prepare ordinary declarations and jointly allocated elementary inputs."""
    if (
        not _uses_joint_divide(variable)
        or len(inputs) <= 1
        or any(period.unit == periods.ETERNITY for period in inputs)
        or all(period.unit == variable.definition_period for period in inputs)
    ):
        return inputs, {}

    subperiods, window_by_period = _joint_windows(variable, inputs, holder)
    if not window_by_period:
        return inputs, {}

    ordinary = {
        period: array
        for period, array in inputs.items()
        if period not in window_by_period
    }
    ordered = sorted(
        window_by_period,
        # Native elementary inputs take precedence for signed zeros.
        key=lambda period: (
            window_by_period[period],
            period.unit == variable.definition_period,
            period,
        ),
    )
    windows = [window_by_period[period] for period in ordered]
    totals, masks = _joint_totals(variable, inputs, supplied, size, ordered)
    divided = np.stack([variable.default_array(size) for _ in subperiods])
    missing = np.ones(divided.shape, dtype=bool)
    for row in range(size):
        selected = np.flatnonzero(masks[row]).tolist()
        for start, end, group in _overlapping_runs(windows, selected):
            divided[start:end, row] = allocate_period_amounts(
                variable.name, [windows[i] for i in group], totals[group, row]
            )
            missing[start:end, row] = False

    elementary = {}
    for period, values, mask in zip(subperiods, divided, missing, strict=True):
        if not mask.any():
            elementary[period] = values.copy()
        elif not mask.all():
            elementary[period] = _JointInput(values.copy(), mask=mask.copy())
    return ordinary, elementary


def _joint_totals(
    variable: Variable,
    inputs: _PeriodInputs,
    supplied: _PeriodInputs,
    size: int,
    overlapping: list[Period],
) -> tuple[np.ndarray, np.ndarray]:
    arrays = [np.atleast_1d(inputs[period]) for period in overlapping]
    if any(array.shape != (size,) for array in arrays):
        message = f"Expected one {variable.name} input per entity for {size} entities."
        raise ValueError(message)
    totals = np.stack([np.ma.getdata(array) for array in arrays]).astype(
        variable.dtype, copy=False
    )
    full = np.ones(size, dtype=bool)
    masks = np.stack(
        [
            supplied.get(period, full) & ~np.ma.getmaskarray(array)
            for period, array in zip(overlapping, arrays, strict=True)
        ],
        axis=1,
    )
    if np.isnan(totals.T[masks]).any():
        message = (
            f'Unable to set value for variable "{variable.name}", '
            "as the input contains NaN values."
        )
        raise ValueError(message)

    return totals, masks


def _overlapping_runs(
    windows: list[tuple[int, int]], selected: list[int]
) -> Iterator[tuple[int, int, list[int]]]:
    first = 0
    while first < len(selected):
        start, end = windows[selected[first]]
        stop = first + 1
        while stop < len(selected) and windows[selected[stop]][0] < end:
            end = max(end, windows[selected[stop]][1])
            stop += 1
        yield start, end, selected[first:stop]
        first = stop


class SimulationBuilder:
    def __init__(self):
        self.default_period: Period = (
            None  # Simulation period used for variables when no period is defined
        )
        self.persons_plural: str = (
            None  # Plural name for person entity in current tax and benefits system
        )

        # JSON input - Memory of known input values. Indexed by variable or axis name.
        self.input_buffer: dict[str, dict[str, np.ndarray]] = {}
        self._supplied_divide_inputs: dict[str, dict[str, np.ndarray]] = {}
        self.populations: dict[Entity.key, Population] = {}
        # JSON input - Number of items of each entity type. Indexed by entities plural names. Should be consistent with ``entity_ids``, including axes.
        self.entity_counts: dict[Entity.plural, int] = {}
        # JSON input - typing.List of items of each entity type. Indexed by entities plural names. Should be consistent with ``entity_counts``.
        self.entity_ids: dict[Entity.plural, list[int]] = {}

        # Links entities with persons. For each person index in persons ids list, set entity index in entity ids id. E.g.: self.memberships[entity.plural][person_index] = entity_ids.index(instance_id)
        self.memberships: dict[Entity.plural, list[int]] = {}
        self.roles: dict[Entity.plural, list[int]] = {}

        self.variable_entities: dict[Variable.name, Entity] = {}

        self.axes = [[]]
        self.has_axes = False
        self.axes_entity_counts: dict[Entity.plural, int] = {}
        self.axes_entity_ids: dict[Entity.plural, list[int]] = {}
        self.axes_memberships: dict[Entity.plural, list[int]] = {}
        self.axes_roles: dict[Entity.plural, list[int]] = {}

    def build_from_dict(
        self,
        tax_benefit_system: "TaxBenefitSystem",
        input_dict: dict,
        simulation: Simulation = None,
    ) -> Simulation:
        """Build a simulation from ``input_dict``. Optionally overwrites an existing simulation.

        This method uses :any:`build_from_entities` if entities are fully specified, or :any:`build_from_variables` if not.
        """
        refuse_on_read_only(simulation, "SimulationBuilder.build_from_dict")

        input_dict = self.explicit_singular_entities(tax_benefit_system, input_dict)
        if any(
            key in tax_benefit_system.entities_plural() for key in input_dict.keys()
        ):
            simulation = self.build_from_entities(
                tax_benefit_system, input_dict, simulation
            )
        else:
            simulation = self.build_from_variables(
                tax_benefit_system, input_dict, simulation
            )

        # A subclass that replaces ``__init__`` has no record until an input is
        # stored.
        recorded_input_names = {
            name
            for name, _branch_name, _period in getattr(
                simulation, "_user_input_keys", ()
            )
        }
        simulation.input_variables = [
            name
            for name in simulation.tax_benefit_system.variables
            if name in recorded_input_names
        ]

        return simulation

    def build_from_entities(
        self,
        tax_benefit_system: "TaxBenefitSystem",
        input_dict: dict,
        simulation: Simulation = None,
    ) -> Simulation:
        """Build a simulation from a Python dict ``input_dict`` fully specifying entities.

        Examples:
        >>> simulation_builder.build_from_entities({
            'persons': {'Javier': { 'salary': {'2018-11': 2000}}},
            'households': {'household': {'parents': ['Javier']}}
            })

        """
        refuse_on_read_only(simulation, "SimulationBuilder.build_from_entities")
        input_dict = copy.deepcopy(input_dict)

        if simulation is None:
            simulation = Simulation(
                tax_benefit_system=tax_benefit_system,
                populations=tax_benefit_system.instantiate_entities(),
            )

        # Register variables so get_variable_entity can find them
        for variable_name, _variable in tax_benefit_system.variables.items():
            self.register_variable(
                variable_name,
                simulation.get_variable_population(variable_name).entity,
            )

        check_type(input_dict, dict, ["error"])
        input_dict = tax_benefit_system.preprocess_situation(
            input_dict, self.default_period
        )
        if not isinstance(input_dict, dict):
            raise TypeError(
                f"{type(tax_benefit_system).__name__}.preprocess_situation must "
                f"return a dict, not {type(input_dict).__name__}."
            )
        axes = input_dict.pop("axes", None)

        unexpected_entities = [
            entity
            for entity in input_dict
            if entity not in tax_benefit_system.entities_plural()
        ]
        if unexpected_entities:
            unexpected_entity = unexpected_entities[0]
            raise SituationParsingError(
                [unexpected_entity],
                "".join(
                    [
                        "Some entities in the situation are not defined in the loaded tax and benefit system.",
                        "These entities are not found: {0}.",
                        "The defined entities are: {1}.",
                    ]
                ).format(
                    ", ".join(unexpected_entities),
                    ", ".join(tax_benefit_system.entities_plural()),
                ),
            )
        persons_json = input_dict.get(tax_benefit_system.person_entity.plural, None)

        if not persons_json:
            raise SituationParsingError(
                [tax_benefit_system.person_entity.plural],
                f"No {tax_benefit_system.person_entity.key} found. At least one {tax_benefit_system.person_entity.key} must be defined to run a simulation.",
            )

        persons_ids = self.add_person_entity(simulation.persons.entity, persons_json)

        for entity_class in tax_benefit_system.group_entities:
            instances_json = input_dict.get(entity_class.plural)
            if instances_json is not None:
                self.add_group_entity(
                    self.persons_plural,
                    persons_ids,
                    entity_class,
                    instances_json,
                )
            else:
                self.add_default_group_entity(persons_ids, entity_class)

        if axes:
            self.axes = axes
            self.expand_axes()

        populations = [simulation.persons]
        populations.extend(
            simulation.populations[entity.key]
            for entity in tax_benefit_system.group_entities
        )
        self._finalize_populations(populations, input_dict)
        return simulation

    def _finalize_populations(
        self, populations: list[Population], input_dict: dict
    ) -> None:
        # Resolve all joint allocations before changing the simulation. Keep
        # the legacy write order for holders on their usual input paths.
        plans = [self._plan_population_inputs(population) for population in populations]
        for population, plan in zip(populations, plans, strict=True):
            try:
                self._apply_population_inputs(population, plan)
            except PeriodMismatchError as e:
                self.raise_period_mismatch(
                    population.entity, input_dict.get(population.entity.plural, {}), e
                )

    def build_from_variables(
        self,
        tax_benefit_system: "TaxBenefitSystem",
        input_dict: dict,
        simulation: Simulation = None,
    ) -> Simulation:
        """Build a simulation from a Python dict ``input_dict`` describing variables values without expliciting entities.

        This method uses :any:`build_default_simulation` to infer an entity structure

        Example:
        >>> simulation_builder.build_from_variables(
            {'salary': {'2016-10': 12000}}
            )

        """
        refuse_on_read_only(simulation, "SimulationBuilder.build_from_variables")
        count = _get_person_count(input_dict)
        simulation = self.build_default_simulation(
            tax_benefit_system, count, simulation
        )
        for variable, value in input_dict.items():
            if isinstance(value, dict):
                dated_inputs = value
            else:
                if self.default_period is None:
                    raise SituationParsingError(
                        [variable],
                        "Can't deal with type: expected object. Input variables should be set for specific periods. For instance: {'salary': {'2017-01': 2000, '2017-02': 2500}}, or {'birth_date': {'ETERNITY': '1980-01-01'}}.",
                    )
                dated_inputs = {self.default_period: value}
            for period_value, input_value in dated_inputs.items():
                if isinstance(input_value, list) and any(
                    row is None for row in input_value
                ):
                    prepared = self._mask_variable_input(
                        simulation, variable, period_value, input_value
                    )
                    if prepared is None:
                        continue
                else:
                    prepared = input_value
                simulation.set_input(variable, period_value, prepared)
        return simulation

    def _mask_variable_input(
        self,
        simulation: Simulation,
        variable_name: str,
        period_value: str | int | Period | Instant,
        value: list,
    ) -> list | np.ndarray | None:
        """Restore the missing rows exported as nulls by ``to_input_dict``."""
        period = typing.cast("Period", periods.period(period_value))
        variable = simulation.tax_benefit_system.get_variable(variable_name)
        if (
            variable is None
            or not _uses_joint_divide(variable)
            or period.unit != variable.definition_period
            or period.size != 1
        ):
            return value
        missing = [row is None for row in value]
        population = simulation.get_variable_population(variable_name)
        if all(missing) and len(value) == population.count:
            return None
        data = [variable.default_value if row is None else row for row in value]
        return _JointInput(data, mask=missing)

    def build_default_simulation(
        self,
        tax_benefit_system: "TaxBenefitSystem",
        count: int = 1,
        simulation: Simulation = None,
    ) -> Simulation:
        """Build a simulation where:
            - There are ``count`` persons
            - There are ``count`` instances of each group entity, containing one person
            - Every person has, in each entity, the first role

        Raises:
            TypeError: if ``count`` is not an integer, as ``range(count)``
                would.

        """
        refuse_on_read_only(simulation, "SimulationBuilder.build_default_simulation")

        # ``np.arange`` accepts 2.5 or 2.0, and the simulation then fails in
        # ``sum`` or ``calculate``; ``operator.index`` refuses what ``range``
        # refuses.
        id_count = operator.index(count)
        if simulation is None:
            simulation = Simulation(
                tax_benefit_system=tax_benefit_system,
                populations=tax_benefit_system.instantiate_entities(),
            )
        for population in simulation.populations.values():
            population.count = count
            population.ids = np.arange(id_count, dtype=np.int64)
            if not population.entity.is_person:
                population.members_entity_id = (
                    population.ids
                )  # Each person is its own group entity
        return simulation

    def create_entities(self, tax_benefit_system: "TaxBenefitSystem") -> None:
        self.populations = tax_benefit_system.instantiate_entities()

    def declare_person_entity(
        self, person_singular: str, persons_ids: typing.Iterable
    ) -> None:
        person_instance = self.populations[person_singular]
        person_instance.ids = np.array(persons_ids)
        person_instance.count = len(person_instance.ids)

        self.persons_plural = person_instance.entity.plural

    def declare_entity(
        self, entity_singular: str, entity_ids: typing.Iterable
    ) -> Population:
        entity_instance = self.populations[entity_singular]
        entity_instance.ids = np.array(entity_ids)
        entity_instance.count = len(entity_instance.ids)
        return entity_instance

    def nb_persons(self, entity_singular: str, role: Role = None) -> ArrayLike:
        return self.populations[entity_singular].nb_persons(role=role)

    def join_with_persons(
        self,
        group_population: GroupPopulation,
        persons_group_assignment: ArrayLike,
        roles: typing.Iterable[str],
    ) -> None:
        """Join persons to the groups named by their membership IDs.

        Memberships and roles are supplied in person order. Each membership
        must match a unique declared group ID by value; equal numeric IDs
        may have different dtypes. ``members_entity_id`` indexes the declared
        group order, including groups with no members. An empty assignment
        is supported. ``roles`` must be one dimensional and match the
        membership array's length. Integers index the entity's flattened
        roles; strings match flattened-role keys literally, with unmatched
        keys represented as unrecognized roles. This method does not validate
        role capacity.

        Raises:
            ValueError: if roles are not one dimensional with one entry per
                membership, declared group IDs repeat, or a membership cannot
                be matched by value to a declared group.

        """
        roles_array = np.array(roles)
        if roles_array.ndim != 1 or len(roles_array) != len(persons_group_assignment):
            # ``members_role`` is indexed like ``members_entity_id``: one entry
            # per membership. Other shapes can make queries fail or broadcast incorrectly.
            raise ValueError(
                f"Got {roles_array.size} {group_population.entity.key} role(s) "
                f"for {len(persons_group_assignment)} person(s); give one role "
                "per person."
            )
        group_population.members_entity_id = group_positions(
            group_population.ids,
            persons_group_assignment,
            group_population.entity.key,
        )

        flattened_roles = group_population.entity.flattened_roles
        if np.issubdtype(roles_array.dtype, np.integer):
            group_population.members_role = np.array(flattened_roles)[roles_array]
        elif len(flattened_roles) == 0:
            group_population.members_role = np.int64(0)
        else:
            group_population.members_role = np.select(
                [roles_array == role.key for role in flattened_roles],
                flattened_roles,
            )

    def build(self, tax_benefit_system: "TaxBenefitSystem") -> Simulation:
        return Simulation(
            tax_benefit_system=tax_benefit_system, populations=self.populations
        )

    def explicit_singular_entities(
        self, tax_benefit_system: "TaxBenefitSystem", input_dict: dict
    ) -> dict:
        """Preprocess ``input_dict`` to explicit entities defined using the single-entity shortcut

        Example:
        >>> simulation_builder.explicit_singular_entities(
            {'persons': {'Javier': {}, }, 'household': {'parents': ['Javier']}}
            )
        >>> {'persons': {'Javier': {}}, 'households': {'household': {'parents': ['Javier']}}

        """
        axes = input_dict.get("axes")

        singular_keys = set(input_dict).intersection(
            tax_benefit_system.entities_by_singular()
        )
        if not singular_keys:
            return input_dict

        result = {
            entity_id: entity_description
            for (entity_id, entity_description) in input_dict.items()
            if entity_id in tax_benefit_system.entities_plural()
        }  # filter out the singular entities

        for singular in singular_keys:
            plural = tax_benefit_system.entities_by_singular()[singular].plural
            result[plural] = {singular: input_dict[singular]}

        if axes is not None:
            result["axes"] = axes

        return result

    def add_person_entity(self, entity: Entity, instances_json: dict) -> list[int]:
        """Add the simulation's instances of the persons entity as described in ``instances_json``."""
        check_type(instances_json, dict, [entity.plural])
        entity_ids = list(map(str, instances_json.keys()))
        self.persons_plural = entity.plural
        self.entity_ids[self.persons_plural] = entity_ids
        self.entity_counts[self.persons_plural] = len(entity_ids)

        for instance_id, instance_object in instances_json.items():
            check_type(instance_object, dict, [entity.plural, instance_id])
            self.init_variable_values(entity, instance_object, str(instance_id))

        return self.get_ids(entity.plural)

    def add_default_group_entity(self, persons_ids: ArrayLike, entity: Entity) -> None:
        persons_count = len(persons_ids)
        self.entity_ids[entity.plural] = [entity.key]
        self.entity_counts[entity.plural] = 1
        self.memberships[entity.plural] = np.zeros(persons_count, dtype=np.int32)
        self.roles[entity.plural] = np.repeat(entity.flattened_roles[0], persons_count)

    def add_group_entity(
        self,
        persons_plural: str,
        persons_ids: ArrayLike,
        entity: Entity,
        instances_json: dict,
    ) -> None:
        """Add all instances of one of the model's entities as described in ``instances_json``."""
        check_type(instances_json, dict, [entity.plural])
        entity_ids = list(map(str, instances_json.keys()))

        self.entity_ids[entity.plural] = entity_ids
        self.entity_counts[entity.plural] = len(entity_ids)

        persons_count = len(persons_ids)
        persons_to_allocate = set(persons_ids)
        self.memberships[entity.plural] = np.empty(persons_count, dtype=np.int32)
        self.roles[entity.plural] = np.empty(persons_count, dtype=object)

        variable_inputs = {}
        for instance_id, instance_object in instances_json.items():
            check_type(instance_object, dict, [entity.plural, instance_id])

            variables_json = instance_object.copy()  # Don't mutate function input

            roles_json = {
                role.plural or role.key: transform_to_strict_syntax(
                    variables_json.pop(role.plural or role.key, [])
                )
                for role in entity.roles
            }

            for role_id, role_definition in roles_json.items():
                check_type(
                    role_definition,
                    list,
                    [entity.plural, instance_id, role_id],
                )
                for index, person_id in enumerate(role_definition):
                    entity_plural = entity.plural
                    self.check_persons_to_allocate(
                        persons_plural,
                        entity_plural,
                        persons_ids,
                        person_id,
                        instance_id,
                        role_id,
                        persons_to_allocate,
                        index,
                    )

                    persons_to_allocate.discard(person_id)

            entity_index = entity_ids.index(instance_id)
            role_by_plural = {role.plural or role.key: role for role in entity.roles}

            for role_plural, persons_with_role in roles_json.items():
                role = role_by_plural[role_plural]

                if role.max is not None and len(persons_with_role) > role.max:
                    raise SituationParsingError(
                        [entity.plural, instance_id, role_plural],
                        f"There can be at most {role.max} {role_plural} in a {entity.key}. {len(persons_with_role)} were declared in '{instance_id}'.",
                    )

                for index_within_role, person_id in enumerate(persons_with_role):
                    person_index = persons_ids.index(person_id)
                    self.memberships[entity.plural][person_index] = entity_index
                    person_role = (
                        role.subroles[index_within_role] if role.subroles else role
                    )
                    self.roles[entity.plural][person_index] = person_role

            variable_inputs[instance_id] = variables_json

        if persons_to_allocate:
            entity_ids = entity_ids + list(persons_to_allocate)
            for person_id in persons_to_allocate:
                person_index = persons_ids.index(person_id)
                self.memberships[entity.plural][person_index] = entity_ids.index(
                    person_id
                )
                self.roles[entity.plural][person_index] = entity.flattened_roles[0]
            # Adjust previously computed ids and counts
            self.entity_ids[entity.plural] = entity_ids
            self.entity_counts[entity.plural] = len(entity_ids)

        # Buffer against the full prototype population, including the groups
        # created for unassigned persons. Their omitted input rows stay empty
        # when the whole prototype is repeated for each axis cell.
        for instance_id, variables_json in variable_inputs.items():
            self.init_variable_values(entity, variables_json, instance_id)

        # Convert back to Python array
        self.roles[entity.plural] = self.roles[entity.plural].tolist()
        self.memberships[entity.plural] = self.memberships[entity.plural].tolist()

    def set_default_period(self, period_str: str) -> None:
        if period_str:
            self.default_period = str(periods.period(period_str))
        else:
            # If at absolute worst, no period is specified anywhere,
            # use current year
            self.default_period = periods.period(datetime.now().year)

    def get_input(self, variable: str, period_str: str) -> Any:
        if variable not in self.input_buffer:
            self.input_buffer[variable] = {}
        return self.input_buffer[variable].get(period_str)

    def check_persons_to_allocate(
        self,
        persons_plural,
        entity_plural,
        persons_ids,
        person_id,
        entity_id,
        role_id,
        persons_to_allocate,
        index,
    ):
        check_type(person_id, str, [entity_plural, entity_id, role_id, str(index)])
        if person_id not in persons_ids:
            raise SituationParsingError(
                [entity_plural, entity_id, role_id],
                f"Unexpected value: {person_id}. {person_id} has been declared in {entity_id} {role_id}, but has not been declared in {persons_plural}.",
            )
        if person_id not in persons_to_allocate:
            raise SituationParsingError(
                [entity_plural, entity_id, role_id],
                f"{person_id} has been declared more than once in {entity_plural}",
            )

    def init_variable_values(self, entity, instance_object, instance_id):
        for variable_name, variable_values in instance_object.items():
            path_in_json = [entity.plural, instance_id, variable_name]
            try:
                entity.check_variable_defined_for_entity(variable_name)
            except ValueError as e:  # The variable is defined for another entity
                raise SituationParsingError(path_in_json, e.args[0])
            except VariableNotFoundError as e:  # The variable doesn't exist
                raise SituationParsingError(path_in_json, str(e), code=404)

            instance_index = self.get_ids(entity.plural).index(instance_id)

            if not isinstance(variable_values, dict):
                if self.default_period is None:
                    raise SituationParsingError(
                        path_in_json,
                        "Can't deal with type: expected object. Input variables should be set for specific periods. For instance: {'salary': {'2017-01': 2000, '2017-02': 2500}}, or {'birth_date': {'ETERNITY': '1980-01-01'}}.",
                    )
                variable_values = {self.default_period: variable_values}

            for period_str, value in variable_values.items():
                try:
                    periods.period(period_str)
                except ValueError as e:
                    raise SituationParsingError(path_in_json, e.args[0])
                variable = entity.get_variable(variable_name)
                self.add_variable_value(
                    entity,
                    variable,
                    instance_index,
                    instance_id,
                    period_str,
                    value,
                )

    def add_variable_value(
        self, entity, variable, instance_index, instance_id, period_str, value
    ):
        path_in_json = [entity.plural, instance_id, variable.name, period_str]

        if value is None:
            return

        period_key = str(periods.period(period_str))
        array = self.get_input(variable.name, period_key)

        if array is None:
            array_size = self.get_count(entity.plural)
            array = variable.default_array(array_size)

        try:
            value = variable.check_set_value(value)
        except ValueError as error:
            raise SituationParsingError(path_in_json, *error.args)

        array[instance_index] = value

        self.input_buffer[variable.name][period_key] = array
        if variable.set_input is set_input_divide_by_period:
            masks = self._supplied_divide_inputs.setdefault(variable.name, {})
            if period_key not in masks:
                masks[period_key] = np.zeros(len(array), dtype=bool)
            masks[period_key][instance_index] = True

    def finalize_variables_init(self, population):
        # A read-only simulation's population is refused before anything in it
        # changes (see ``Simulation.make_read_only``).
        refuse_on_read_only(
            getattr(population, "simulation", None),
            "SimulationBuilder.finalize_variables_init",
        )
        self._apply_population_inputs(
            population, self._plan_population_inputs(population)
        )

    def _plan_population_inputs(
        self, population: Population
    ) -> dict[str, _PreparedInputs]:
        """Resolve the population's buffered inputs without changing its holders."""
        plural_key = population.entity.plural
        prototype_size = self.entity_counts.get(plural_key, population.count)
        size = self.axes_entity_counts.get(plural_key, prototype_size)
        repeated_rows = None
        if prototype_size and size != prototype_size:
            repeated_rows = np.tile(np.arange(prototype_size), size // prototype_size)
        plan = {}
        for variable_name, buffer in self.input_buffer.items():
            try:
                population.entity.check_variable_defined_for_entity(variable_name)
            except ValueError:  # A variable defined on another entity.
                continue
            variable = population.entity.get_variable(variable_name)
            inputs, supplied = self._prepare_variable_arrays(
                variable, buffer, prototype_size, repeated_rows
            )
            holder = population.get_existing_holder(variable_name)
            if holder is None or type(holder) is Holder:
                plan[variable_name] = _allocate_overlapping_inputs(
                    variable, inputs, supplied, size, holder
                )
            else:
                plan[variable_name] = (inputs, {})
        return plan

    def _prepare_variable_arrays(
        self,
        variable: Variable,
        buffer: dict[str, np.ndarray],
        prototype_size: int,
        repeated_rows: np.ndarray | None,
    ) -> tuple[_PeriodInputs, _PeriodInputs]:
        inputs = {}
        supplied = {}
        masks = self._supplied_divide_inputs.get(variable.name, {})
        sorted_periods = sorted(
            map(periods.period, buffer), key=periods.key_period_size
        )
        for parsed_period in sorted_periods:
            period = typing.cast("Period", parsed_period)
            if variable.end is not None and period.start.date > variable.end:
                continue
            period_key = str(period)
            values = buffer[period_key]
            if repeated_rows is not None and len(values) == prototype_size:
                values = values[repeated_rows]
            inputs[period] = values
            if period_key in masks:
                mask = masks[period_key]
                if repeated_rows is not None and len(mask) == prototype_size:
                    mask = mask[repeated_rows]
                supplied[period] = mask
        return inputs, supplied

    def _apply_population_inputs(
        self, population: Population, plan: dict[str, _PreparedInputs]
    ) -> None:
        """Publish the population metadata and write its prepared inputs."""
        plural_key = population.entity.plural
        if plural_key in self.entity_counts:
            population.count = self.get_count(plural_key)
            population.ids = self.get_ids(plural_key)
        if plural_key in self.memberships:
            group = typing.cast("GroupPopulation", population)
            group.members_entity_id = np.array(self.get_memberships(plural_key))
            group.members_role = np.array(self.get_roles(plural_key))
        for variable_name, (ordinary, elementary) in plan.items():
            holder = population.get_holder(variable_name)
            for period_value, array in ordinary.items():
                holder.set_input(period_value, array)
            if elementary:
                holder.set_prepared_inputs(elementary)

    def raise_period_mismatch(self, entity, json, e):
        # This error happens when we try to set a variable value for a period that doesn't match its definition period
        # It is only raised when we consume the buffer. We thus don't know which exact key caused the error.
        # We do a basic research to find the culprit path
        culprit_path = next(
            dpath.util.search(
                json,
                f"*/{e.variable_name}/{e.period!s}",
                yielded=True,
            ),
            None,
        )
        if culprit_path:
            path = [entity.plural] + culprit_path[0].split("/")
        else:
            path = [
                entity.plural
            ]  # Fallback: if we can't find the culprit, just set the error at the entities level

        raise SituationParsingError(path, e.message)

    # Returns the total number of instances of this entity, including when there is replication along axes
    def get_count(self, entity_name):
        return self.axes_entity_counts.get(entity_name, self.entity_counts[entity_name])

    # Returns the ids of instances of this entity, including when there is replication along axes
    def get_ids(self, entity_name):
        return self.axes_entity_ids.get(entity_name, self.entity_ids[entity_name])

    # Returns the memberships of individuals in this entity, including when there is replication along axes
    def get_memberships(self, entity_name):
        # Return empty array for the "persons" entity
        return self.axes_memberships.get(
            entity_name, self.memberships.get(entity_name, [])
        )

    # Returns the roles of individuals in this entity, including when there is replication along axes
    def get_roles(self, entity_name):
        # Return empty array for the "persons" entity
        return self.axes_roles.get(entity_name, self.roles.get(entity_name, []))

    def add_parallel_axis(self, axis):
        # All parallel axes have the same count and entity.
        # Search for a compatible axis, if none exists, error out
        self.axes[0].append(axis)

    def add_perpendicular_axis(self, axis):
        # This adds an axis perpendicular to all previous dimensions
        self.axes.append([axis])

    def expand_axes(self):
        # This method should be idempotent & allow change in axes
        perpendicular_dimensions = self.axes

        cell_count = 1
        for parallel_axes in perpendicular_dimensions:
            first_axis = parallel_axes[0]
            axis_count = first_axis["count"]
            cell_count *= axis_count

        # Scale the "prototype" situation, repeating it cell_count times
        for entity_name in self.entity_counts.keys():
            # Adjust counts
            self.axes_entity_counts[entity_name] = (
                self.get_count(entity_name) * cell_count
            )
            # Adjust ids
            original_ids = self.get_ids(entity_name) * cell_count
            # indices should be [0, 0, 0, 1, 1, 1, 2, 2, 2, ...] where each number is repeated axis_entity_count times
            indices = np.repeat(
                np.arange(0, cell_count), self.entity_counts[entity_name]
            )
            adjusted_ids = [id + str(ix) for id, ix in zip(original_ids, indices)]
            self.axes_entity_ids[entity_name] = adjusted_ids
            # Adjust roles
            original_roles = self.get_roles(entity_name)
            adjusted_roles = np.repeat(original_roles, cell_count)
            self.axes_roles[entity_name] = adjusted_roles
            # Adjust memberships, for group entities only
            if entity_name != self.persons_plural:
                original_memberships = self.get_memberships(entity_name)
                # repeat membership, e.g. [1, 0] -> [1, 0, 1, 0, ...]
                repeated_memberships = np.tile(original_memberships, cell_count)
                indices = (
                    np.repeat(np.arange(0, cell_count), len(original_memberships))
                    * self.entity_counts[entity_name]
                )
                adjusted_memberships = (
                    np.array(repeated_memberships) + indices
                ).tolist()
                self.axes_memberships[entity_name] = adjusted_memberships

        # Now generate input values along the specified axes
        # TODO - factor out the common logic here
        if len(self.axes) == 1 and len(self.axes[0]):
            parallel_axes = self.axes[0]
            first_axis = parallel_axes[0]
            axis_count: int = first_axis["count"]
            axis_entity = self.get_variable_entity(first_axis["name"])
            axis_entity_step_size = self.entity_counts[axis_entity.plural]
            # Distribute values along axes
            for axis in parallel_axes:
                axis_index = axis.get("index", 0)
                axis_period = str(
                    periods.period(axis.get("period") or self.default_period)
                )
                axis_name = axis["name"]
                variable = axis_entity.get_variable(axis_name)
                array = self.get_input(axis_name, str(axis_period))
                if array is None:
                    array = variable.default_array(axis_count * axis_entity_step_size)
                elif array.size == axis_entity_step_size:
                    array = np.tile(array, axis_count)
                array[axis_index::axis_entity_step_size] = np.linspace(
                    axis["min"],
                    axis["max"],
                    num=axis_count,
                )
                # Set input
                self._set_axis_input(
                    variable, axis_period, array, axis_index, axis_entity_step_size
                )
        else:
            first_axes_count: list[int] = (
                parallel_axes[0]["count"] for parallel_axes in self.axes
            )
            axes_linspaces = [
                np.linspace(0, axis_count - 1, num=axis_count)
                for axis_count in first_axes_count
            ]
            axes_meshes = np.meshgrid(*axes_linspaces)
            for parallel_axes, mesh in zip(self.axes, axes_meshes):
                first_axis = parallel_axes[0]
                axis_count = first_axis["count"]
                axis_entity = self.get_variable_entity(first_axis["name"])
                axis_entity_step_size = self.entity_counts[axis_entity.plural]
                # Distribute values along the grid
                for axis in parallel_axes:
                    axis_index = axis.get("index", 0)
                    axis_period = str(
                        periods.period(axis.get("period") or self.default_period)
                    )
                    axis_name = axis["name"]
                    variable = axis_entity.get_variable(axis_name)
                    array = self.get_input(axis_name, str(axis_period))
                    if array is None:
                        array = variable.default_array(
                            cell_count * axis_entity_step_size
                        )
                    elif array.size == axis_entity_step_size:
                        array = np.tile(array, cell_count)
                    if axis_count == 1:
                        # Single-point axes: just return the min value for
                        # that axis (previously this divided by zero and
                        # crashed on single-point axes — bug M8).
                        array[axis_index::axis_entity_step_size] = axis["min"]
                    else:
                        array[axis_index::axis_entity_step_size] = axis[
                            "min"
                        ] + mesh.reshape(cell_count) * (axis["max"] - axis["min"]) / (
                            axis_count - 1
                        )
                    self._set_axis_input(
                        variable, axis_period, array, axis_index, axis_entity_step_size
                    )

        self.has_axes = True

    def _set_axis_input(
        self,
        variable: Variable,
        period_key: str,
        array: np.ndarray,
        index: int,
        step: int,
    ) -> None:
        self.input_buffer[variable.name][period_key] = array
        if variable.set_input is set_input_divide_by_period:
            masks = self._supplied_divide_inputs.setdefault(variable.name, {})
            mask = masks.get(period_key)
            if mask is None:
                mask = np.zeros(len(array), dtype=bool)
            elif len(mask) == step:
                mask = np.tile(mask, len(array) // step)
            mask[index::step] = True
            masks[period_key] = mask

    def get_variable_entity(self, variable_name):
        return self.variable_entities[variable_name]

    def register_variable(self, variable_name, entity):
        self.variable_entities[variable_name] = entity
