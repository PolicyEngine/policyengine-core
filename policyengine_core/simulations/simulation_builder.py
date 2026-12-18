import copy
import operator
import typing
from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Any, Concatenate, List, ParamSpec

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from policyengine_core import periods
from policyengine_core.entities import Entity, Role
from policyengine_core.errors import (
    PeriodMismatchError,
    SituationParsingError,
    VariableNotFoundError,
)
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders import partial_inputs
from policyengine_core.holders.holder import _check_input_length, _input_period
from policyengine_core.periods import Period
from policyengine_core.populations import GroupPopulation, Population
from policyengine_core.simulations.helpers import (
    _get_person_count,
    check_type,
    transform_to_strict_syntax,
)
from policyengine_core.simulations.simulation import Simulation, _prepare_inputs

if TYPE_CHECKING:
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )

from policyengine_core.variables import Variable


def _id_array(ids: typing.Iterable[object]) -> np.ndarray:
    """Keep text and byte IDs loadable from NumPy dumps without pickle."""
    values = np.array(ids)
    # Pandas can turn fixed-width strings into objects. Let NumPy infer
    # the width again, without coercing mixed IDs to strings.
    if values.dtype.kind == "O" and pd.api.types.infer_dtype(values, skipna=False) in (
        "string",
        "bytes",
    ):
        return np.array(values.tolist())
    return values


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


def _axis_flags(variable: Variable, values: ArrayLike) -> np.ndarray:
    try:
        return variable.parse_boolean_input(values)
    except ValueError as error:
        raise SituationParsingError(["axes", variable.name], str(error)) from error


def _axis_values(
    variable: Variable, axis: dict, count: int, mesh: np.ndarray | None = None
) -> np.ndarray:
    """Validate flags before the axis buffer can cast them to bool."""
    start = axis["min"]
    stop = axis.get("max", start) if count == 1 else axis["max"]
    if variable.value_type is bool:
        # Preserve numeric endpoints: an axis from -1 to 1 crosses zero.
        flags = _axis_flags(variable, [start, stop])
        start, stop = (
            x[()] if isinstance(x, np.ndarray) and x.ndim == 0 else x
            for x in (start, stop)
        )
        if isinstance(start, (str, bytes, np.bool_)):
            start = int(flags[0])
        if isinstance(stop, (str, bytes, np.bool_)):
            stop = int(flags[1])
    if mesh is None:
        values = np.linspace(start, stop, num=count)
    elif count == 1:
        values = np.asarray(start)
    else:
        values = start + mesh.ravel() * (stop - start) / (count - 1)
    return _axis_flags(variable, values) if variable.value_type is bool else values


def _protected_counts(
    simulation: Simulation | None, tax_benefit_system: "TaxBenefitSystem"
) -> dict[str, int]:
    """Capture the supplied simulation's sizes before parsing any inputs."""
    if simulation is None:
        return {}

    plurals = tax_benefit_system.entities_plural()
    populations = [
        pop for pop in simulation.populations.values() if pop.entity.plural in plurals
    ]
    # Rebuilding declared populations can link them to a different simulation.
    # Only the supplied simulation's fast cache belongs to this update.
    if getattr(simulation, "_fast_cache", None) or any(
        map(Population.has_stored_values, populations)
    ):
        return {pop.entity.plural: pop.count for pop in populations}
    return {}


def _check_count(plural: str, previous: int, count: int) -> None:
    if previous != count:
        message = (
            f"Cannot change the number of {plural} from "
            f"{previous} to {count} in a simulation with inputs or results. "
            "Build a new simulation instead."
        )
        raise ValueError(message)


def _check_entity_counts(
    builder: "SimulationBuilder", protected_counts: dict[str, int]
) -> None:
    """Check all expanded counts before writing the first person."""
    for plural, previous in protected_counts.items():
        if plural in builder.entity_counts:
            _check_count(plural, previous, builder.get_count(plural))


def _check_entity_inputs(
    builder: "SimulationBuilder", populations: list[Population]
) -> None:
    """Refuse wrong periods and uneven lengths before installing a population.

    Inputs are checked in the order finalization stores them. A variable's own
    ``set_input`` handler still decides there which lengths it can spread.
    """
    for population in populations:
        entity = population.entity
        for name, buffer in builder.input_buffer.items():
            variable = entity.get_variable(name, check_existence=True)
            if variable.entity.key != entity.key:
                continue
            # Finalization stores through the population's holder, which may
            # keep its own definition.
            variable = population.stored_definition(variable)
            count = builder.get_count(entity.plural)
            for date in sorted(
                buffer, key=lambda date: periods.key_period_size(periods.period(date))
            ):
                when = _input_period(variable, date)
                # Finalization ignores inputs to these variables.
                if variable.is_neutralized or (
                    variable.end is not None and when.start.date > variable.end
                ):
                    continue
                # Finalization reads each period's canonical entry.
                values = buffer[str(periods.period(date))]
                if count % len(values):
                    repeated = np.tile(values, count // len(values))
                    _check_input_length(variable, repeated, count, when)


from datetime import datetime

_BuildArgs = ParamSpec("_BuildArgs")


def _snapshot_build_state(builder: "SimulationBuilder") -> dict[str, object]:
    """Copy the builder's mutable buffers, keeping model and population identities."""
    # Country tests also bind the build methods to builders with fewer fields.
    state: dict[str, object] = {}
    for name, value in vars(builder).items():
        if name in {"input_buffer", "axes", "supplied_records"}:
            state[name] = copy.deepcopy(value)
        elif name in {
            "entity_ids",
            "memberships",
            "roles",
            "axes_entity_ids",
            "axes_memberships",
            "axes_roles",
        }:
            # Copy each list or array without cloning the model's Role objects.
            state[name] = {key: items.copy() for key, items in value.items()}
        elif name in {
            "persons_plural",
            "has_axes",
            "entity_counts",
            "axes_entity_counts",
            "variable_entities",
            "populations",
        }:
            state[name] = copy.copy(value)
    return state


def _rollback_on_failure(
    build: Callable[Concatenate["SimulationBuilder", _BuildArgs], Simulation],
) -> Callable[Concatenate["SimulationBuilder", _BuildArgs], Simulation]:
    """Keep the builder's prepared state if any part of a build fails."""

    @wraps(build)
    def wrapped(
        self: "SimulationBuilder", *args: _BuildArgs.args, **kwargs: _BuildArgs.kwargs
    ) -> Simulation:
        state = _snapshot_build_state(self)
        try:
            return build(self, *args, **kwargs)
        except BaseException:
            self.__dict__.update(state)
            raise

    return wrapped


def _supplied_records(
    builder: "SimulationBuilder",
    variable: Variable,
    period: Period | None,
    values: np.ndarray,
) -> np.ndarray | None:
    # The records that supply ``values``, when the situation gives ``null``
    # for others: the formula calculates those, or without one they keep the
    # default; ``None`` otherwise.
    recorded = getattr(builder, "supplied_records", None) or {}
    by_index = recorded.get(variable.name, {}).get(str(period), {})
    indices = [index for index, given in by_index.items() if not given]
    # A value for a longer period than the variable's is spread by its
    # ``set_input`` helper, and each period it stores keeps the mask.
    if not indices or period is None:
        return None
    # An axis's variable holds a copy of the records for each point on the
    # axes; the situation's records are the first copy.
    step = (getattr(builder, "entity_counts", None) or {}).get(
        variable.entity.plural, len(values)
    )
    copies = len(values) // step if step and len(values) % step == 0 else 1
    supplied = np.ones(len(values), dtype=bool)
    positions = [
        index + copy * step
        for index in indices
        if index < min(step, len(values))
        for copy in range(copies)
    ]
    supplied[positions] = False
    return supplied


def _refuse_axes_on_roots(
    tax_benefit_system: "TaxBenefitSystem", root_entities: list, axes: list
) -> None:
    # Axes replicate the people and their groups. A root population (see
    # ``RootPopulation``) is not replicated, so it cannot be varied along an
    # axis either.
    root_keys = {entity.key for entity in root_entities}
    if not root_keys:
        return
    for parallel_axes in axes:
        for axis in parallel_axes:
            variable = tax_benefit_system.get_variable(axis.get("name"))
            if variable is not None and variable.entity.key in root_keys:
                raise SituationParsingError(
                    ["axes"],
                    f"Cannot vary {axis.get('name')} along an axis: axes "
                    "replicate people and their groups, and "
                    f"{variable.entity.plural} have no members.",
                )


class SimulationBuilder:
    def __init__(self):
        self.default_period: Period = (
            None  # Simulation period used for variables when no period is defined
        )
        self.persons_plural: str = (
            None  # Plural name for person entity in current tax and benefits system
        )

        # JSON input - Memory of known input values. Indexed by variable or axis name.
        self.input_buffer: dict[Variable.name, dict[str(periods.period), np.array]] = {}
        # For an entity that takes partial inputs (see
        # ``policyengine_core.holders.partial_inputs``), by variable and period:
        # whether a situation gives each record a value or ``null``. Beside
        # other records' values, a variable with a formula calculates the
        # ``null`` ones. For people and their groups ``null`` is the default.
        self.supplied_records: dict[str, dict[str, dict[int, bool]]] = {}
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

    @_rollback_on_failure
    def build_from_dict(
        self,
        tax_benefit_system: "TaxBenefitSystem",
        input_dict: dict,
        simulation: Simulation = None,
    ) -> Simulation:
        """Build a simulation from ``input_dict``. Optionally overwrites an existing simulation.

        This method uses :any:`build_from_entities` if entities are fully specified, or :any:`build_from_variables` if not.

        Once a simulation holds inputs or results, updates must keep the same
        number of people and groups of each kind.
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
        # And those some records supplied (partial inputs), which only a
        # ``null`` beside another record's value gives: such a variable is
        # buffered, so its holder exists already.
        recorded_input_names.update(
            name
            for name in self.supplied_records
            if name in self.input_buffer
            and simulation.get_holder(name).get_partial_input_periods(
                simulation.branch_name
            )
        )
        simulation.input_variables = [
            name
            for name in simulation.tax_benefit_system.variables
            if name in recorded_input_names
        ]

        return simulation

    @_rollback_on_failure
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
        protected_counts = _protected_counts(simulation, tax_benefit_system)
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
        root_entities = list(getattr(tax_benefit_system, "root_entities", ()))
        # A situation of root entities alone (``firms:``, say) has no people,
        # and so no groups.
        roots_only = not persons_json and any(
            input_dict.get(entity.plural) for entity in root_entities
        )

        if not persons_json and not roots_only:
            raise SituationParsingError(
                [tax_benefit_system.person_entity.plural],
                f"No {tax_benefit_system.person_entity.key} found. At least one {tax_benefit_system.person_entity.key} must be defined to run a simulation.",
            )

        persons_ids = self.add_person_entity(
            simulation.persons.entity, persons_json or {}
        )

        for entity_class in tax_benefit_system.group_entities:
            instances_json = input_dict.get(entity_class.plural)
            if roots_only:
                self._add_empty_group_entity(entity_class, instances_json)
            elif instances_json is not None:
                self.add_group_entity(
                    self.persons_plural,
                    persons_ids,
                    entity_class,
                    instances_json,
                )
            else:
                self.add_default_group_entity(persons_ids, entity_class)

        if axes:
            _refuse_axes_on_roots(tax_benefit_system, root_entities, axes)
            self.axes = axes
            self.expand_axes()

        # Each root population's records are its own block (``firms:``, say),
        # declared after the axes so that they do not replicate it. Without a
        # block it has none.
        self._add_roots(root_entities, input_dict)
        _check_entity_counts(self, protected_counts)

        populations = [simulation.persons] + [
            simulation.populations[entity_class.key]
            for entity_class in tax_benefit_system.group_entities
        ]
        try:
            _check_entity_inputs(self, populations)
            for population in populations:
                self.finalize_variables_init(population)
        except PeriodMismatchError as error:
            entity = self.get_variable_entity(error.variable_name)
            self.raise_period_mismatch(entity, input_dict.get(entity.plural, {}), error)

        self._finalize_roots(simulation, root_entities, input_dict)

        return simulation

    def _add_roots(self, root_entities: list, input_dict: dict) -> None:
        for entity_class in root_entities:
            self.add_root_entity(entity_class, input_dict.get(entity_class.plural))

    def _finalize_roots(
        self, simulation: Simulation, root_entities: list, input_dict: dict
    ) -> None:
        # Set each root population's records and inputs, as
        # ``build_from_entities`` does for the people and their groups.
        for entity_class in root_entities:
            population = simulation.populations.get(entity_class.key)
            if population is None:
                continue
            try:
                self.finalize_variables_init(population)
            except PeriodMismatchError as e:
                self.raise_period_mismatch(
                    population.entity, input_dict.get(entity_class.plural) or {}, e
                )

    @_rollback_on_failure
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
        inputs = []
        for variable, values in input_dict.items():
            if isinstance(values, dict):
                dated_values = values.items()
            else:
                if self.default_period is None:
                    raise SituationParsingError(
                        [variable],
                        "Can't deal with type: expected object. Input variables should be set for specific periods. For instance: {'salary': {'2017-01': 2000, '2017-02': 2500}}, or {'birth_date': {'ETERNITY': '1980-01-01'}}.",
                    )
                dated_values = [(self.default_period, values)]
            for period, value in dated_values:
                # A later parse can write into an array returned by get_input.
                data = value.copy() if isinstance(value, np.ndarray) else value
                inputs.append((variable, period, data))
        prepared = _prepare_inputs(tax_benefit_system, inputs, count)
        simulation = self.build_default_simulation(
            tax_benefit_system, count, simulation
        )
        # set_input gets each period as written, which a country's override
        # may read, and the value _prepare_inputs checked.
        for (variable, period, _), (_, _, data) in zip(inputs, prepared, strict=True):
            simulation.set_input(variable, period, data)
        return simulation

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
            - There are ``count`` instances of each root entity (see
              ``RootEntity``), with no members. (A situation with entities
              gives a root only the instances of its own block, if any.)

        Raises:
            TypeError: if ``count`` is not an integer, as ``range(count)``
                would.
            ValueError: if ``count`` would resize a population in a simulation
                that already holds inputs or results.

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
        else:
            protected_counts = _protected_counts(simulation, tax_benefit_system)
            for plural, previous in protected_counts.items():
                _check_count(plural, previous, id_count)
        for population in simulation.populations.values():
            population.count = count
            population.ids = np.arange(id_count, dtype=np.int64)
            # A root population (see ``RootPopulation``) has no members.
            if not population.entity.is_person and not getattr(
                population.entity, "is_root", False
            ):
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
        person_instance.ids = _id_array(persons_ids)
        person_instance.count = len(person_instance.ids)

        self.persons_plural = person_instance.entity.plural

    def declare_entity(
        self, entity_singular: str, entity_ids: typing.Iterable
    ) -> Population:
        entity_instance = self.populations[entity_singular]
        entity_instance.ids = _id_array(entity_ids)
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

    def _add_empty_group_entity(self, entity: Entity, instances_json: object) -> None:
        # A group entity with no records, in a situation with no people.
        if instances_json:
            message = (
                f"The situation gives {entity.plural} but no "
                f"{self.persons_plural}: {entity.plural} need members."
            )
            raise SituationParsingError([entity.plural], message)
        self.add_group_entity(self.persons_plural, [], entity, {})

    def declare_root_entity(
        self, entity_singular: str, entity_ids: typing.Iterable
    ) -> Population:
        """Declare the records of a root entity (see ``RootEntity``) by id.

        As ``declare_person_entity`` does for people. A root has no members.

        Raises:
            ValueError: if the entity is not a root entity.

        """
        if not getattr(self.populations[entity_singular].entity, "is_root", False):
            message = (
                f"{entity_singular} is not a root entity: declare it with "
                "declare_person_entity or declare_entity."
            )
            raise ValueError(message)
        return self.declare_entity(entity_singular, entity_ids)

    def add_root_entity(self, entity: Entity, instances_json: dict | None) -> None:
        """Add the instances of a root entity (see ``RootEntity``).

        ``instances_json`` is the root's own block of the situation; without
        one, the root has no instances.
        """
        if instances_json is None:
            instances_json = {}
        check_type(instances_json, dict, [entity.plural])
        entity_ids: list = [str(instance_id) for instance_id in instances_json]
        self.entity_ids[entity.plural] = entity_ids
        self.entity_counts[entity.plural] = len(entity_ids)

        for instance_id, instance_object in instances_json.items():
            check_type(instance_object, dict, [entity.plural, instance_id])
            self.init_variable_values(entity, instance_object, str(instance_id))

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

        self.entity_ids[entity.plural] = entity_ids
        self.entity_counts[entity.plural] = len(entity_ids)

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

            self.init_variable_values(entity, variables_json, instance_id)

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
            self._record_supplied(
                entity, variable, instance_index, period_str, given=False
            )
            return

        array = self.get_input(variable.name, str(period_str))

        if array is None:
            array_size = self.get_count(entity.plural)
            array = variable.default_array(array_size)

        try:
            value = variable.check_set_value(value)
        except ValueError as error:
            raise SituationParsingError(path_in_json, *error.args)

        array[instance_index] = value

        self.input_buffer[variable.name][str(periods.period(period_str))] = array
        self._record_supplied(entity, variable, instance_index, period_str, given=True)

    def _record_supplied(
        self,
        entity: Entity,
        variable: Variable,
        instance_index: int,
        period_str: str,
        *,
        given: bool,
    ) -> None:
        # See ``supplied_records``. One year can be written two ways ("2024"
        # and "year:2024"): a value under either stands over a ``null``.
        records = getattr(self, "supplied_records", None)
        if records is None or not getattr(entity, "takes_partial_inputs", False):
            return
        key = str(periods.period(period_str))
        by_index = records.setdefault(variable.name, {}).setdefault(key, {})
        by_index[instance_index] = given or by_index.get(instance_index, False)

    def finalize_variables_init(self, population):
        # Due to set_input mechanism, we must bufferize all inputs, then actually set them,
        # so that the months are set first and the years last.
        # A read-only simulation's population is refused before anything in it
        # changes (see ``Simulation.make_read_only``).
        refuse_on_read_only(
            getattr(population, "simulation", None),
            "SimulationBuilder.finalize_variables_init",
        )
        plural_key = population.entity.plural
        if plural_key in self.entity_counts:
            population.count = self.get_count(plural_key)
            population.ids = self.get_ids(plural_key)
        if plural_key in self.memberships:
            population.members_entity_id = np.array(self.get_memberships(plural_key))
            population.members_role = np.array(self.get_roles(plural_key))
        for variable_name in self.input_buffer.keys():
            try:
                holder = population.get_holder(variable_name)
            except ValueError:  # Wrong entity, we can just ignore that
                continue
            buffer = self.input_buffer[variable_name]
            unsorted_periods = [
                periods.period(period_str)
                for period_str in self.input_buffer[variable_name].keys()
            ]
            # We need to handle small periods first for set_input to work
            sorted_periods = sorted(unsorted_periods, key=periods.key_period_size)
            for period_value in sorted_periods:
                values = buffer[str(period_value)]
                # Hack to replicate the values in the persons entity
                # when we have an axis along a group entity but not persons
                array = np.tile(values, population.count // len(values))
                variable = holder.variable
                supplied = _supplied_records(self, variable, period_value, values)
                # TODO - this duplicates the check in Simulation.set_input, but
                # fixing that requires improving Simulation's handling of entities
                if (variable.end is None) or (period_value.start.date <= variable.end):
                    if supplied is None or period_value is None:
                        holder.set_input(period_value, array)
                    else:
                        # The input, then the mask, as a package may replace
                        # ``Holder.set_input`` with one that takes no mask.
                        partial_inputs.set_supplied(
                            holder,
                            period_value,
                            np.tile(supplied, population.count // len(values)),
                            lambda when, array=array, holder=holder: holder.set_input(
                                when, array
                            ),
                        )

    def raise_period_mismatch(self, entity, json, e):
        # This error happens when we try to set a variable value for a period that doesn't match its definition period
        # It is only raised when we consume the buffer. We thus don't know which exact key caused the error,
        # so we look for the first instance with a value for that variable and period.
        # A key that names one of the group's roles holds its members, not a value.
        role_names = {role.plural or role.key for role in getattr(entity, "roles", [])}
        for instance_id, instance in (json or {}).items():
            values = instance.get(e.variable_name)
            if values is None or e.variable_name in role_names:
                continue
            if not isinstance(values, dict):
                # A value given without a period uses the default one.
                values = {self.default_period: values}
            for period_str, value in values.items():
                if value is not None and periods.period(period_str) == e.period:
                    raise SituationParsingError(
                        [entity.plural, instance_id, e.variable_name, period_str],
                        e.message,
                    )

        # Fallback: if we can't find the culprit, just set the error at the entities level
        raise SituationParsingError([entity.plural], e.message)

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

    def _axis_target(self, axis: dict[str, Any]) -> tuple[str, str, int]:
        period = axis.get("period")
        if period is None:
            period = self.default_period
        return axis["name"], str(periods.period(period)), axis.get("index", 0)

    def expand_axes(self):
        # This method should be idempotent & allow change in axes
        perpendicular_dimensions = self.axes

        seen: dict[tuple[str, str, int], str] = {}
        cell_count = 1
        for group, parallel_axes in enumerate(perpendicular_dimensions):
            cell_count *= parallel_axes[0]["count"]
            for position, axis in enumerate(parallel_axes):
                target = self._axis_target(axis)
                location = f"group {group}, position {position}"
                if target in seen:
                    name, period, index = target
                    message = (
                        f"Duplicate axes for {name}, period {period}, index {index} "
                        f"at {seen[target]} and {location}."
                    )
                    raise ValueError(message)
                seen[target] = location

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
                axis_name, axis_period, axis_index = self._axis_target(axis)
                variable = axis_entity.get_variable(axis_name)
                array = self.get_input(axis_name, axis_period)
                if array is None:
                    array = variable.default_array(axis_count * axis_entity_step_size)
                elif array.size == axis_entity_step_size:
                    array = np.tile(array, axis_count)
                array[axis_index::axis_entity_step_size] = _axis_values(
                    variable, axis, axis_count
                )
                # Set input
                self.input_buffer[axis_name][axis_period] = array
                # The axis gives its record a value, over a ``null``.
                self._record_supplied(
                    axis_entity, variable, axis_index, axis_period, given=True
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
                    axis_name, axis_period, axis_index = self._axis_target(axis)
                    variable = axis_entity.get_variable(axis_name)
                    array = self.get_input(axis_name, axis_period)
                    if array is None:
                        array = variable.default_array(
                            cell_count * axis_entity_step_size
                        )
                    elif array.size == axis_entity_step_size:
                        array = np.tile(array, cell_count)
                    array[axis_index::axis_entity_step_size] = _axis_values(
                        variable, axis, axis_count, mesh
                    )
                    self.input_buffer[axis_name][axis_period] = array
                    self._record_supplied(
                        axis_entity, variable, axis_index, axis_period, given=True
                    )

        self.has_axes = True

    def get_variable_entity(self, variable_name):
        return self.variable_entities[variable_name]

    def register_variable(self, variable_name, entity):
        self.variable_entities[variable_name] = entity
