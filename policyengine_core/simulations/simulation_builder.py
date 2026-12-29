"""The ``SimulationBuilder`` class, which builds a simulation from a situation."""

from __future__ import annotations

import copy
import operator
import typing
from datetime import datetime
from functools import wraps
from typing import TYPE_CHECKING, Any, Concatenate, List, ParamSpec

import numpy as np

from policyengine_core import periods
from policyengine_core.errors import (
    PeriodMismatchError,
    SituationParsingError,
)
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders import partial_inputs
from policyengine_core.holders.holder import (
    _check_input_length,
    _input_period,
    boolean_from_text,
)
from policyengine_core.populations import Population
from policyengine_core.simulations._builder_axes import _AxisExpansion
from policyengine_core.simulations._builder_entities import (
    _buffer_period,
    _EntityDeclaration,
    _input_key,
    group_positions,
)
from policyengine_core.simulations._builder_mixed_inputs import set_mixed_inputs
from policyengine_core.simulations.helpers import (
    _get_person_count,
    check_type,
)
from policyengine_core.simulations.simulation import Simulation, _prepare_inputs

if TYPE_CHECKING:
    from collections.abc import Callable

    from policyengine_core.entities import Entity
    from policyengine_core.periods import Period
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )
    from policyengine_core.variables import Variable

__all__ = ["SimulationBuilder", "group_positions"]


def _protected_counts(
    simulation: Simulation | None, tax_benefit_system: TaxBenefitSystem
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
    builder: SimulationBuilder, protected_counts: dict[str, int]
) -> None:
    """Check all expanded counts before writing the first person."""
    for plural, previous in protected_counts.items():
        if plural in builder.entity_counts:
            _check_count(plural, previous, builder.get_count(plural))


def _check_entity_inputs(
    builder: SimulationBuilder, populations: list[Population]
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


_BuildArgs = ParamSpec("_BuildArgs")


def _snapshot_build_state(builder: SimulationBuilder) -> dict[str, object]:
    """Copy the builder's mutable buffers, keeping model and population identities."""
    # Country tests also bind the build methods to builders with fewer fields.
    state: dict[str, object] = {}
    # ``input_rows`` refers to the arrays in ``input_buffer``, so one memo
    # copies both.
    memo: dict[int, object] = {}
    for name, value in vars(builder).items():
        if name in {"input_buffer", "input_rows", "axes", "_supplied_records"}:
            state[name] = copy.deepcopy(value, memo)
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
    build: Callable[Concatenate[SimulationBuilder, _BuildArgs], Simulation],
) -> Callable[Concatenate[SimulationBuilder, _BuildArgs], Simulation]:
    """Keep the builder's prepared state if any part of a build fails."""

    @wraps(build)
    def wrapped(
        self: SimulationBuilder, *args: _BuildArgs.args, **kwargs: _BuildArgs.kwargs
    ) -> Simulation:
        state = _snapshot_build_state(self)
        try:
            return build(self, *args, **kwargs)
        except BaseException:
            self.__dict__.update(state)
            raise

    return wrapped


def _supplied_records(
    builder: SimulationBuilder,
    variable: Variable,
    period: Period | None,
    values: np.ndarray,
) -> np.ndarray | None:
    # The records that supply ``values``, when the situation gives ``null``
    # for others: the formula calculates those, or without one they keep the
    # default; ``None`` otherwise.
    recorded = getattr(builder, "_supplied_records", None) or {}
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


def _gives_roots(root_entities: list, input_dict: dict) -> bool:
    # Whether a situation gives records of a root entity (``firms:``, say).
    # One that gives no people has no groups either.
    return any(input_dict.get(entity.plural) for entity in root_entities)


def _refuse_axes_on_roots(
    tax_benefit_system: TaxBenefitSystem, root_entities: list, axes: list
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


def _read_boolean_text(
    tax_benefit_system: TaxBenefitSystem, situation: dict[str, Any]
) -> None:
    """Replace "true" and "false" in place, before a country's hook reads them.

    Anything else stays as it is, for the builder to report with its place.
    """
    roles = {
        (entity.plural, role.plural or role.key)
        for entity in tax_benefit_system.group_entities
        for role in getattr(entity, "roles", [])
    }
    rows = (
        (plural, inputs)
        for plural, group in situation.items()
        if isinstance(group, dict)
        for inputs in group.values()
    )
    for plural, inputs in rows:
        if not isinstance(inputs, dict):
            continue
        for name, value in inputs.items():
            if (plural, name) in roles:
                continue
            variable = tax_benefit_system.variables.get(name)
            if variable is None or variable.value_type is not bool:
                continue
            target, keys = (
                (value, list(value)) if isinstance(value, dict) else (inputs, [name])
            )
            for key in keys:
                text = target[key]
                flag = (
                    boolean_from_text(text) if isinstance(text, (str, bytes)) else None
                )
                if flag is not None:
                    target[key] = flag


class SimulationBuilder(_EntityDeclaration, _AxisExpansion):
    """Builds a ``Simulation`` from a situation dictionary.

    A situation lists entities and their inputs (:meth:`build_from_entities`)
    or only variables' inputs (:meth:`build_from_variables`);
    :meth:`build_from_dict` takes either kind. A situation with entities may
    have axes, which repeat it with inputs spaced evenly over ranges. Its
    inputs are kept in ``input_buffer`` and set on the populations once all
    are read.
    """

    def __init__(self) -> None:
        """Make a builder with no inputs, no entities and one empty group of axes."""
        self.default_period: Period = (
            None  # Simulation period used for variables when no period is defined
        )
        self.persons_plural: str = (
            None  # Plural name for person entity in current tax and benefits system
        )

        # JSON input - Memory of known input values. Indexed by variable or axis name.
        self.input_buffer: dict[str, dict[str, np.ndarray]] = {}
        # For an entity that takes partial inputs (see
        # ``policyengine_core.holders.partial_inputs``), by variable and period:
        # whether a situation gives each record a value or ``null``. Beside
        # other records' values, a variable with a formula calculates the
        # ``null`` ones. For people and their groups ``null`` is the default.
        self._supplied_records: dict[str, dict[str, dict[int, bool]]] = {}
        # Which rows gave a value for each period, beside the array they are in.
        self.input_rows = {}
        self.populations: dict[Entity.key, Population] = {}
        # JSON input - Number of items of each entity type. Indexed by entities plural
        # names. Should be consistent with ``entity_ids``, including axes.
        self.entity_counts: dict[Entity.plural, int] = {}
        # JSON input - typing.List of items of each entity type. Indexed by entities
        # plural names. Should be consistent with ``entity_counts``.
        self.entity_ids: dict[Entity.plural, list[int]] = {}

        # Links entities with persons. For each person index in persons ids list, set
        # entity index in entity ids id: for example, the entry at person_index in
        # self.memberships[entity.plural] is entity_ids.index(instance_id).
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
        tax_benefit_system: TaxBenefitSystem,
        input_dict: dict,
        simulation: Simulation = None,
    ) -> Simulation:
        """Build a simulation from ``input_dict``.

        Optionally overwrites an existing simulation.

        This method uses :any:`build_from_entities` if entities are fully specified, or
        :any:`build_from_variables` if not.

        Once a simulation holds inputs or results, updates must keep the same
        number of people and groups of each kind.
        """
        refuse_on_read_only(simulation, "SimulationBuilder.build_from_dict")

        input_dict = self.explicit_singular_entities(tax_benefit_system, input_dict)
        if any(key in tax_benefit_system.entities_plural() for key in input_dict):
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
            for name in self._supplied_records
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
        tax_benefit_system: TaxBenefitSystem,
        input_dict: dict,
        simulation: Simulation = None,
    ) -> Simulation:
        """Build a simulation from a Python dict ``input_dict`` that specifies entities.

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
        for variable_name in tax_benefit_system.variables:
            self.register_variable(
                variable_name,
                simulation.get_variable_population(variable_name).entity,
            )

        check_type(input_dict, dict, ["error"])
        _read_boolean_text(tax_benefit_system, input_dict)
        input_dict = tax_benefit_system.preprocess_situation(
            input_dict, self.default_period
        )
        if not isinstance(input_dict, dict):
            msg = (
                f"{type(tax_benefit_system).__name__}.preprocess_situation must "
                f"return a dict, not {type(input_dict).__name__}."
            )
            raise TypeError(msg)
        axes = input_dict.pop("axes", None)

        self._refuse_unknown_entities(tax_benefit_system, input_dict)
        persons_json = input_dict.get(tax_benefit_system.person_entity.plural, None)
        root_entities = list(getattr(tax_benefit_system, "root_entities", ()))
        roots_only = not persons_json and _gives_roots(root_entities, input_dict)

        if not persons_json and not roots_only:
            raise SituationParsingError(
                [tax_benefit_system.person_entity.plural],
                f"No {tax_benefit_system.person_entity.key} found. At "
                f"least one {tax_benefit_system.person_entity.key} must be "
                "defined to run a simulation.",
            )

        persons_ids = self.add_person_entity(
            simulation.persons.entity, persons_json or {}
        )

        self._add_group_entities(
            tax_benefit_system, persons_ids, input_dict, roots_only=roots_only
        )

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

    def _refuse_unknown_entities(
        self, tax_benefit_system: TaxBenefitSystem, input_dict: dict
    ) -> None:
        """Raise if ``input_dict`` names an entity the system doesn't define."""
        unexpected_entities = [
            entity
            for entity in input_dict
            if entity not in tax_benefit_system.entities_plural()
        ]
        if unexpected_entities:
            unexpected_entity = unexpected_entities[0]
            defined_entities = ", ".join(tax_benefit_system.entities_plural())
            raise SituationParsingError(
                [unexpected_entity],
                "Some entities in the situation are not defined in the loaded tax "
                "and benefit system."
                f"These entities are not found: {', '.join(unexpected_entities)}."
                f"The defined entities are: {defined_entities}.",
            )

    def _add_roots(self, root_entities: list, input_dict: dict) -> None:
        for entity_class in root_entities:
            self._add_root_entity(entity_class, input_dict.get(entity_class.plural))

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
        tax_benefit_system: TaxBenefitSystem,
        input_dict: dict,
        simulation: Simulation = None,
    ) -> Simulation:
        """Build a simulation from a Python dict ``input_dict`` of variables' values.

        ``input_dict`` doesn't make the entities explicit.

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
                        "Can't deal with type: expected object. Input "
                        "variables should be set for specific periods. For "
                        "instance: {'salary': {'2017-01': 2000, '2017-02': "
                        "2500}}, or {'birth_date': {'ETERNITY': "
                        "'1980-01-01'}}.",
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
        tax_benefit_system: TaxBenefitSystem,
        count: int = 1,
        simulation: Simulation = None,
    ) -> Simulation:
        """Build a simulation of ``count`` persons, each in groups of their own.

        Given ``simulation``, its populations are resized instead of building a
        new simulation. In the simulation:

            - There are ``count`` persons
            - There are ``count`` instances of each group entity, containing one person
            - There are ``count`` instances of each root entity (see
              ``RootEntity``), with no members. (A situation with entities
              gives a root only the instances of its own block, if any.)

        Roles are not set. In a new simulation, every person gets, in each
        entity, the default ``GroupPopulation.members_role`` gives on first read:
        ``flattened_roles[0]`` (``first_parent`` in the country template). A
        ``simulation`` passed in keeps any ``members_role`` array it already has:
        persons keep their earlier roles, and when ``count`` differs from the
        earlier number of persons, the array keeps the earlier length.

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

    def create_entities(self, tax_benefit_system: TaxBenefitSystem) -> None:
        """Set ``populations`` to new populations of the system's entities."""
        self.populations = tax_benefit_system.instantiate_entities()

    def build(self, tax_benefit_system: TaxBenefitSystem) -> Simulation:
        """Return a new simulation of ``tax_benefit_system`` over ``populations``."""
        return Simulation(
            tax_benefit_system=tax_benefit_system, populations=self.populations
        )

    def _add_group_entities(
        self,
        tax_benefit_system: TaxBenefitSystem,
        persons_ids: list,
        input_dict: dict,
        *,
        roots_only: bool,
    ) -> None:
        """Add each group entity's block, or its default groups without one."""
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

    def _add_root_entity(self, entity: Entity, instances_json: dict | None) -> None:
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

    def set_default_period(self, period_str: str) -> None:
        """Set ``default_period``, the period of inputs given without one.

        Without ``period_str``, the current calendar year is used.
        """
        if period_str:
            self.default_period = _input_key(period_str)
        else:
            # If at absolute worst, no period is specified anywhere,
            # use current year
            self.default_period = periods.period(datetime.now().astimezone().year)

    def finalize_variables_init(self, population) -> None:
        """Set ``population``'s size, IDs, memberships, roles and buffered inputs.

        The count and IDs (and a group's memberships and roles) come from the
        builder, axes copies included. Each buffered input of the
        population's entity is set on its holder, months before years,
        repeated to fill the population if it has fewer rows; an input for a
        period that starts after the variable's ``end`` is skipped. Where records
        gave a variable for different periods, ``set_mixed_inputs`` sets each
        group of records with the same periods on its own. Raises
        ``ReadOnlySimulationError`` if the population's simulation is
        read-only.
        """
        # Due to set_input mechanism, we must bufferize all inputs, then actually set
        # them,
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
        for variable_name in self.input_buffer:
            try:
                holder = population.get_holder(variable_name)
            except ValueError:  # Wrong entity, we can just ignore that
                continue
            buffer = self.input_buffer[variable_name]
            input_periods = [_buffer_period(key) for key in buffer]
            input_periods.sort(key=periods.key_period_size)
            stride = self.entity_counts.get(plural_key, population.count)
            if set_mixed_inputs(self, holder, input_periods, stride):
                continue
            for period_value in input_periods:
                values = buffer[str(period_value)]
                # Replicates the values in the persons entity when an axis runs
                # along a group entity but not along persons.
                array = np.tile(values, population.count // len(values))
                variable = holder.variable
                supplied = _supplied_records(self, variable, period_value, values)
                # This repeats the check in Simulation.set_input; removing it needs
                # Simulation to handle entities better.
                if (variable.end is None) or (period_value.start.date <= variable.end):
                    if supplied is None or period_value is None:
                        holder.set_input(period_value, array)
                    else:
                        # The input, then the mask, as a package may replace
                        # ``Holder.set_input`` with one that takes no mask.
                        partial_inputs.set_supplied(
                            holder,
                            period_value,
                            (np.tile(supplied, population.count // len(values)), array),
                            holder.set_input,
                        )

    def raise_period_mismatch(
        self, entity: Entity, json: dict, e: PeriodMismatchError
    ) -> typing.NoReturn:
        """Find the original spelling in the row that failed validation."""
        index = e.input_index
        if index is not None:
            index %= self.entity_counts[entity.plural]  # Axes repeat the same rows.
        # A role with the same name holds members, not an input.
        role_names = {role.plural or role.key for role in getattr(entity, "roles", [])}
        for row, (instance_id, inputs) in enumerate((json or {}).items()):
            if e.variable_name in role_names or (index is not None and row != index):
                continue
            values = inputs.get(e.variable_name, {})
            if not isinstance(values, dict):
                values = {self.default_period: values}
            for key, value in reversed(values.items()):
                if value is not None and _input_key(key) == str(e.period):
                    path = [entity.plural, instance_id, e.variable_name, key]
                    raise SituationParsingError(path, e.message) from e
        raise SituationParsingError([entity.plural], e.message) from e

    def register_variable(self, variable_name: str, entity: Entity) -> None:
        """Record that ``variable_name`` belongs to ``entity``."""
        self.variable_entities[variable_name] = entity
