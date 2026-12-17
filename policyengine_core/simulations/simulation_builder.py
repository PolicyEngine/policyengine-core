import copy
import operator
from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Concatenate, List, ParamSpec

import numpy as np

from policyengine_core import periods
from policyengine_core.errors import PeriodMismatchError, SituationParsingError
from policyengine_core.errors.read_only_simulation_error import refuse_on_read_only
from policyengine_core.holders.holder import _check_input_length, _input_period
from policyengine_core.periods import Period
from policyengine_core.populations import Population
from policyengine_core.simulations._builder_axes import _AxisExpansion
from policyengine_core.simulations._builder_entities import (
    _EntityDeclaration,
    group_positions,
)
from policyengine_core.simulations.helpers import _get_person_count, check_type
from policyengine_core.simulations.simulation import Simulation, _prepare_inputs

if TYPE_CHECKING:
    from policyengine_core.entities import Entity
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )
    from policyengine_core.variables import Variable

__all__ = ["SimulationBuilder", "group_positions"]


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
    builder: "SimulationBuilder", system: "TaxBenefitSystem"
) -> None:
    """Check every entity and axis before installing the first population."""
    for name, buffer in builder.input_buffer.items():
        variable = system.get_variable(name)
        for date, values in buffer.items():
            _input_period(variable, date)
            if variable.value_type is bool:
                plural = variable.entity.plural
                count = builder.get_count(plural)
                # Finalization repeats a complete set of flags per axis cell.
                # An axis targeting this flag has already expanded it.
                if (
                    builder.has_axes
                    and len(values) == builder.entity_counts[plural]
                    and count % len(values) == 0
                ):
                    continue
                _check_input_length(variable, values, count)


from datetime import datetime

_BuildArgs = ParamSpec("_BuildArgs")


def _snapshot_build_state(builder: "SimulationBuilder") -> dict[str, object]:
    """Copy the builder's mutable buffers, keeping model and population identities."""
    # Country tests also bind the build methods to builders with fewer fields.
    state: dict[str, object] = {}
    for name, value in vars(builder).items():
        if name in {"input_buffer", "axes"}:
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


class SimulationBuilder(_EntityDeclaration, _AxisExpansion):
    def __init__(self):
        self.default_period: Period = (
            None  # Simulation period used for variables when no period is defined
        )
        self.persons_plural: str = (
            None  # Plural name for person entity in current tax and benefits system
        )

        # JSON input - Memory of known input values. Indexed by variable or axis name.
        self.input_buffer: dict[Variable.name, dict[str(periods.period), np.array]] = {}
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

        _check_entity_counts(self, protected_counts)

        try:
            _check_entity_inputs(self, tax_benefit_system)
            self.finalize_variables_init(simulation.persons)
            for entity_class in tax_benefit_system.group_entities:
                self.finalize_variables_init(simulation.populations[entity_class.key])
        except PeriodMismatchError as error:
            entity = self.get_variable_entity(error.variable_name)
            self.raise_period_mismatch(entity, input_dict.get(entity.plural, {}), error)

        return simulation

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
            if not population.entity.is_person:
                population.members_entity_id = (
                    population.ids
                )  # Each person is its own group entity
        return simulation

    def create_entities(self, tax_benefit_system: "TaxBenefitSystem") -> None:
        self.populations = tax_benefit_system.instantiate_entities()

    def build(self, tax_benefit_system: "TaxBenefitSystem") -> Simulation:
        return Simulation(
            tax_benefit_system=tax_benefit_system, populations=self.populations
        )

    def set_default_period(self, period_str: str) -> None:
        if period_str:
            self.default_period = str(periods.period(period_str))
        else:
            # If at absolute worst, no period is specified anywhere,
            # use current year
            self.default_period = periods.period(datetime.now().year)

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
                # TODO - this duplicates the check in Simulation.set_input, but
                # fixing that requires improving Simulation's handling of entities
                if (variable.end is None) or (period_value.start.date <= variable.end):
                    holder.set_input(period_value, array)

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

    def register_variable(self, variable_name, entity):
        self.variable_entities[variable_name] = entity
