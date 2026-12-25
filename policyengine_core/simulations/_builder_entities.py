"""Group positions, and the part of ``SimulationBuilder`` that declares entities."""

from __future__ import annotations

import operator
import typing
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from policyengine_core import periods
from policyengine_core.enums import Enum
from policyengine_core.errors import SituationParsingError, VariableNotFoundError
from policyengine_core.holders import set_input_divide_by_period as divide
from policyengine_core.holders.holder import parse_boolean_input
from policyengine_core.simulations.helpers import (
    check_type,
    transform_to_strict_syntax,
)
from policyengine_core.variables import Variable

if TYPE_CHECKING:
    from collections.abc import Container

    from numpy.typing import ArrayLike

    from policyengine_core.entities import Entity, Role
    from policyengine_core.periods import Period
    from policyengine_core.populations import GroupPopulation, Population
    from policyengine_core.taxbenefitsystems.tax_benefit_system import (
        TaxBenefitSystem,
    )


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


def _buffer_period(value: str | int | Period) -> Period:
    period = periods.period(value)
    if period is None:
        message = f"Invalid input period {value}."
        raise ValueError(message)
    return period


def _input_key(value: str | int | Period) -> str:
    """Reject partial starts before string conversion drops the day."""
    period = _buffer_period(value)
    if period.unit in (periods.MONTH, periods.YEAR) and period.start.day != 1:
        message = f"A {period.unit} cannot start on {period.start}."
        raise ValueError(message)
    return str(period)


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
            # A dict accepts the same NaN object even though it is unequal to itself.
            if operator.ne(group_id, group_id):
                continue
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
        msg = (
            f"Person {entity_key} IDs ({persons_group_ids.dtype}) cannot be "
            f"matched with the declared {entity_key} IDs ({group_ids.dtype})."
        )
        raise ValueError(msg) from error
    undeclared = positions < 0
    if undeclared.any():
        _raise_undeclared_group_ids(
            entity_key,
            int(undeclared.sum()),
            list(dict.fromkeys(persons_group_ids[undeclared].tolist())),
        )
    return positions


def _raise_repeated_group_ids(entity_key: str, repeated: list) -> None:
    msg = f"{entity_key} IDs must be unique, but these repeat: {repeated[:5]}."
    raise ValueError(msg)


def _raise_undeclared_group_ids(entity_key: str, count: int, undeclared: list) -> None:
    msg = (
        f"{count} person(s) belong to {entity_key} IDs that were not "
        f"declared: {undeclared[:5]}."
    )
    raise ValueError(msg)


def _buffer_input(
    builder: _BuilderState, name: str, key: str, row: int | None, array: np.ndarray
) -> None:
    """Buffer the array and note that ``row`` gave its value for this period.

    An array gets no note, because nothing says whose values it holds, if
    something else buffered it or ``row`` is ``None``.
    """
    before = builder.input_buffer[name].get(key)
    builder.input_buffer[name][key] = array
    noted = builder.input_rows.setdefault(name, {})
    known, rows = noted.pop(key, (None, set()))
    if row is None:
        return
    if before is None:
        noted[key] = array, {row}
    elif before is known:
        rows.add(row)
        noted[key] = array, rows


def _extend_group_inputs(builder: _BuilderState, entity: Entity, count: int) -> None:
    """Fill newly created groups before axes repeat the whole situation."""
    for name, buffer in builder.input_buffer.items():
        variable = entity.get_variable(name)
        if variable is None or variable.entity.key != entity.key:
            continue
        if variable.value_type not in (int, float, str, Enum):
            continue
        noted = builder.input_rows.get(name, {})
        for key, array in buffer.items():
            if len(array) >= count:
                continue
            extended = variable.default_array(count).astype(array.dtype, copy=False)
            extended[: len(array)] = array
            if (
                variable.set_input is divide
                and variable.value_type in (int, float)
                and variable.definition_period == periods.MONTH
            ):
                when = _buffer_period(key)
                if when.unit in (periods.MONTH, periods.YEAR):
                    extended[len(array) :] *= when.size_in_months
            buffer[key] = extended
            if key in noted and noted[key][0] is array:
                noted[key] = extended, noted[key][1]


class _BuilderState:
    """Declare the attributes ``SimulationBuilder``'s parts use, and read them."""

    axes: list[list[Any]] | Any
    axes_entity_counts: dict[Any, int]
    axes_entity_ids: dict[Any, list[int]]
    axes_memberships: dict[Any, list[int]]
    axes_roles: dict[Any, list[int]]
    default_period: Period
    entity_counts: dict[Any, int]
    entity_ids: dict[Any, list[int]]
    has_axes: bool
    input_buffer: dict[str, dict[str, np.ndarray]]
    input_rows: dict[str, dict[str, tuple[np.ndarray, set[int]]]]
    memberships: dict[Any, list[int]]
    persons_plural: str
    populations: dict[Any, Population]
    roles: dict[Any, list[int]]
    variable_entities: dict[Any, Entity]

    def get_input(self, variable: str, period_str: str) -> np.ndarray | None:
        """Return the buffered input array of ``variable`` for a period, or ``None``.

        ``period_str`` is the period's key in the input buffer. A variable
        with no buffer yet gets an empty one.
        """
        if variable not in self.input_buffer:
            self.input_buffer[variable] = {}
        return self.input_buffer[variable].get(period_str)

    def _input_array(
        self,
        variable: Variable,
        period_str: str | int | Period,
        size: int,
        value: object = None,
    ) -> tuple[str, np.ndarray]:
        key = _input_key(period_str)
        array = self.get_input(variable.name, key)
        if array is None:
            array = variable.default_array(size)
        # Keep a replayed float32 sum identifiable. A wider total in any
        # row still needs a wide buffer, regardless of the declaration order.
        if (
            variable.set_input is divide
            and variable.value_type in (int, float)
            and array.dtype != np.float64
            and not (variable.value_type is float and type(value) is np.float32)
            and _buffer_period(key).unit != variable.definition_period
        ):
            array = array.astype(np.float64)
        return key, array

    # Returns the total number of instances of this entity, including when there is
    # replication along axes
    def get_count(self, entity_name: str) -> int:
        """Return the number of instances of ``entity_name``, axes copies included."""
        return self.axes_entity_counts.get(entity_name, self.entity_counts[entity_name])

    # Returns the ids of instances of this entity, including when there is replication
    # along axes
    def get_ids(self, entity_name: str) -> list:
        """Return the IDs of the instances of ``entity_name``, axes copies included."""
        return self.axes_entity_ids.get(entity_name, self.entity_ids[entity_name])

    # Returns the memberships of individuals in this entity, including when there is
    # replication along axes
    def get_memberships(self, entity_name: str) -> list[int]:
        """Return the index of each person's instance of ``entity_name``.

        Axes copies are included. The persons entity has no memberships, and
        gets an empty list.
        """
        # Return empty array for the "persons" entity
        return self.axes_memberships.get(
            entity_name, self.memberships.get(entity_name, [])
        )

    # Returns the roles of individuals in this entity, including when there is
    # replication along axes
    def get_roles(self, entity_name: str) -> list:
        """Return each person's role in ``entity_name``, axes copies included.

        The persons entity has no roles, and gets an empty list.
        """
        # Return empty array for the "persons" entity
        return self.axes_roles.get(entity_name, self.roles.get(entity_name, []))

    def get_variable_entity(self, variable_name: str) -> Entity:
        """Return the entity registered for ``variable_name``.

        ``SimulationBuilder.register_variable`` records it.
        """
        return self.variable_entities[variable_name]


class _EntityDeclaration(_BuilderState):
    """Declare persons and groups, their memberships and roles, and their inputs."""

    def declare_person_entity(
        self, person_singular: str, persons_ids: typing.Iterable
    ) -> None:
        """Set the IDs and count of the persons population ``person_singular``.

        Also record the entity's plural name in ``persons_plural``.
        """
        person_instance = self.populations[person_singular]
        person_instance.ids = _id_array(persons_ids)
        person_instance.count = len(person_instance.ids)

        self.persons_plural = person_instance.entity.plural

    def declare_entity(
        self, entity_singular: str, entity_ids: typing.Iterable
    ) -> Population:
        """Set the IDs and count of the ``entity_singular`` population; return it."""
        entity_instance = self.populations[entity_singular]
        entity_instance.ids = _id_array(entity_ids)
        entity_instance.count = len(entity_instance.ids)
        return entity_instance

    def nb_persons(self, entity_singular: str, role: Role = None) -> ArrayLike:
        """Return the number of members of each instance of ``entity_singular``.

        With ``role``, only the members with that role (or one of its
        subroles) count.
        """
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
            # per membership. Other shapes can make queries fail or broadcast
            # incorrectly.
            msg = (
                f"Got {roles_array.size} {group_population.entity.key} role(s) "
                f"for {len(persons_group_assignment)} person(s); give one role "
                "per person."
            )
            raise ValueError(msg)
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

    def explicit_singular_entities(
        self, tax_benefit_system: TaxBenefitSystem, input_dict: dict
    ) -> dict:
        """Expand the single-entity shortcut in ``input_dict`` into plural entities.

        A key of ``input_dict`` that is an entity's singular name describes
        that entity's only instance: the result lists it under the entity's
        plural name, with the singular name as its ID, replacing any entry
        ``input_dict`` has under that plural name. The result keeps the other
        keys that are plural entity names, and ``axes``, and drops any other
        key. ``input_dict`` is returned unchanged when it has no singular key.

        Example:
        >>> simulation_builder.explicit_singular_entities(
            tax_benefit_system,
            {'persons': {'Javier': {}, }, 'household': {'parents': ['Javier']}}
            )
        >>> {'persons': {'Javier': {}},
             'households': {'household': {'parents': ['Javier']}}}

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
        """Add the simulation's persons, as ``instances_json`` describes them."""
        check_type(instances_json, dict, [entity.plural])
        entity_ids = list(map(str, instances_json.keys()))
        self.persons_plural = entity.plural
        self.entity_ids[self.persons_plural] = entity_ids
        self.entity_counts[self.persons_plural] = len(entity_ids)

        for instance_id, instance_object in instances_json.items():
            check_type(instance_object, dict, [entity.plural, instance_id])
            self.init_variable_values(entity, instance_object, str(instance_id))

        # Allocate roles for one cell even if a previous expansion is retained.
        return self.entity_ids[entity.plural]

    def add_default_group_entity(self, persons_ids: ArrayLike, entity: Entity) -> None:
        """Put every person in ``persons_ids`` into one instance of ``entity``.

        The instance's ID is the entity's key. Roles are given in person
        order, filling each of the entity's roles up to its maximum before
        the next; ``SituationParsingError`` is raised if the roles can't hold
        everyone.
        """
        persons_count = len(persons_ids)
        self.entity_ids[entity.plural] = [entity.key]
        self.entity_counts[entity.plural] = 1
        self.memberships[entity.plural] = np.zeros(persons_count, dtype=np.int32)
        self.roles[entity.plural] = self._default_roles(entity, persons_count)

    def _default_roles(self, entity: Entity, count: int) -> list:
        """Fill each role in turn, respecting the same limits as explicit roles."""
        roles = [
            role
            for role in entity.flattened_roles
            for _ in range(count if role.max is None else role.max)
        ]
        if len(roles) < count:
            # The first role would otherwise receive every extra person.
            first = entity.flattened_roles[0]
            excess = count - len(roles)
            instance_id = str(self.get_ids(entity.plural)[0])
            self._check_role_capacity(first, first.max + excess, instance_id)
        return roles[:count]

    @staticmethod
    def _check_role_capacity(role: Role, count: int, instance_id: str) -> None:
        if role.max is not None and count > role.max:
            plural = role.plural or role.key
            raise SituationParsingError(
                [role.entity.plural, instance_id, plural],
                f"There can be at most {role.max} {plural} in a {role.entity.key}. "
                f"{count} were declared in '{instance_id}'.",
            )

    def add_group_entity(
        self,
        persons_plural: str,
        persons_ids: ArrayLike,
        entity: Entity,
        instances_json: dict,
    ) -> None:
        """Add the instances ``instances_json`` lists of one of the model's entities."""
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

                self._check_role_capacity(role, len(persons_with_role), instance_id)

                for index_within_role, person_id in enumerate(persons_with_role):
                    person_index = persons_ids.index(person_id)
                    self.memberships[entity.plural][person_index] = entity_index
                    person_role = (
                        role.subroles[index_within_role] if role.subroles else role
                    )
                    self.roles[entity.plural][person_index] = person_role

            self.init_variable_values(entity, variables_json, instance_id)

        if persons_to_allocate:
            self.place_people_in_no_group(
                persons_ids, persons_to_allocate, entity, entity_ids
            )

        # Convert back to Python array
        self.roles[entity.plural] = self.roles[entity.plural].tolist()
        self.memberships[entity.plural] = self.memberships[entity.plural].tolist()

    def check_persons_to_allocate(
        self,
        persons_plural: str,
        entity_plural: str,
        persons_ids,
        person_id: str,
        entity_id: str,
        role_id: str,
        persons_to_allocate: Container[str],
        index: int,
    ) -> None:
        """Check that ``person_id`` can take a role in the group ``entity_id``.

        Raise ``SituationParsingError`` if ``person_id`` isn't a string, isn't
        one of ``persons_ids``, or isn't in ``persons_to_allocate`` (because
        it already has a role in this entity). ``role_id`` and ``index`` say
        where the ID sits in the situation, for the error's path.
        """
        check_type(person_id, str, [entity_plural, entity_id, role_id, str(index)])
        if person_id not in persons_ids:
            raise SituationParsingError(
                [entity_plural, entity_id, role_id],
                f"Unexpected value: {person_id}. {person_id} has been "
                f"declared in {entity_id} {role_id}, but has not been "
                f"declared in {persons_plural}.",
            )
        if person_id not in persons_to_allocate:
            raise SituationParsingError(
                [entity_plural, entity_id, role_id],
                f"{person_id} has been declared more than once in {entity_plural}",
            )

    def init_variable_values(
        self, entity: Entity, instance_object: dict[str, Any], instance_id: str
    ) -> None:
        """Buffer the input values that ``instance_object`` gives for one instance.

        ``instance_object`` maps variable names to values by period
        (``{period: value}``), or to a single value for the builder's default
        period. Raise ``SituationParsingError`` if a variable doesn't exist or
        belongs to another entity, if a value isn't given by period and there
        is no default period, or if a period isn't valid.
        """
        for variable_name, variable_values in instance_object.items():
            path_in_json = [entity.plural, instance_id, variable_name]
            try:
                entity.check_variable_defined_for_entity(variable_name)
            except ValueError as e:  # The variable is defined for another entity
                raise SituationParsingError(path_in_json, e.args[0]) from e
            except VariableNotFoundError as e:  # The variable doesn't exist
                raise SituationParsingError(path_in_json, str(e), code=404) from e

            instance_index = self.get_ids(entity.plural).index(instance_id)

            values_by_period = variable_values
            if not isinstance(variable_values, dict):
                if self.default_period is None:
                    raise SituationParsingError(
                        path_in_json,
                        "Can't deal with type: expected object. Input "
                        "variables should be set for specific periods. For "
                        "instance: {'salary': {'2017-01': 2000, '2017-02': "
                        "2500}}, or {'birth_date': {'ETERNITY': "
                        "'1980-01-01'}}.",
                    )
                values_by_period = {self.default_period: variable_values}

            for period_str, value in values_by_period.items():
                try:
                    _buffer_period(period_str)
                except ValueError as e:
                    raise SituationParsingError(path_in_json, e.args[0]) from e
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
        self,
        entity: Entity,
        variable: Variable,
        instance_index: int,
        instance_id: str,
        period_str: str | int | Period,
        value: ArrayLike,
    ) -> None:
        """Write one instance's ``value`` of ``variable`` into the input buffer.

        A ``None`` value is skipped. The value is parsed as a boolean if the
        variable is one, checked with the variable's ``check_set_value``, and
        written at ``instance_index`` of the buffered array for
        ``period_str``, which starts from the variable's default values.
        Raise ``SituationParsingError`` if the period is invalid, or if the value
        fails the boolean parsing or the check. A value that passes them but
        that NumPy can't write into one element of the array, such as a list,
        raises NumPy's own error (``ValueError`` for a list) instead.
        """
        path_in_json = [entity.plural, instance_id, variable.name, period_str]

        if value is None:
            return

        try:
            value = parse_boolean_input(variable, period_str, value, path_in_json)
            key, array = self._input_array(
                variable, period_str, self.get_count(entity.plural), value
            )
            check = variable.check_set_value
            if array.dtype == np.float64:
                # Only the built-in check takes a dtype. Let a country
                # override read the original input before checking its result.
                if getattr(check, "__func__", None) is not Variable.check_set_value:
                    value = check(value)
                value = Variable.check_set_value(variable, value, dtype=array.dtype)
            else:
                value = check(value)
        except ValueError as error:
            raise SituationParsingError(path_in_json, *error.args) from error

        array[instance_index] = value

        _buffer_input(self, variable.name, key, instance_index, array)

    def place_people_in_no_group(
        self,
        persons_ids: ArrayLike,
        left_out: set[str],
        entity: Entity,
        entity_ids: list[str],
    ) -> None:
        """Give each person in ``left_out`` a group of their own, in the order listed.

        If the only group given lists nobody, everyone is in it instead, as when no
        group is given.
        """
        # The object dtype keeps ids as they are when some are numbers.
        people = np.asarray(persons_ids, dtype=object).tolist()
        everyone_in_one = len(entity_ids) == 1 and len(left_out) == len(people)
        group_ids = list(entity_ids)
        roles = self._default_roles(entity, len(people) if everyone_in_one else 1)
        for person_id in people:
            if person_id not in left_out:
                continue
            if not everyone_in_one:
                group_id = person_id
                while group_id in group_ids:
                    group_id = f"{group_id}_"
                group_ids.append(group_id)
            person_index = persons_ids.index(person_id)
            self.memberships[entity.plural][person_index] = len(group_ids) - 1
            self.roles[entity.plural][person_index] = roles[
                person_index if everyone_in_one else 0
            ]
        # Adjust previously computed ids and counts
        self.entity_ids[entity.plural] = group_ids
        self.entity_counts[entity.plural] = len(group_ids)
        if len(group_ids) > len(entity_ids):
            _extend_group_inputs(self, entity, len(group_ids))
