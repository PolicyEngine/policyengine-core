from collections.abc import Callable, Container
from typing import TYPE_CHECKING, Any, Optional

import numpy
from numpy.typing import ArrayLike

from policyengine_core import projectors
from policyengine_core.entities import Entity, Role
from policyengine_core.enums import EnumArray
from policyengine_core.periods.period_ import Period
from policyengine_core.populations.population import Population

if TYPE_CHECKING:
    from policyengine_core.simulations import Simulation


class GroupPopulation(Population):
    def __init__(self, entity: Entity, members: Population):
        super().__init__(entity)
        self.members: Population = members
        self._members_entity_id: ArrayLike = None
        self._members_role: ArrayLike = None
        self._members_position: ArrayLike = None
        self._ordered_members_map = None

    def __call__(
        self,
        variable_name: str,
        period: Period = None,
        options: Container[str] | None = None,
    ):
        variable = self.simulation.tax_benefit_system.variables.get(variable_name)
        if variable.entity.is_person:
            return self.sum(self.members(variable_name, period, options))
        return super().__call__(variable_name, period, options)

    def clone(
        self,
        simulation: "Simulation",
        members: Population,
        share_arrays: bool = False,
    ) -> "GroupPopulation":
        result = GroupPopulation(self.entity, members)
        result.simulation = simulation
        # Pass ``result`` (the cloned population) to ``holder.clone`` so the
        # holder's ``.simulation`` reference points at the clone — not at
        # the source. Previously this was ``holder.clone(self)``, which
        # left every group-entity holder on a ``get_branch`` clone
        # pointing back at its parent simulation; that broke ``branch_name``
        # and ``parent_branch`` lookups for group-entity variables
        # (e.g. ``tax_unit_itemizes``) on nested branches.
        sharing = {"share_arrays": True} if share_arrays else {}
        result._holders = {
            variable: holder.clone(result, **sharing)
            for (variable, holder) in self._holders.items()
        }
        result.count = self.count
        result.ids = self.ids
        result._members_entity_id = self._members_entity_id
        result._members_role = self._members_role
        result._members_position = self._members_position
        result._ordered_members_map = self._ordered_members_map
        return result

    @property
    def members_position(self) -> ArrayLike:
        if self._members_position is None and self.members_entity_id is not None:
            # We could use self.count and self.members.count , but with the current initilization, we are not sure count will be set before members_position is called
            nb_entities = (
                numpy.max(self.members_entity_id) + 1
                if len(self.members_entity_id)
                else 0
            )
            nb_persons = len(self.members_entity_id)
            self._members_position = numpy.empty_like(self.members_entity_id)
            counter_by_entity = numpy.zeros(nb_entities)
            for k in range(nb_persons):
                entity_index = self.members_entity_id[k]
                self._members_position[k] = counter_by_entity[entity_index]
                counter_by_entity[entity_index] += 1

        return self._members_position

    @members_position.setter
    def members_position(self, members_position: ArrayLike) -> None:
        self._members_position = members_position

    @property
    def members_entity_id(self) -> ArrayLike:
        return self._members_entity_id

    @members_entity_id.setter
    def members_entity_id(self, members_entity_id: ArrayLike) -> None:
        if members_entity_id is not None and len(members_entity_id) == 0:
            # An empty list or ``numpy.array([])`` is float, and NumPy indexes
            # only with integers (or booleans): keep no members as integers.
            members_entity_id = numpy.zeros(0, dtype=numpy.intp)
        self._members_entity_id = members_entity_id

    @property
    def members_role(self) -> ArrayLike:
        if self._members_role is None:
            default_role = self.entity.flattened_roles[0]
            self._members_role = numpy.repeat(default_role, len(self.members_entity_id))
        return self._members_role

    @members_role.setter
    def members_role(self, members_role: ArrayLike):
        if members_role is not None:
            self._members_role = numpy.array(members_role)

    @property
    def ordered_members_map(self) -> ArrayLike:
        """Mask to group the persons by entity
        This function only caches the map value, to see what the map is used for, see value_nth_person method.
        """
        if self._ordered_members_map is None:
            self._ordered_members_map = numpy.argsort(self.members_entity_id)
        return self._ordered_members_map

    def get_role(self, role_name: str) -> Role:
        return next(
            (role for role in self.entity.flattened_roles if role.key == role_name),
            None,
        )

    #  Aggregation persons -> entity

    @projectors.projectable
    def sum(self, array: ArrayLike, role: Role = None) -> ArrayLike:
        """Return the sum of ``array`` for the members of the entity.

        ``array`` must have the dimension of the number of persons in the simulation

        If ``role`` is provided, only the entity member with the given role are taken into account.

        Example:
        >>> salaries = household.members('salary', '2018-01')  # e.g. [2000, 1500, 0, 0, 0]
        >>> household.sum(salaries)
        >>> array([3500])

        """
        self.entity.check_role_validity(role)
        self.members.check_array_compatible_with_entity(array)
        indexes = numpy.asarray(self.members_entity_id)
        if role is not None:
            role_filter = self.members.has_role(role)
            indexes = indexes[role_filter]
            array = array[role_filter]

        weights = numpy.asarray(array)
        exact_limit = 2**53
        if weights.ndim == 1 and weights.size and weights.dtype.kind in "iu":
            info = numpy.iinfo(weights.dtype)
            dtype_bound = max(abs(info.min), info.max)
            if dtype_bound * weights.size > exact_limit:
                magnitude = max(abs(int(weights.min())), abs(int(weights.max())))
                if magnitude * weights.size > exact_limit:
                    group_size = int(numpy.bincount(indexes).max())
                    if magnitude * group_size > exact_limit:
                        # Python integers keep intermediate sums exact without overflow.
                        result = self.filled_array(0, dtype=object)
                        numpy.add.at(result, indexes, weights.astype(object))
                        return result

        # Pass ``minlength=self.count`` so the result has one cell per
        # entity even when the highest-indexed entity has zero members.
        # Without it, ``bincount`` returns a shorter array that
        # misaligns downstream broadcasting (bug H4).
        return numpy.bincount(indexes, weights=weights, minlength=self.count)

    @projectors.projectable
    def any(self, array: ArrayLike, role: Role = None) -> ArrayLike:
        """Return ``True`` if ``array`` is ``True`` for any members of the entity.

        ``array`` must have the dimension of the number of persons in the simulation

        If ``role`` is provided, only the entity member with the given role are taken into account.

        Example:
        >>> salaries = household.members('salary', '2018-01')  # e.g. [2000, 1500, 0, 0, 0]
        >>> household.any(salaries >= 1800)
        >>> array([True])

        """
        sum_in_entity = self.sum(array, role=role)
        return sum_in_entity > 0

    @projectors.projectable
    def reduce(
        self,
        array: ArrayLike,
        reducer: Callable,
        neutral_element: Any,
        role: Role = None,
    ) -> ArrayLike:
        self.members.check_array_compatible_with_entity(array)
        self.entity.check_role_validity(role)
        role_filter = self.members.has_role(role) if role is not None else True
        if (
            (reducer is numpy.maximum or reducer is numpy.minimum)
            and isinstance(neutral_element, (float, numpy.floating))
            and numpy.isinf(neutral_element)
        ):
            values = numpy.asarray(array)
            if (
                values.ndim == 1
                and values.dtype.kind in "iu"
                and values.dtype.itemsize >= 8
            ):
                selected = values if role is None else values[role_filter]
                if selected.size and (
                    int(selected.min()) < -(2**53) or int(selected.max()) > 2**53
                ):
                    indexes = numpy.asarray(self.members_entity_id)
                    if role is not None:
                        indexes = indexes[role_filter]
                    # Keep exact integers alongside infinity for groups with no match.
                    result = self.filled_array(neutral_element, dtype=object)
                    reducer.at(result, indexes, selected.astype(object))
                    return result

        position_in_entity = self.members_position
        filtered_array = numpy.where(role_filter, array, neutral_element)

        result = self.filled_array(
            neutral_element
        )  # Neutral value that will be returned if no one with the given role exists.

        # We loop over the positions in the entity
        # Looping over the entities is tempting, but potentielly slow if there are a lot of entities
        # With no persons there is no position, and every entity keeps the neutral element.
        biggest_entity_size = (
            numpy.max(position_in_entity) + 1 if len(position_in_entity) else 0
        )

        for p in range(biggest_entity_size):
            values = self.value_nth_person(p, filtered_array, default=neutral_element)
            result = reducer(result, values)

        return result

    @projectors.projectable
    def all(self, array: ArrayLike, role: Role = None) -> ArrayLike:
        """Return ``True`` if ``array`` is ``True`` for all members of the entity.

        ``array`` must have the dimension of the number of persons in the simulation

        If ``role`` is provided, only the entity member with the given role are taken into account.

        Example:
        >>> salaries = household.members('salary', '2018-01')  # e.g. [2000, 1500, 0, 0, 0]
        >>> household.all(salaries >= 1800)
        >>> array([False])

        """
        return self.reduce(
            array, reducer=numpy.logical_and, neutral_element=True, role=role
        )

    @projectors.projectable
    def max(self, array: ArrayLike, role: Role = None) -> ArrayLike:
        """Return the maximum value of ``array`` for the entity members.

        ``array`` must have the dimension of the number of persons in the simulation

        If ``role`` is provided, only the entity member with the given role are taken into account.

        Example:
        >>> salaries = household.members('salary', '2018-01')  # e.g. [2000, 1500, 0, 0, 0]
        >>> household.max(salaries)
        >>> array([2000])

        """
        return self.reduce(
            array,
            reducer=numpy.maximum,
            neutral_element=-numpy.inf,
            role=role,
        )

    @projectors.projectable
    def min(self, array: ArrayLike, role: Role = None) -> ArrayLike:
        """Return the minimum value of ``array`` for the entity members.

        ``array`` must have the dimension of the number of persons in the simulation

        If ``role`` is provided, only the entity member with the given role are taken into account.

        Example:
        >>> salaries = household.members('salary', '2018-01')  # e.g. [2000, 1500, 0, 0, 0]
        >>> household.min(salaries)
        >>> array([0])
        >>> household.min(salaries, role = Household.PARENT)  # Assuming the 1st two persons are parents
        >>> array([1500])

        """
        return self.reduce(
            array,
            reducer=numpy.minimum,
            neutral_element=numpy.inf,
            role=role,
        )

    @projectors.projectable
    def nb_persons(self, role: Role = None) -> ArrayLike:
        """Returns the number of persons contained in the entity.

        If ``role`` is provided, only the entity member with the given role are taken into account.
        """
        if role:
            if role.subroles:
                role_condition = numpy.logical_or.reduce(
                    [self.members_role == subrole for subrole in role.subroles]
                )
            else:
                role_condition = self.members_role == role
            return self.sum(role_condition)
        # ``minlength=self.count`` ensures the returned array has one
        # cell per entity even when the highest-indexed entity has
        # zero members (bug H4).
        return numpy.bincount(self.members_entity_id, minlength=self.count)

    # Projection person -> entity

    @projectors.projectable
    def value_from_person(
        self, array: ArrayLike, role: Role, default: Any = 0
    ) -> ArrayLike:
        """Get the value of ``array`` for the person with the unique role ``role``.

        ``array`` must have the dimension of the number of persons in the simulation

        If such a person does not exist, return ``default`` instead

        The result is a vector which dimension is the number of entities
        """
        self.entity.check_role_validity(role)
        if role.max != 1:
            raise Exception(
                f"You can only use value_from_person with a role that is unique in {self.key}. Role {role.key} is not unique."
            )
        self.members.check_array_compatible_with_entity(array)
        members_map = self.ordered_members_map
        result = self.filled_array(default, dtype=array.dtype)
        if isinstance(array, EnumArray):
            result = EnumArray(result, array.possible_values)
        role_filter = self.members.has_role(role)
        entity_filter = self.any(role_filter)

        result[entity_filter] = array[members_map][role_filter[members_map]]

        return result

    @projectors.projectable
    def value_nth_person(self, n: int, array: ArrayLike, default: Any = 0) -> ArrayLike:
        """Get the value of array for the person whose position in the entity is n.

        Note that this position is arbitrary, and that members are not sorted.

        If the nth person does not exist, return  ``default`` instead.

        The result is a vector which dimension is the number of entities.
        """
        self.members.check_array_compatible_with_entity(array)
        positions = self.members_position
        nb_persons_per_entity = self.nb_persons()
        members_map = self.ordered_members_map
        result = self.filled_array(default, dtype=array.dtype)
        # For households that have at least n persons, set the result as the value of criteria for the person for which the position is n.
        # The map is needed b/c the order of the nth persons of each household in the persons vector is not necessarily the same than the household order.
        result[nb_persons_per_entity > n] = array[members_map][
            positions[members_map] == n
        ]

        if isinstance(array, EnumArray):
            result = EnumArray(result, array.possible_values)

        return result

    @projectors.projectable
    def value_from_first_person(self, array: ArrayLike):
        return self.value_nth_person(0, array)

    # Projection entity -> person(s)

    def project(self, array: ArrayLike, role: Role = None) -> ArrayLike:
        self.check_array_compatible_with_entity(array)
        self.entity.check_role_validity(role)
        if role is None:
            return array[self.members_entity_id]
        role_condition = self.members.has_role(role)
        return numpy.where(role_condition, array[self.members_entity_id], 0)
