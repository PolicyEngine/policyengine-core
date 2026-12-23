"""Hold the population of a group entity, such as households, and its members."""

from collections.abc import Callable, Container
from typing import TYPE_CHECKING, Any, Optional, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from policyengine_core import projectors
from policyengine_core.entities import GroupEntity, Role
from policyengine_core.enums import EnumArray
from policyengine_core.periods.period_ import Period
from policyengine_core.populations.population import Population

if TYPE_CHECKING:
    from policyengine_core.simulations import Simulation


class GroupPopulation(Population):
    """The population of a group entity, such as households, and its members.

    Each member is a person of ``members``: ``members_entity_id`` gives each
    person's group, ``members_role`` their role and ``members_position``
    their position in the group. The methods sum, combine or pick members'
    values for each group, and ``project`` gives each person their group's
    value.
    """

    entity: GroupEntity

    def __init__(self, entity: GroupEntity, members: Population) -> None:
        """Create an empty population of the group ``entity``.

        Its members are persons of ``members``. Which group and role each
        person has is set later, through ``members_entity_id`` and
        ``members_role``.
        """
        super().__init__(entity)
        self.members: Population = members
        self._members_entity_id: NDArray[Any] | None = None
        self._members_role: NDArray[Any] | None = None
        self._members_position: NDArray[Any] | None = None
        self._ordered_members_map: NDArray[Any] | None = None

    def __call__(
        self,
        variable_name: str,
        period: Period = None,
        options: Container[str] | None = None,
    ) -> NDArray[Any]:
        """Calculate ``variable_name`` for each group, for ``period``.

        A person variable is calculated for the members, with ``options``, and
        summed over each group. Any other variable is calculated as by
        ``Population.__call__``.
        """
        variable = self.simulation.tax_benefit_system.variables.get(variable_name)
        # An unknown variable goes on to the population's own call, which
        # names it in a VariableNotFoundError.
        if variable is not None and variable.entity.is_person:
            return self.sum(self.members(variable_name, period, options))
        return super().__call__(variable_name, period, options)

    def clone(
        self,
        simulation: "Simulation",
        members: Population,
        share_arrays: bool = False,
    ) -> "GroupPopulation":
        """Return a copy of the group population for ``simulation`` and ``members``.

        ``members`` is the persons' population in ``simulation``. Each holder
        is cloned for the copy, sharing arrays with ``share_arrays`` as in
        ``Population.clone``. The copy has the same ``count``, ``ids`` and
        membership arrays.
        """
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
    def members_position(self) -> NDArray[Any]:
        """Each person's position in their group, from 0, in person order.

        Unless set, it is computed from ``members_entity_id`` on first read
        and kept. ``None`` while ``members_entity_id`` is not set.
        """
        if self._members_position is None and self._members_entity_id is not None:
            # We could use self.count and self.members.count , but with the current
            # initilization, we are not sure count will be set before members_position
            # is called
            nb_entities = (
                np.max(self.members_entity_id) + 1 if len(self.members_entity_id) else 0
            )
            nb_persons = len(self.members_entity_id)
            self._members_position = np.empty_like(self.members_entity_id)
            counter_by_entity = np.zeros(nb_entities)
            for k in range(nb_persons):
                entity_index = self.members_entity_id[k]
                self._members_position[k] = counter_by_entity[entity_index]
                counter_by_entity[entity_index] += 1

        # The simulation builder sets each person's group before a calculation
        # reads the positions; only a population still being built has none.
        return cast("NDArray[Any]", self._members_position)

    @members_position.setter
    def members_position(self, members_position: NDArray[Any]) -> None:
        self._members_position = members_position

    @property
    def members_entity_id(self) -> NDArray[Any]:
        """The index of each person's group, in person order.

        Setting an empty sequence stores an empty integer array, so that it can
        still index arrays.
        """
        # The simulation builder sets each person's group before a calculation
        # reads it; only a population still being built has none.
        return cast("NDArray[Any]", self._members_entity_id)

    @members_entity_id.setter
    def members_entity_id(self, members_entity_id: ArrayLike | None) -> None:
        if members_entity_id is None:
            self._members_entity_id = None
            return
        # Callers may pass a list, which the role filters can't index.
        member_groups = np.asarray(members_entity_id)
        if len(member_groups) == 0:
            # An empty list or ``numpy.array([])`` is float, and NumPy indexes
            # only with integers (or booleans): keep no members as integers.
            member_groups = np.zeros(0, dtype=np.intp)
        self._members_entity_id = member_groups

    @property
    def members_role(self) -> NDArray[Any]:
        """Each person's role in their group, in person order.

        Unless set, every person gets ``flattened_roles[0]``, on first read: the
        first subrole when the first role has subroles (``first_parent``, not
        ``parent``, in the country template). Setting ``None`` changes nothing.
        """
        if self._members_role is None:
            default_role = self.entity.flattened_roles[0]
            self._members_role = np.repeat(default_role, len(self.members_entity_id))
        return self._members_role

    @members_role.setter
    def members_role(self, members_role: ArrayLike | None) -> None:
        if members_role is not None:
            self._members_role = np.array(members_role)

    @property
    def ordered_members_map(self) -> NDArray[Any]:
        """Indices that order the persons by group (``numpy.argsort``).

        The indices sort ``members_entity_id``, so they group the persons by
        entity. This property only computes the map once and keeps it; to see
        what the map is used for, see the ``value_nth_person`` method.
        """
        if self._ordered_members_map is None:
            self._ordered_members_map = np.argsort(self.members_entity_id)
        return self._ordered_members_map

    def get_role(self, role_name: str) -> Role | None:
        """Return the entity's role whose key is ``role_name``, or ``None``.

        The roles searched are ``flattened_roles``, in which a role with
        subroles is replaced by its subroles.
        """
        return next(
            (role for role in self.entity.flattened_roles if role.key == role_name),
            None,
        )

    #  Aggregation persons -> entity

    @projectors.projectable
    def sum(self, array: NDArray[Any], role: Role | None = None) -> NDArray[Any]:
        """Return the sum of ``array`` for the members of the entity.

        ``array`` must have the dimension of the number of persons in the simulation

        If ``role`` is provided, only the entity member with the given role are taken
        into account.

        Example:
        >>> salaries = household.members('salary', '2018-01')  # [2000, 1500, 0, 0, 0]
        >>> household.sum(salaries)
        >>> array([3500])

        """
        self.entity.check_role_validity(role)
        self.members.check_array_compatible_with_entity(array)
        if role is not None:
            role_filter = self.members.has_role(role)
            return np.bincount(
                self.members_entity_id[role_filter],
                weights=array[role_filter],
                minlength=self.count,
            )
        # Pass ``minlength=self.count`` so the result has one cell per
        # entity even when the highest-indexed entity has zero members.
        # Without it, ``bincount`` returns a shorter array that
        # misaligns downstream broadcasting (bug H4).
        return np.bincount(self.members_entity_id, weights=array, minlength=self.count)

    @projectors.projectable
    def any(self, array: NDArray[Any], role: Role | None = None) -> NDArray[Any]:
        """Return ``True`` if ``array`` is ``True`` for any members of the entity.

        ``array`` must have the dimension of the number of persons in the simulation

        If ``role`` is provided, only the entity member with the given role are taken
        into account.

        Example:
        >>> salaries = household.members('salary', '2018-01')  # [2000, 1500, 0, 0, 0]
        >>> household.any(salaries >= 1800)
        >>> array([True])

        """
        sum_in_entity = self.sum(array, role=role)
        return sum_in_entity > 0

    @projectors.projectable
    def reduce(
        self,
        array: NDArray[Any],
        reducer: Callable,
        neutral_element: ArrayLike,
        role: Role | None = None,
    ) -> NDArray[Any]:
        """Combine the members' values of ``array`` for each group with ``reducer``.

        Each group's result starts at ``neutral_element``. For each position
        in a group, ``reducer(result, values)`` takes the values of the
        persons at that position, and ``neutral_element`` for groups with
        fewer members. With ``role``, members without that role count as
        ``neutral_element``. ``array`` must have one value per person.
        """
        self.members.check_array_compatible_with_entity(array)
        self.entity.check_role_validity(role)
        position_in_entity = self.members_position
        role_filter = self.members.has_role(role) if role is not None else True
        filtered_array = np.where(role_filter, array, neutral_element)

        result = self.filled_array(
            neutral_element
        )  # Neutral value that will be returned if no one with the given role exists.

        # We loop over the positions in the entity
        # Looping over the entities is tempting, but potentielly slow if there are a lot
        # of entities
        # With no persons there is no position, and every entity keeps the neutral
        # element.
        biggest_entity_size = (
            np.max(position_in_entity) + 1 if len(position_in_entity) else 0
        )

        for p in range(biggest_entity_size):
            values = self.value_nth_person(p, filtered_array, default=neutral_element)
            result = reducer(result, values)

        return result

    @projectors.projectable
    def all(self, array: NDArray[Any], role: Role | None = None) -> NDArray[Any]:
        """Return ``True`` if ``array`` is ``True`` for all members of the entity.

        ``array`` must have the dimension of the number of persons in the simulation

        If ``role`` is provided, only the entity member with the given role are taken
        into account.

        Example:
        >>> salaries = household.members('salary', '2018-01')  # [2000, 1500, 0, 0, 0]
        >>> household.all(salaries >= 1800)
        >>> array([False])

        """
        return self.reduce(
            array, reducer=np.logical_and, neutral_element=True, role=role
        )

    @projectors.projectable
    def max(self, array: NDArray[Any], role: Role | None = None) -> NDArray[Any]:
        """Return the maximum value of ``array`` for the entity members.

        ``array`` must have the dimension of the number of persons in the simulation

        If ``role`` is provided, only the entity member with the given role are taken
        into account.

        Example:
        >>> salaries = household.members('salary', '2018-01')  # [2000, 1500, 0, 0, 0]
        >>> household.max(salaries)
        >>> array([2000])

        """
        return self.reduce(
            array,
            reducer=np.maximum,
            neutral_element=-np.inf,
            role=role,
        )

    @projectors.projectable
    def min(self, array: NDArray[Any], role: Role | None = None) -> NDArray[Any]:
        """Return the minimum value of ``array`` for the entity members.

        ``array`` must have the dimension of the number of persons in the simulation

        If ``role`` is provided, only the entity member with the given role are taken
        into account.

        Example:
        >>> salaries = household.members('salary', '2018-01')  # [2000, 1500, 0, 0, 0]
        >>> household.min(salaries)
        >>> array([0])
        >>> # Assuming the 1st two persons are parents
        >>> household.min(salaries, role = Household.PARENT)
        >>> array([1500])

        """
        return self.reduce(
            array,
            reducer=np.minimum,
            neutral_element=np.inf,
            role=role,
        )

    @projectors.projectable
    def nb_persons(self, role: Role | None = None) -> NDArray[Any]:
        """Return the number of persons contained in the entity.

        If ``role`` is provided, only the entity member with the given role are taken
        into account.
        """
        if role:
            if role.subroles:
                role_condition = np.logical_or.reduce(
                    [self.members_role == subrole for subrole in role.subroles]
                )
            else:
                role_condition = self.members_role == role
            return self.sum(role_condition)
        # ``minlength=self.count`` ensures the returned array has one
        # cell per entity even when the highest-indexed entity has
        # zero members (bug H4).
        return np.bincount(self.members_entity_id, minlength=self.count)

    # Projection person -> entity

    @projectors.projectable
    def value_from_person(
        self, array: NDArray[Any], role: Role, default: object = 0
    ) -> NDArray[Any]:
        """Get the value of ``array`` for the person with the unique role ``role``.

        ``array`` must have the dimension of the number of persons in the simulation

        If such a person does not exist, return ``default`` instead

        The result is a vector which dimension is the number of entities

        Raises:
            ValueError: If the role's declared maximum differs from one or is
                unspecified.

        """
        self.entity.check_role_validity(role)
        if role.max != 1:
            msg = (
                "You can only use value_from_person with a role that is "
                f"unique in {self.entity.key}. Role {role.key} is not "
                "unique."
            )
            raise ValueError(msg)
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
    def value_nth_person(
        self, n: int, array: NDArray[Any], default: object = 0
    ) -> NDArray[Any]:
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
        # For households that have at least n persons, set the result as the value of
        # criteria for the person for which the position is n.
        # The map is needed b/c the order of the nth persons of each household in the
        # persons vector is not necessarily the same than the household order.
        result[nb_persons_per_entity > n] = array[members_map][
            positions[members_map] == n
        ]

        if isinstance(array, EnumArray):
            result = EnumArray(result, array.possible_values)

        return result

    @projectors.projectable
    def value_from_first_person(self, array: ArrayLike) -> ArrayLike:
        """Return the value of ``array`` for each group's person at position 0.

        A group with no members gets 0 (see ``value_nth_person``).
        """
        # Callers pass a NumPy array, or a dataset column's pandas array (a
        # StringArray, IntegerArray or Categorical, for example), which has
        # the size, dtype and indexing that value_nth_person uses.
        return self.value_nth_person(0, cast("NDArray[Any]", array))

    # Projection entity -> person(s)

    def project(self, array: NDArray[Any], role: Role | None = None) -> NDArray[Any]:
        """Return each person's value of their group in ``array``.

        ``array`` has one value per group. With ``role``, persons without
        that role get 0.
        """
        self.check_array_compatible_with_entity(array)
        self.entity.check_role_validity(role)
        if role is None:
            return array[self.members_entity_id]
        role_condition = self.members.has_role(role)
        return np.where(role_condition, array[self.members_entity_id], 0)
