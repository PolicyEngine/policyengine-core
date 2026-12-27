"""Hold one entity's members in a simulation, and calculate variables for them."""

import traceback
from collections.abc import Callable, Container
from typing import TYPE_CHECKING, Any, Concatenate, List, Optional, TypeVar, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, DTypeLike, NDArray

from policyengine_core import populations, projectors
from policyengine_core.data_storage._memory_usage import (
    _add_fast_cache_bytes,
    _ByteCounter,
    _fast_cache_arrays,
)
from policyengine_core.entities import Entity, Role
from policyengine_core.holders import Holder
from policyengine_core.periods.period_ import Period
from policyengine_core.populations import config
from policyengine_core.projectors import Projector

if TYPE_CHECKING:
    from policyengine_core.populations import GroupPopulation
    from policyengine_core.simulations import Simulation
    from policyengine_core.variables import Variable

# A role that pairs partners has one subrole for each partner.
_PARTNER_SUBROLE_COUNT = 2


_Owner = TypeVar("_Owner")
_Clone = TypeVar("_Clone")


def _subclasses_add_parameters(
    method: Callable[Concatenate[_Owner, "Simulation", ...], _Clone],
) -> Callable[Concatenate[_Owner, "Simulation", ...], _Clone]:
    """Declare that a subclass's override of ``method`` may take other parameters.

    ``GroupPopulation.clone`` also takes the group's members. An older
    override that takes no ``share_arrays`` still works when
    ``Simulation.clone`` copies arrays, though not in ``Simulation.get_branch``,
    which shares them. A type checker checks a call's simulation, passed by
    position, and its result against this declaration, and compares only an
    override's result with it. ``method`` itself is returned, so calls and
    signatures don't change.
    """
    return method


class Population:
    """The members of one entity in a simulation, and the holders of their values.

    Formulas call a population (``person('salary', period)``) to calculate a
    variable for every member. The population keeps the members' ``count``
    and ``ids``, and a ``Holder`` for each variable, made on first use by
    ``get_holder``. An attribute it does not have, such as
    ``person.household``, is looked up as a projector shortcut.
    """

    def __init__(self, entity: Entity) -> None:
        """Create an empty population of ``entity``, with no simulation yet."""
        # ``Simulation`` sets itself here when it takes the population, before
        # any calculation reads it.
        self.simulation: Simulation = cast("Simulation", None)
        self.entity = entity
        self._holders = {}
        self.count = 0
        self.ids = []

    @_subclasses_add_parameters
    def clone(
        self, simulation: "Simulation", share_arrays: bool = False
    ) -> "Population":
        """Return a copy of the population for ``simulation``.

        Each holder is cloned for the copy; with ``share_arrays``, a clone's
        in-memory storage shares the original's arrays and copies each one
        when it is first read (see ``Holder.clone``). The copy has the same
        ``count`` and the same ``ids`` list.
        """
        result = Population(self.entity)
        result.simulation = simulation
        sharing = {"share_arrays": True} if share_arrays else {}
        result._holders = {
            variable: holder.clone(result, **sharing)
            for (variable, holder) in self._holders.items()
        }
        result.count = self.count
        result.ids = self.ids
        return result

    def has_any_input(self, variable_name: str) -> bool:
        """Return whether any value of ``variable_name`` is stored, on any branch.

        Every stored value counts, calculated or set as an input (see
        ``Holder.get_known_periods``). Makes the variable's holder if there is
        none yet.
        """
        return len(self.get_holder(variable_name).get_known_periods()) > 0

    def has_stored_values(self) -> bool:
        """Return whether any existing holder contains inputs or results."""
        return any(
            holder.get_known_branch_periods() for holder in self._holders.values()
        )

    def stored_after(self, sequence: int) -> list[tuple[str, str, "Period"]]:
        """List what was stored after this sequence number.

        Each item is a variable's name, a branch and a period.
        """
        return [
            (name, branch_name, period)
            for name, holder in self._holders.items()
            for branch_name, period in holder.stored_after(sequence)
        ]

    def empty_array(self) -> np.ndarray:
        """Return a float array of zeros with one value per member."""
        return np.zeros(self.count)

    def filled_array(
        self,
        value: object,
        dtype: DTypeLike | pd.api.extensions.ExtensionDtype | None = None,
    ) -> np.ndarray:
        """Return an array of ``dtype`` that holds ``value`` for every member.

        A pandas extension dtype, such as pandas 3's ``StringDtype``, gives an
        ``object`` array, as ``numpy.full`` cannot make one of those.
        """
        # Handle pandas extension dtypes (e.g., StringDtype in pandas 3)
        # numpy.full() cannot handle these, so convert to object dtype
        if isinstance(dtype, pd.api.extensions.ExtensionDtype):
            dtype = object
        return np.full(self.count, value, dtype)

    def __getattr__(self, attribute: str) -> Any:  # noqa: ANN401  # Pyright also types GroupPopulation attributes read from a Population-typed value with it
        """Return the projector that ``attribute`` names, as in ``person.household``.

        Raise ``AttributeError`` when no projector shortcut matches
        ``attribute``. Also raise it, without looking for a shortcut, for
        ``entity``, ``simulation`` and the names that copy and pickle look up
        while they rebuild a population, since the lookup would recurse there.
        """
        # The shortcut lookup reads ``self.entity`` and ``self.simulation``.
        # They are missing while copy or pickle rebuilds a population (both
        # probe the new, empty instance for ``__setstate__`` before restoring
        # its ``__dict__``), and looking them up would recurse here.
        # Reject protocol probes before shortcut lookup, including when a
        # subclass's entity property reads state that has not been restored.
        if attribute in (
            "entity",
            "simulation",
            "__slots__",
            "__copy__",
            "__deepcopy__",
            "__getstate__",
            "__setstate__",
            "__reduce__",
            "__reduce_ex__",
            "__getnewargs__",
            "__getnewargs_ex__",
        ):
            msg = f"{type(self).__name__!s} has no attribute {attribute!r}"
            raise AttributeError(msg)
        projector = projectors.get_projector_from_shortcut(self, attribute)
        if not projector:
            msg = (
                f"You tried to use the '{attribute}' of "
                f"'{self.entity.key}' but that is not a known attribute."
            )
            raise AttributeError(msg)
        return projector

    def get_index(self, id: str) -> int:
        """Return the position of the member ``id`` in ``ids``.

        This calls ``ids.index``, so it works only when ``ids`` is a list: a
        NumPy array of IDs, as ``build_default_simulation`` stores, raises
        ``AttributeError``.
        """
        return self.ids.index(id)

    # Calculations

    def check_array_compatible_with_entity(self, array: np.ndarray) -> None:
        """Raise ``ValueError`` unless ``array`` has one value per member."""
        if self.count != array.size:
            msg = (
                f"Input {array} is not a valid value for the entity "
                f"{self.entity.key} (size = {array.size} != {self.count} = "
                "count)"
            )
            raise ValueError(msg)

    def check_period_validity(self, variable_name: str, period: Period) -> None:
        """Raise ``ValueError`` if ``period`` is ``None``.

        The message names the file, the line number and the code of the
        call two frames up the stack. That is the formula that asked for
        ``variable_name`` without a period only when it called a person
        population, ``current_law`` on any population, or
        ``Simulation.supplied_current_law_value`` directly. A call of a group
        population, or a call through a projector or a ``PopulationSubset``,
        passes through core's own frames, so the message names core's code
        (``GroupPopulation.__call__`` for a group population).
        """
        if period is None:
            stack = traceback.extract_stack()
            filename, line_number, _function_name, line_of_code = stack[-3]
            msg = f"""
You requested computation of variable "{variable_name}", but you did not specify \
on which period in "{filename}:{line_number}":
    {line_of_code}
When you request the computation of a variable within a formula, you must always \
specify the period as the second parameter. The convention is to call this \
parameter "period". For example:
    computed_salary = person('salary', period).
See more information at <https://openfisca.org/doc/coding-the-legislation/35_periods.html#periods-in-variable-definition>.
"""
            raise ValueError(msg)

    def __call__(
        self,
        variable_name: str,
        period: Period = None,
        options: Container[str] | None = None,
    ) -> NDArray[Any]:
        """Calculate ``variable_name`` for the entity and the period ``period``.

        It uses the variable's formula if it exists.

        Example:
        >>> person('salary', '2017-04')
        >>> array([300.])

        :returns: A numpy array containing the result of the calculation

        """
        self.entity.check_variable_defined_for_entity(variable_name)
        self.check_period_validity(variable_name, period)

        if options is None:
            options = []

        if config.ADD in options and config.DIVIDE in options:
            raise ValueError(
                "Options  config.ADD and  config.DIVIDE are incompatible "
                f"(trying to compute variable {variable_name})".encode()
            )

        from policyengine_core.simulations.microsimulation import (  # noqa: PLC0415  # import cycle: the simulations package imports this module
            Microsimulation,
        )

        calculate_kwargs = {}
        if isinstance(self.simulation, Microsimulation):
            # Internal simulation code shouldn't use weights in order to avoid
            # performance slowdowns.
            calculate_kwargs["use_weights"] = False
        elif "micro" in type(self.simulation).__name__.lower() and not options:
            # Handle the UK class
            calculate_kwargs["unweighted"] = True
        calculate_kwargs["decode_enums"] = False

        if config.ADD in options:
            result = self.simulation.calculate_add(
                variable_name, period, **calculate_kwargs
            )
        elif config.DIVIDE in options:
            result = self.simulation.calculate_divide(
                variable_name, period, **calculate_kwargs
            )
        else:
            # Without weights, ``calculate`` returns an array: the values the
            # simulation stores, or their names where it decodes an enum.
            return cast(
                "NDArray[Any]",
                self.simulation.calculate(variable_name, period, **calculate_kwargs),
            )
        # In a Microsimulation these reads return a MicroSeries. pandas pairs
        # two Series' values by index label, and ``GroupPopulation.project``
        # labels each member's value with its group's position, so combining a
        # projected read with another Series pairs the wrong values or raises.
        # Return a NumPy array, as a Simulation does, and copy it: pandas 3
        # returns a read-only view of a Series' values, and a formula may write
        # to what it reads. ``numpy.array`` copies the values without calling
        # ``MicroSeries.to_numpy`` or ``MicroSeries.values``, and microdf warns
        # on each of those calls that the result carries no weights.
        if isinstance(result, pd.Series):
            return np.array(result)
        # Any other result of ``calculate_add`` or ``calculate_divide`` is an
        # array.
        return cast("NDArray[Any]", result)

    # Helpers

    @projectors.projectable
    def current_law(
        self,
        variable_name: str,
        period: Period = None,
        options: Container[str] | None = None,
    ) -> NDArray[Any]:
        """Calculate ``variable_name`` under current law, for this entity.

        In a simulation that compares with current law (one built with a
        reform, or one of its branches), the value its current-law copy
        calculates (see ``Simulation.current_law_simulation``), which this
        builds if there is none yet and makes read-only (unless it is a
        simulation assigned to ``baseline``, which is kept as it was given). Otherwise
        the
        simulation is current law itself, and this is the same as calling
        the population. ``period`` and ``options`` are as for a call.

        The variable must declare ``current_law_read = True`` in the
        current-law tax-benefit system; otherwise this raises
        ``UndeclaredCurrentLawReadError``. Each call is reported to the
        simulation's tracer, with the variable and period.

        A value supplied to the simulation (see
        ``Simulation.supply_current_law_values``) for that variable and period
        is returned, not writable, without building the copy, when no
        ``options`` are given and the simulation held no input for that
        variable and period when the values were supplied.

        Example, for a variable ``income_tax`` declaring
        ``current_law_read = True``:

        >>> person.current_law('income_tax', '2017-04')
        >>> array([45.])

        Called through a projection (``person.household.current_law(...)``),
        the result is projected as a call's would be. Once the copy is
        read-only, the array returned from it is non-writable, as every array
        a read-only simulation stores: a formula that writes into what it
        read must copy it first.
        """
        # Before anything is built, so a missing period names the caller.
        self.check_period_validity(variable_name, period)
        simulation = self.simulation
        variable = simulation._declared_current_law_variable(
            variable_name, "current_law"
        )
        simulation._report_current_law_call("current_law", variable_name, period)
        source = simulation._current_law_source()
        if not source.compares:
            return self(variable_name, period, options)
        if not options and variable.entity.key == self.entity.key:
            # A supplied value, without building the copy.
            supplied = simulation._supplied_current_law_array(variable, period)
            if supplied is not None:
                # Supplied values are stored arrays, one value per member.
                return cast("NDArray[Any]", supplied)
        current_law_simulation = source.get(make_read_only=True)
        return current_law_simulation.populations[self.entity.key](
            variable_name, period, options
        )

    def has_holder(self, variable_name: str) -> bool:
        """Whether the population has a holder for ``variable_name``.

        Unlike ``get_holder``, asking makes none.
        """
        return variable_name in self._holders

    def get_holder(self, variable_name: str) -> Holder:
        """Return the holder of ``variable_name``'s values, making it on first use.

        Raise ``VariableNotFoundError`` if the system has no such variable,
        and ``ValueError`` if it belongs to another entity. An existing holder
        takes the system's current definition of the variable when its
        storage fits (see ``Holder.fits_definition``).
        """
        self.entity.check_variable_defined_for_entity(variable_name)
        variable = self.entity.get_variable(variable_name)
        holder = self._holders.get(variable_name)
        if holder:
            # The system may have replaced the definition since the holder
            # was made or last bound: a reform's ``apply`` that restores a
            # neutralized variable and then sets its input, or code that
            # changes a branch's system directly.
            holder._follow_definition(variable)
            return holder
        self._holders[variable_name] = holder = Holder(variable, self)
        return holder

    def supplied(
        self,
        variable_name: str,
        period: "Period | str",
        *,
        follow_inputs: bool = False,
    ) -> np.ndarray:
        """Mark the records given ``variable_name`` for ``period`` as an input.

        A boolean array: every record, for an input; the records a partial input's mask
        marks (see ``policyengine_core.holders.partial_inputs``); none, for a
        value the simulation calculated, or with no value stored.

        With ``follow_inputs``, a value uprated or carried to ``period`` from an
        earlier input (``uprating``, or ``auto_carry_over_input_variables``)
        was supplied by the records that supplied that input, as for a table
        loaded once for its data year (see ``Holder.supplied``).
        """
        return self.get_holder(variable_name).supplied(
            period, self.simulation.branch_name, follow_inputs=follow_inputs
        )

    def stored_definition(self, variable: "Variable") -> "Variable":
        """Return the definition an input to ``variable`` is stored under.

        An existing holder keeps its own definition when ``variable`` changes
        its entity or ``ETERNITY`` storage (see ``get_holder``). This makes
        and binds no holder.
        """
        holder = self._holders.get(variable.name)
        if holder is None or holder.fits_definition(variable):
            return variable
        return holder.variable

    def get_memory_usage(self, variables: list[str] | None = None) -> dict:
        """Return the memory the population's holders keep in use, by variable.

        Each block of memory is counted once, in the ``total_nb_bytes`` of
        the first holder (in the order the holders were made) whose values
        refer to it; each later one reports it in ``shared_nb_bytes``. Then
        the simulation's fast cache: memory that only it holds for a
        variable is added to that holder's ``total_nb_bytes`` and
        ``fast_cache_nb_bytes`` (see :meth:`Holder.get_memory_usage`).

        With ``variables``, only those holders are reported, and
        ``total_nb_bytes`` is the sum of theirs. Each holder's figures are the
        ones reported without ``variables``.
        """
        counter = _ByteCounter()
        by_variable = self._memory_usage(counter)
        for variable_name, arrays in _fast_cache_arrays(
            self.simulation, by_variable
        ).items():
            _add_fast_cache_bytes(by_variable[variable_name], counter, arrays)
        if variables is not None:
            by_variable = {
                variable_name: usage
                for variable_name, usage in by_variable.items()
                if variable_name in variables
            }
        return {
            "total_nb_bytes": sum(
                usage["total_nb_bytes"] for usage in by_variable.values()
            ),
            "by_variable": by_variable,
        }

    def _memory_usage(self, counter: _ByteCounter) -> dict:
        """Return each holder's stored values' memory usage, by variable.

        Count with ``counter`` (see :meth:`Holder._memory_usage`).
        """
        return {
            variable_name: holder._memory_usage(counter)
            for variable_name, holder in self._holders.items()
        }

    @projectors.projectable
    def has_role(self, role: Role) -> NDArray[np.bool_]:
        """Check if a person has a given role within its `GroupEntity`.

        Example:
        >>> person.has_role(Household.CHILD)
        >>> array([False])

        """
        self.entity.check_role_validity(role)
        group_population = self.simulation.get_population(role.entity.plural)
        if role.subroles:
            return np.logical_or.reduce(
                [group_population.members_role == subrole for subrole in role.subroles]
            )
        return group_population.members_role == role

    @projectors.projectable
    def value_from_partner(
        self,
        array: np.ndarray,
        entity: "populations.GroupPopulation | populations.EntityToPersonProjector",
        role: Role,
    ) -> ArrayLike:
        """Return each person's partner value in person order.

        Supply a one-dimensional NumPy array in person order. Pass the group
        population that defines ``role`` in the same simulation as these people.
        You can also pass its direct
        ``EntityToPersonProjector`` with no parent, such as ``person.household``.
        The role must have exactly two subroles. Each person in one subrole
        receives the value of the person in the other subrole in their group.
        People without a partner or outside both subroles receive zero.
        """
        self.check_array_compatible_with_entity(array)
        self.entity.check_role_validity(role)

        if not role.subroles or len(role.subroles) != _PARTNER_SUBROLE_COUNT:
            msg = (
                "Projection to partner is only implemented for roles "
                "having exactly two subroles."
            )
            raise Exception(msg)  # noqa: TRY002  # another type changes the error's type name or what except clauses catch

        # A role shortcut on a projector can shadow value_from_person.
        # Always resolve the method on the group itself.
        if isinstance(entity, populations.EntityToPersonProjector):
            group = entity.reference_entity
            project = entity.transform_and_bubble_up
        else:
            group = entity
            project = group.project

        [subrole_1, subrole_2] = role.subroles
        value_subrole_1 = project(group.value_from_person(array, subrole_1))
        value_subrole_2 = project(group.value_from_person(array, subrole_2))

        return np.select(
            [self.has_role(subrole_1), self.has_role(subrole_2)],
            [value_subrole_2, value_subrole_1],
        )

    @projectors.projectable
    def get_rank(
        self,
        entity: "GroupPopulation | Projector",
        criteria: ArrayLike,
        condition: ArrayLike = True,
    ) -> NDArray[np.intp]:
        """Get the rank of a person within an entity according to a criteria.

        The person with rank 0 has the minimum value of criteria.
        If condition is specified, then the persons who don't respect it are not taken
        into account and their rank is -1.

        ``criteria`` and ``condition`` must broadcast to a scalar or a
        one-dimensional array with one value per person.

        Example:
        >>> age = person('age', period)  # e.g [32, 34, 2, 8, 1]
        >>> person.get_rank(household, age)
        >>> [3, 4, 1, 2, 0]

        >>> is_child = person.has_role(Household.CHILD)
        >>> is_child
        >>> [False, False, True, True, True]
        >>> # Sort in reverse order so that the eldest child gets the rank 0.
        >>> person.get_rank(household, - age, condition = is_child)
        >>> [-1, -1, 1, 0, 2]

        """
        # Group shortcuts such as person.household reference a group population.
        group = (
            cast("GroupPopulation", entity.reference_entity)
            if isinstance(entity, Projector)
            else entity
        )

        positions = np.asarray(group.members_position)
        biggest_entity_size = np.max(positions) + 1 if len(positions) else 0
        ids = np.asarray(group.members_entity_id)

        criteria, included = np.broadcast_arrays(
            criteria, np.asarray(condition, dtype=bool)
        )
        if criteria.ndim > 1:
            msg = (
                "get_rank requires criteria and condition to broadcast to a scalar "
                f"or a one-dimensional array, got shape {criteria.shape}."
            )
            raise ValueError(msg)
        if criteria.ndim == 1:
            group.members.check_array_compatible_with_entity(criteria)

        criteria_by_group = np.zeros(
            (group.count, biggest_entity_size), dtype=criteria.dtype
        )
        excluded = np.ones(criteria_by_group.shape, dtype=bool)
        criteria_by_group[ids, positions] = np.where(
            included, criteria, np.zeros((), dtype=criteria.dtype)
        )
        excluded[ids, positions] = ~included

        # Sort excluded members and empty slots last, preserving member order on ties.
        order = np.lexsort((criteria_by_group, excluded), axis=1)
        ranks = np.argsort(order, axis=1)
        return np.where(included, ranks[ids, positions], -1)
