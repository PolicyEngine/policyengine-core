"""Run a formula only for the entities that a mask selects.

``make_partially_executed_formula`` wraps a formula so that it runs on a
``PopulationSubset``, a view of a population restricted to the masked
entities, and fills the other entities with a default value.
``CallableSubset`` lets that view's aggregation methods, such as ``sum``,
take arrays of the subset.
"""

from collections.abc import Callable
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from policyengine_core.entities import Entity
from policyengine_core.populations import GroupPopulation, Population
from policyengine_core.projectors import EntityToPersonProjector, Projector
from policyengine_core.variables import Variable


class CallableSubset:
    """A population method, such as ``sum``, restricted to a subset's entities.

    Calls ``callable`` on arrays of the whole population and returns the
    result's items that ``mask`` selects.
    """

    def __init__(
        self, population: Population, callable: Callable, mask: ArrayLike
    ) -> None:
        """Store the population, the method to call and the boolean mask."""
        self.population = population
        self.callable = callable
        self.mask = mask

    def __call__(
        self, array: ArrayLike = None, *args: object, **kwargs: object
    ) -> np.ndarray:
        """Call the method and return the items of its result that the mask selects.

        Without ``array``, passes only ``*args`` and ``**kwargs``. An ``array``
        with one value per member of the population is passed as it is.
        A shorter ``array``, with one value per selected member, is first
        spread over all members, with zeros for the others; a mask of
        another size is projected onto the members to place it. A first
        positional argument is always taken as ``array``, so an argument that
        is not an array must be passed by keyword: ``subset.nb_persons(role)``
        raises ``TypeError``, while ``subset.nb_persons(role=role)`` works.
        """
        if array is None:
            return self.callable(*args, **kwargs)[self.mask]
        # Here, we're in e.g. household.sum(...).
        # The OpenFisca Population objects can map from e.g. people to households,
        # but they use primary/foreign key maps for the entire population. So,
        # for a subset of the population, we need to go back to the full population
        # (filling in with zeroes), use OpenFisca's mapping, then re-filter.
        if len(array) == self.population.members.count:
            return self.callable(array, *args, **kwargs)[self.mask]
        decompressed_size = self.population.members.count
        if len(self.mask) != decompressed_size:
            mask = self.population.project(self.mask)
        else:
            mask = self.mask
        decompressed_array = np.zeros((decompressed_size,))
        decompressed_array[mask] = array
        return self.callable(decompressed_array, *args, **kwargs)[self.mask]


class PopulationSubset:
    """A view of a population that returns values only for its masked entities.

    Calling it, or one of the aggregation methods ``sum``, ``min``, ``max``,
    ``nb_persons``, ``any``, ``all`` and ``value_from_first_person``, returns
    the population's result restricted to ``mask``. Only an
    ``EntityToPersonProjector``, such as ``person.household``, is wrapped in
    another ``PopulationSubset`` with the same mask. Other attributes, other
    projectors (such as ``household.first_person``) included, come from the
    population unchanged.
    """

    def __init__(self, population: Population, mask: ArrayLike) -> None:
        """Store the population and the boolean mask of its selected entities."""
        self.population = population
        self.mask = mask

    def __call__(
        self,
        *args: Any,  # noqa: ANN401  # passed on unchanged to Population.__call__
        **kwargs: Any,  # noqa: ANN401  # passed on unchanged to Population.__call__
    ) -> ArrayLike:
        """Call the population, as in ``person("age", period)``, for the subset."""
        # The mask is the boolean array of the entities the formula applies to.
        return self.population(*args, **kwargs)[cast("NDArray[np.bool_]", self.mask)]

    def __getattribute__(self, attribute: str) -> Any:  # noqa: ANN401  # any attribute of the population
        """Return the population's attribute, restricted to the mask where needed.

        ``population`` and ``mask`` are the subset's own. An
        ``EntityToPersonProjector`` and the aggregation methods are wrapped as
        the class docstring describes; any other attribute is the population's.
        """
        if attribute in ("population", "mask"):
            return object.__getattribute__(self, attribute)
        original_result = getattr(self.population, attribute)
        if isinstance(original_result, EntityToPersonProjector):
            # e.g. person.household
            return PopulationSubset(original_result, self.mask)
        if attribute in (
            "sum",
            "min",
            "max",
            "nb_persons",
            "any",
            "all",
            "value_from_first_person",
        ):
            return CallableSubset(self.population, original_result, self.mask)
        return original_result


def make_partially_executed_formula(
    formula: Callable,
    mask: ArrayLike,
    default_value: Any = 0,
    value_type: type = float,
) -> Callable:
    """Return a formula that runs ``formula`` only where ``mask`` is true.

    ``mask`` is a boolean array or the name of a variable. A variable of
    another entity is read through the attribute named after that entity's
    key, such as ``person.household``. The returned formula starts from an array of
    ``default_value``, made as ones of dtype ``value_type`` times
    ``default_value``, so NumPy's type promotion sets its dtype: a ``bool``
    ``value_type`` with the default ``default_value`` of 0 gives integers. It
    returns that array as it is when the mask selects no entity, and otherwise
    calls ``formula`` with a ``PopulationSubset`` of the selected entities and
    puts its result in their places.
    """
    # Edge cases that need to be covered: calling the entity itself, its
    # members and its parent entity, each with a variable and a period.

    def partially_executed_formula(entity, period, parameters):
        if isinstance(mask, str):
            mask_entity = entity.simulation.tax_benefit_system.variables[
                mask
            ].entity.key
            if entity.entity.key != mask_entity:
                mask_values = getattr(entity, mask_entity)(mask, period)
            else:
                mask_values = entity(mask, period)
        else:
            mask_values = mask

        result = np.ones_like(mask_values, dtype=value_type) * default_value

        if not mask_values.any():
            return result

        subset_entity = PopulationSubset(entity, mask_values)

        formula_result = formula(subset_entity, period, parameters)
        formula_result = np.array(formula_result)

        result[mask_values] = formula_result

        entity = subset_entity.population

        return result

    return partially_executed_formula
