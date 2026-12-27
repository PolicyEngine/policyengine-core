"""Helpers that formulas call to combine variables, choose values and uprate inputs.

They select values by thresholds or conditions, sum or multiply variables across
entities, add formulas that uprate or carry over input variables, and index into
parameters only where a condition holds.
"""

from collections.abc import Callable, Sequence
from typing import Any, Never, TypeVar, cast

import numpy as np
import pandas as pd
from numpy import maximum as max_
from numpy import minimum as min_

from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated,
)
from policyengine_core.parameters.parameter_node import ParameterNode
from policyengine_core.periods.period_ import Period
from policyengine_core.populations.population import Population
from policyengine_core.projectors.projector import Projector
from policyengine_core.types import ArrayLike, ArrayType
from policyengine_core.variables.variable import Variable

T = TypeVar("T")

# The names this module defines, each of which model_api exports. The other
# libraries' names it imports stay out: model_api imports those itself.
__all__ = [
    "MONTHS_IN_YEAR",
    "WEEKS_IN_YEAR",
    "T",
    "add",
    "amount_between",
    "amount_over",
    "and_",
    "any_",
    "any_of_variables",
    "apply_thresholds",
    "between",
    "carried_over",
    "clip",
    "concat",
    "for_each_variable",
    "index_",
    "inf",
    "is_in",
    "multiply",
    "or_",
    "random",
    "select",
    "sum_of_variables",
    "switch",
    "uprated",
]


@deprecated(
    "policyengine_core.model_api.apply_thresholds is deprecated and will be removed "
    "in a later release: use policyengine_core.model_api.select instead.",
    category=CoreDeprecationWarning,
)
def apply_thresholds(
    input: ArrayType[float],
    thresholds: ArrayLike[float],
    choices: ArrayLike[float],
) -> ArrayType[float]:
    """Make a choice based on an input and thresholds.

    From a list of ``choices``, this function selects one of these values
    based on a list of inputs, depending on the value of each ``input`` within
    a list of ``thresholds``.

    Args:
        input: A list of inputs to make a choice from.
        thresholds: A list of thresholds to choose.
        choices: A list of the possible values to choose from.

    Returns:
        :obj:`numpy.ndarray` of :obj:`float`:
        A list of the values chosen.

    Raises:
        :exc:`AssertionError`: When the number of ``thresholds`` (t) and the
            number of choices (c) are not either t == c or t == c - 1.

    Examples:
        >>> input = np.array([4, 5, 6, 7, 8])
        >>> thresholds = [5, 7]
        >>> choices = [10, 15, 20]
        >>> apply_thresholds(input, thresholds, choices)
        array([10, 10, 15, 15, 20])

    """
    condlist: Sequence[ArrayType[bool]]
    condlist = [input <= threshold for threshold in thresholds]

    if len(condlist) == len(choices) - 1:
        # If a choice is provided for input > highest threshold, last condition
        # must be true to return it.
        condlist += [True]

    if len(condlist) != len(choices):
        msg = (
            "'apply_thresholds' must be called with the same number of "
            "thresholds than choices, or one more choice."
        )
        raise AssertionError(msg)

    return np.select(condlist, choices)


@deprecated(
    "policyengine_core.model_api.concat is deprecated and will be removed in a later "
    "release: use numpy.strings.add, after turning numbers into text with astype(str) "
    "instead.",
    category=CoreDeprecationWarning,
)
def concat(this: ArrayLike[str], that: ArrayLike[str]) -> ArrayType[str]:
    """Concatenates the values of two arrays.

    Supports fixed-width Unicode and variable-length string arrays.

    Args:
        this: An array to concatenate.
        that: Another array to concatenate.

    Returns:
        :obj:`numpy.ndarray` of :obj:`str`:
        An array with the concatenated values.

    Examples:
        >>> this = ["this", "that"]
        >>> that = np.array([1, 2.5])
        >>> concat(this, that)
        array(['this1.0', 'that2.5']...)

    """
    if isinstance(this, tuple):
        msg = "First argument must not be a tuple."
        raise TypeError(msg)

    if isinstance(that, tuple):
        msg = "Second argument must not be a tuple."
        raise TypeError(msg)

    if isinstance(this, np.ndarray) and this.dtype.kind not in ("U", "T"):
        this = this.astype("str")

    if isinstance(that, np.ndarray) and that.dtype.kind not in ("U", "T"):
        that = that.astype("str")

    return np.strings.add(this, that)


@deprecated(
    "policyengine_core.model_api.switch is deprecated and will be removed in a later "
    "release: use policyengine_core.model_api.select instead.",
    category=CoreDeprecationWarning,
)
def switch(
    conditions: ArrayType[Any],
    value_by_condition: dict[float, T],
) -> ArrayType[T]:
    """Mimicks a switch statement.

    Given an array of conditions, returns an array of the same size,
    replacing each condition item with the matching given value.

    Args:
        conditions: An array of conditions.
        value_by_condition: Values to replace for each condition.

    Returns:
        :obj:`numpy.ndarray`:
        An array with the replaced values.

    Raises:
        :exc:`AssertionError`: When ``value_by_condition`` is empty.

    Examples:
        >>> conditions = np.array([1, 1, 1, 2])
        >>> value_by_condition = {1: 80, 2: 90}
        >>> switch(conditions, value_by_condition)
        array([80, 80, 80, 90])

    """
    if not (len(value_by_condition) > 0):
        msg = "'switch' must be called with at least one value."
        raise AssertionError(msg)

    condlist = [conditions == condition for condition in value_by_condition]

    return np.select(condlist, value_by_condition.values())


def _no_variables(entity: Population, agg_func: str) -> np.typing.NDArray[Any]:
    """Aggregate an empty list of variables: zeros to add, ones to multiply."""
    if agg_func == "add":
        identity = entity.empty_array()
    elif agg_func == "multiply":
        identity = np.ones(entity.count)
    else:
        message = f"Cannot aggregate an empty list of variables with {agg_func!r}."
        raise ValueError(message)
    if isinstance(entity, Projector):
        # One value per person for ``person.household``, as for its variables.
        identity = entity.transform_and_bubble_up(identity)
    # Each projector transforms with a population method, which gives an
    # array.
    return cast("np.typing.NDArray[Any]", identity)


def _for_each_variable(
    entity: Population,
    period: Period,
    variables: list[str],
    aggregations: tuple[str, str],
    options: list[str] | None,
) -> np.typing.NDArray[Any]:
    """Apply operations to lists of variables, as ``for_each_variable`` describes.

    ``aggregations`` holds its ``agg_func`` and ``group_agg_func``.
    """
    agg_func, group_agg_func = aggregations
    if not variables:
        return _no_variables(entity, agg_func)
    result = None
    combine = {
        "add": lambda x, y: x + y,
        "multiply": lambda x, y: x * y,
        "max": max_,
        "min": min_,
    }[agg_func]
    entity_is_root = getattr(entity.entity, "is_root", False)
    aggregate_members = None
    if not entity.entity.is_person and not entity_is_root:
        aggregate_members = {
            "add": entity.sum,
            "all": entity.all,
            "max": entity.max,
            "min": entity.min,
        }[group_agg_func]
    for variable in variables:
        variable_entity = entity.entity.get_variable(variable).entity
        if variable_entity.key == entity.entity.key:
            values = entity(variable, period, options=options)
        elif entity_is_root or getattr(variable_entity, "is_root", False):
            # A root population (see ``RootPopulation``) has no members.
            message = (
                f"You requested to aggregate {variable} (defined for "
                f"{variable_entity.plural}) to {entity.entity.plural}, but "
                "values do not aggregate between a root entity and any other "
                "entity."
            )
            raise ValueError(message)
        elif variable_entity.is_person:
            # A person's variable reaches here only for a group entity, which
            # chose how to aggregate its members' values above.
            aggregate = cast("Callable[..., np.typing.NDArray[Any]]", aggregate_members)
            values = aggregate(entity.members(variable, period, options=options))
        elif entity.entity.is_person:
            msg = (
                f"You requested to aggregate {variable} (defined for "
                f"{variable_entity.plural}) to {entity.entity.plural}, but "
                "this is not yet implemented."
            )
            raise ValueError(msg)
        else:  # Group-to-group aggregation
            variable_population = entity.simulation.populations[variable_entity.key]
            person_shares = variable_population.project(
                variable_population(variable, period)
            ) / variable_population.project(variable_population.nb_persons())
            values = entity.sum(person_shares)
        result = values if result is None else combine(result, values)
    # ``variables`` isn't empty, so the loop has set the result.
    return cast("np.typing.NDArray[Any]", result)


@deprecated(
    "policyengine_core.model_api.for_each_variable is deprecated and will be removed "
    "in a later release: use policyengine_core.model_api.add or "
    "policyengine_core.model_api.and_, or for other operations the entity's sum, max, "
    "min or all for each variable, with the results combined two at a time by +, *, "
    "max_ or min_ instead.",
    category=CoreDeprecationWarning,
)
def for_each_variable(
    entity: Population,
    period: Period,
    variables: list[str],
    agg_func: str = "add",
    group_agg_func: str = "add",
    options: list[str] | None = None,
) -> np.typing.NDArray[Any]:
    """Apply operations to lists of variables.

    Args:
        entity (Population): The entity population, as passed in formulas.
        period (Period): The period, as pass in formulas.
        variables (List[str]): A list of variable names.
        agg_func (str, optional): The operation to apply to combine variable results.
            Defaults to "add".
        group_agg_func (str, optional): The operation to apply to transform values to
            the target entity level. Defaults to "add".
        options (List[str], optional): Options to pass to the `entity(variable, period)`
            call. Defaults to None.

    Raises:
        ValueError: If ``entity`` is the person entity and a variable belongs to a
            group entity. Other mixes don't raise: a person variable requested for
            a group is combined over each group's persons with ``group_agg_func``,
            and a variable of another group entity is read without ``options``
            (so ``ADD`` and ``DIVIDE`` are not applied to it), divided equally
            among its group's persons, then summed in each target group.

    Returns:
        NDArray: The result of the operation.  With an empty list of variables,
        this is zeros for ``add`` and ones for ``multiply``.

    """
    return _for_each_variable(
        entity, period, variables, (agg_func, group_agg_func), options
    )


def add(
    entity: Population,
    period: Period,
    variables: list[str],
    options: list[str] | None = None,
) -> np.typing.NDArray[Any]:
    """Sum a list of variables.

    Args:
        entity (Population): The entity population, as passed in formulas.
        period (Period): The period, as pass in formulas.
        variables (List[str]): A list of variable names.
        options (List[str], optional): Options to pass to the `entity(variable, period)`
            call. Defaults to None.

    Raises:
        ValueError: If ``entity`` is the person entity and a variable belongs to a
            group entity. Other mixes don't raise: a person variable requested for
            a group is summed over each group's persons, and a variable of another
            group entity is read without ``options`` (so ``ADD`` and ``DIVIDE``
            are not applied to it), divided equally among its group's persons,
            then summed in each target group.

    Returns:
        NDArray: The result of the operation.

    """
    return _for_each_variable(entity, period, variables, ("add", "add"), options)


def and_(
    entity: Population,
    period: Period,
    variables: list[str],
    options: list[str] | None = None,
) -> np.typing.NDArray[Any]:
    """Perform a logical and operation on a list of variables.

    Args:
        entity (Population): The entity population, as passed in formulas.
        period (Period): The period, as pass in formulas.
        variables (List[str]): A list of variable names.
        options (List[str], optional): Options to pass to the `entity(variable, period)`
            call. Defaults to None.

    Raises:
        ValueError: If ``entity`` is the person entity and a variable belongs to a
            group entity. Other mixes don't raise: a person variable requested for
            a group is summed, not combined with a logical and, over each group's
            persons, and a variable of another group entity is read without
            ``options`` (so ``ADD`` and ``DIVIDE`` are not applied to it), divided
            equally among its group's persons, then summed in each target group.

    Returns:
        NDArray: The result of the operation.

    """
    return _for_each_variable(entity, period, variables, ("multiply", "add"), options)


any_ = add


@deprecated(
    "policyengine_core.model_api.or_ is deprecated and will be removed in a later "
    "release: use policyengine_core.model_api.add instead.",
    category=CoreDeprecationWarning,
)
def or_(
    entity: Population,
    period: Period,
    variables: list[str],
    options: list[str] | None = None,
) -> np.typing.NDArray[Any]:
    """Sum a list of variables, exactly as ``add`` does."""
    return add(entity, period, variables, options=options)


@deprecated(
    "policyengine_core.model_api.multiply is deprecated and will be removed in a "
    "later release: use policyengine_core.model_api.and_ instead.",
    category=CoreDeprecationWarning,
)
def multiply(
    entity: Population,
    period: Period,
    variables: list[str],
    options: list[str] | None = None,
) -> np.typing.NDArray[Any]:
    """Multiply a list of variables, exactly as ``and_`` does."""
    return and_(entity, period, variables, options=options)


select = np.select


clip = np.clip
inf = np.inf

WEEKS_IN_YEAR = 52
MONTHS_IN_YEAR = 12


@deprecated(
    "policyengine_core.model_api.amount_over is deprecated and will be removed in a "
    "later release: use max_(amount - threshold, 0) instead.",
    category=CoreDeprecationWarning,
)
def amount_over(amount: ArrayLike, threshold: float) -> ArrayLike:
    """Calculate the amounts over a threshold.

    Args:
        amount (ArrayLike): The amount to calculate for.
        threshold (float): The threshold.

    Returns:
        ArrayLike: The amounts over the threshold.

    """
    return max_(0, amount - threshold)


@deprecated(
    "policyengine_core.model_api.amount_between is deprecated and will be removed in "
    "a later release: use clip(amount, low, high) - low instead.",
    category=CoreDeprecationWarning,
)
def amount_between(
    amount: ArrayLike, threshold_1: float, threshold_2: float
) -> ArrayLike:
    """Calculate the amounts between two thresholds.

    Args:
        amount (ArrayLike): The amount to calculate for.
        threshold_1 (float): The lower threshold.
        threshold_2 (float): The upper threshold.

    Returns:
        ArrayLike: The amounts between the thresholds.

    """
    return clip(amount, threshold_1, threshold_2) - threshold_1


def random(population: Population) -> Never:
    """Raise an error for formula-time randomness.

    Random values should be created during data construction and exposed to
    formulas as ordinary input variables, so simulations remain reproducible and
    calibration outputs stay tied to the records that were calibrated.
    """
    msg = (
        "Formula-time randomness is not allowed. Create random seeds or draws "
        "during microdata construction and read them through input variables "
        "inside formulas."
    )
    raise RuntimeError(msg)


def is_in(values: np.typing.ArrayLike, *targets: object) -> np.typing.NDArray[np.bool_]:
    """Return true if the value is in the list of targets.

    Args:
        values (ArrayLike): The values to test.
        *targets (list): The values to compare with. A single list given as the
            only target is read as the list of targets.

    Returns:
        NDArray[bool]: True if the value is in the list of targets.

    """
    candidates: Sequence[object] = targets
    if (len(targets) == 1) and isinstance(targets[0], list):
        candidates = targets[0]
    return np.any([values == candidate for candidate in candidates], axis=0)


@deprecated(
    "policyengine_core.model_api.between is deprecated and will be removed in a later "
    "release: use (values >= lower) & (values <= upper), or > and < to leave a bound "
    "out instead.",
    category=CoreDeprecationWarning,
)
def between(
    values: ArrayLike, lower: float, upper: float, inclusive: str = "both"
) -> ArrayLike:
    """Return true if values are between lower and upper.

    Args:
        values (ArrayLike): The input array.
        lower (float): The lower bound.
        upper (float): The upper bound.
        inclusive (str, optional): Which bounds to include, as pandas'
            ``Series.between`` reads it: "both", "neither", "left" or "right".
            Defaults to "both".

    Returns:
        ArrayLike: The resulting array, as a pandas ``Series`` of booleans.

    """
    return pd.Series(values).between(lower, upper, inclusive=inclusive)


def _uprated(by: str | None, start_year: int) -> Callable:
    """Attach an uprating formula to input variables, as ``uprated`` describes."""

    def uprater(variable: type[Variable]) -> type:
        formula_names = [
            name for name in variable.__dict__ if name.startswith("formula")
        ]
        if formula_names:
            msg = (
                f'Variable "{variable.__name__}" uses @uprated and has a formula. '
                "Uprating is only supported for input variables; formulas "
                "should handle their own time behavior explicitly."
            )
            raise ValueError(msg)
        if "adds" in variable.__dict__ or "subtracts" in variable.__dict__:
            msg = (
                f'Variable "{variable.__name__}" uses @uprated and has '
                "adds/subtracts. Uprating is only supported for input "
                "variables without formula, adds/subtracts, or uprating "
                "metadata."
            )
            raise ValueError(msg)
        if "uprating" in variable.__dict__:
            msg = (
                f'Variable "{variable.__name__}" uses @uprated and has '
                "uprating. Uprating is only supported for input variables "
                "without formula, adds/subtracts, or uprating metadata."
            )
            raise ValueError(msg)

        variable.metadata = {
            "uprating": by,
        }

        def formula_start_year(
            entity: Population,
            period: Period,
            parameters: Callable[[Period], Any],
        ) -> np.typing.ArrayLike:
            if by is None:
                return entity(variable.__name__, period.last_year)
            current_parameter = parameters(period)
            last_year_parameter = parameters(period.last_year)
            for name in by.split("."):
                current_parameter = getattr(current_parameter, name)
                last_year_parameter = getattr(last_year_parameter, name)
            uprating = current_parameter / last_year_parameter
            old = entity(variable.__name__, period.last_year)
            return uprating * old

        formula_start_year.__name__ = f"formula_{start_year}"
        setattr(variable, formula_start_year.__name__, formula_start_year)
        return variable

    return uprater


@deprecated(
    "policyengine_core.model_api.uprated is deprecated and will be removed in a later "
    "release: use the variable's uprating attribute, or to keep start_year or name no "
    "parameter, a formula_<start_year> that computes the value from the variable's "
    "value for period.last_year instead.",
    category=CoreDeprecationWarning,
)
def uprated(by: str | None = None, start_year: int = 2015) -> Callable:
    """Attach a formula applying an uprating factor to input variables.

    By default it goes back as far as 2015 (see ``start_year``).

    Args:
        by (str, optional): The dotted name of the parameter, from the root of the
            parameter tree, whose growth from last year to this year multiplies
            last year's value. Defaults to None (no uprating applied).
        start_year (int, optional): The year from which the added formula applies;
            it names the formula ``formula_<start_year>``. Defaults to 2015.

    Returns:
        Callable: A class decorator.

    """
    return _uprated(by, start_year)


@deprecated(
    "policyengine_core.model_api.carried_over is deprecated and will be removed in a "
    "later release: use the tax-benefit system's auto_carry_over_input_variables "
    "setting, or a formula_2015 that returns the variable's value for "
    "period.last_year instead.",
    category=CoreDeprecationWarning,
)
def carried_over(variable: type) -> type:
    """Give the input variable ``variable`` a formula that copies last year's value.

    Calls ``uprated()`` with no parameter: from 2015, the variable's value for a
    period is its value for ``period.last_year``. Returns the same class, and raises
    ``ValueError`` as ``uprated`` does when the variable has a formula, ``adds``,
    ``subtracts`` or ``uprating``.
    """
    return _uprated(by=None, start_year=2015)(variable)


def _sum_of_variables(variables: list[str] | str) -> Callable:
    """Return a function that sums variables, as ``sum_of_variables`` describes."""

    def sum_of_variables(
        entity: Population,
        period: Period,
        parameters: Callable[[Period], Any],
    ) -> np.typing.NDArray[Any]:
        if isinstance(variables, str):
            # A string parameter name is passed
            node = parameters(period)
            for name in variables.split("."):
                node = getattr(node, name)
            variable_names = node
        else:
            variable_names = variables
        return add(entity, period, variable_names)

    return sum_of_variables


@deprecated(
    "policyengine_core.model_api.sum_of_variables is deprecated and will be removed "
    "in a later release: use the variable's adds list or "
    "policyengine_core.model_api.add in its formula instead.",
    category=CoreDeprecationWarning,
)
def sum_of_variables(variables: list[str] | str) -> Callable:
    """Return a function that sums the values of a list of variables.

    Args:
        variables (Union[List[str], str]): A list of variable names.

    Returns:
        Callable: A function that sums the values of the variables.

    """
    return _sum_of_variables(variables)


@deprecated(
    "policyengine_core.model_api.any_of_variables is deprecated and will be removed "
    "in a later release: use the variable's adds list or "
    "policyengine_core.model_api.add in its formula instead.",
    category=CoreDeprecationWarning,
)
def any_of_variables(variables: list[str] | str) -> Callable:
    """Return a function that sums variables, exactly as ``sum_of_variables`` does."""
    return _sum_of_variables(variables)


@deprecated(
    "policyengine_core.model_api.index_ is deprecated and will be removed in a later "
    "release: use numpy.full(where.shape, fill, float), with [where] set to "
    "into[indices[where]], or for a list of two index arrays to "
    "into[indices[0][where]][indices[1][where]] instead.",
    category=CoreDeprecationWarning,
)
def index_(
    into: ParameterNode,
    indices: ArrayLike | list[ArrayLike],
    where: ArrayLike,
    fill: float = 0,
) -> ArrayLike:
    """Index into an object, but only where a condition is true.

    This improves performance over `np.where`, which will index all values and then
    filter the result.

    Args:
        into (Parameter): The parameter to index into.
        indices (Union[ArrayLike, List[ArrayLike]]): The full, un-filtered index array.
            Can be a list of arrays for sequential indexing.
        where (ArrayLike): A filter for indexing.
        fill (float, optional): The value to fill where ``where`` is False.
            Defaults to 0.

    Returns:
        ArrayLike: The indexed result.

    """
    if where.sum() == 0:
        return np.ones(where.shape) * fill

    if isinstance(indices, list):
        result = np.empty_like(indices[0])
        intermediate_result = into
        for i in range(len(indices)):
            intermediate_result = intermediate_result[indices[i][where]]
        result[where] = intermediate_result
    else:
        result = np.empty_like(indices)
        result[where] = into[indices[where]]
    result[~where] = fill
    return result.astype(float)
