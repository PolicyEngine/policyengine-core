import json
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Dict, List, Protocol, Type, TypeVar, Union, cast
from warnings import warn

import numpy
import numpy as np
import pandas as pd
from numpy import logical_not as not_
from numpy import maximum as max_
from numpy import minimum as min_
from numpy import round as round_
from numpy import select, where
from numpy.typing import ArrayLike as _ArrayLike

from policyengine_core.enums import EnumArray
from policyengine_core.parameters import (
    ParameterNodeAtInstant,
    VectorialParameterNodeAtInstant,
)
from policyengine_core.periods.period_ import Period
from policyengine_core.populations.population import Population
from policyengine_core.types import ArrayLike, ArrayType
from policyengine_core.variables.variable import Variable

T = TypeVar("T")


def apply_thresholds(
    input: np.ndarray | float,
    thresholds: Sequence[float],
    choices: Sequence[_ArrayLike],
) -> np.ndarray:
    """Select the first choice whose threshold equals or exceeds the input.

    An extra choice supplies the fallback, otherwise unmatched inputs get zero.
    With no thresholds, a scalar choice fills the input shape, including empty
    axes. An array choice keeps its own shape.

    Raises:
        :exc:`AssertionError`: When the number of ``thresholds`` (t) and the
            number of choices (c) are not either t == c or t == c - 1.

    Examples:
        >>> input = numpy.array([4, 5, 6, 7, 8])
        >>> thresholds = [5, 7]
        >>> choices = [10, 15, 20]
        >>> apply_thresholds(input, thresholds, choices)
        array([10, 10, 15, 15, 20])

    """
    condlist: list[bool | np.bool_ | ArrayType[np.bool_]] = [
        input <= threshold for threshold in thresholds
    ]
    if len(choices) == len(condlist) + 1:
        condlist.append(np.True_)

    assert len(condlist) == len(choices), (
        "'apply_thresholds' needs one choice per threshold and at most one fallback."
    )

    result = numpy.select(condlist, choices)
    if len(thresholds) == 0 and result.ndim == 0:
        return np.full(np.asarray(input).shape, result, dtype=result.dtype)
    return result


def concat(this: ArrayLike[str], that: ArrayLike[str]) -> ArrayType[str]:
    """Concatenates the values of two arrays.

    Args:
        this: An array to concatenate.
        that: Another array to concatenate.

    Returns:
        :obj:`numpy.ndarray` of :obj:`float`:
        An array with the concatenated values.

    Examples:
        >>> this = ["this", "that"]
        >>> that = numpy.array([1, 2.5])
        >>> concat(this, that)
        array(['this1.0', 'that2.5']...)

    """
    if isinstance(this, tuple):
        raise TypeError("First argument must not be a tuple.")

    if isinstance(that, tuple):
        raise TypeError("Second argument must not be a tuple.")

    if isinstance(this, numpy.ndarray) and not numpy.issubdtype(this.dtype, numpy.str_):
        this = this.astype("str")

    if isinstance(that, numpy.ndarray) and not numpy.issubdtype(that.dtype, numpy.str_):
        that = that.astype("str")

    return numpy.char.add(this, that)


def switch(
    conditions: ArrayType[Any],
    value_by_condition: Mapping[Any, object],
) -> np.ndarray:
    """Select mapped values in the common broadcast shape of keys and choices.

    NumPy resolves the result dtype before selection. Unmatched keys receive
    the string "0" for all-Unicode choices and numeric zero otherwise, cast
    to that dtype. Incompatible dtypes (including bytes with numeric zero)
    raise TypeError, incompatible shapes raise ValueError, and an empty
    mapping raises AssertionError.

    Examples:
        >>> conditions = numpy.array([1, 1, 1, 2])
        >>> value_by_condition = {1: 80, 2: 90}
        >>> switch(conditions, value_by_condition)
        array([80, 80, 80, 90])

    """
    assert len(value_by_condition) > 0, (
        "'switch' must be called with at least one value."
    )

    condlist = [conditions == condition for condition in value_by_condition]

    # Keep Python numbers weakly typed, just as np.select does. Materialize
    # other choices once so inspecting the dtype cannot consume them twice.
    choices = [
        value if isinstance(value, (int, float, complex)) else np.asarray(value)
        for value in value_by_condition.values()
    ]
    unicode_only = all(
        isinstance(value, np.ndarray) and value.dtype.kind == "U" for value in choices
    )
    return np.select(condlist, choices, default="0" if unicode_only else 0)


def for_each_variable(
    entity: Population,
    period: Period,
    variables: list[str],
    agg_func: str = "add",
    group_agg_func: str = "add",
    options: list[str] | None = None,
) -> np.ndarray | None:
    """Reduce each variable to the target population, then combine results.

    Pass period options to the source. Between groups only sums divide a
    value among its members. Minima, maxima and all use the whole value.

    A sum of multiple variables promotes each Boolean to a native integer
    before addition, even when a floating-point variable comes first.
    This applies regardless of the group reducer. Single flags stay Boolean.
    Compare enum values before combining variables. Empty lists return None.
    """
    combine = {
        "add": np.add,
        "multiply": np.multiply,
        "max": max_,
        "min": min_,
        "logical_and": np.logical_and,
        "logical_or": np.logical_or,
    }[agg_func]
    reduce_group = None
    if not entity.entity.is_person:
        reduce_group = {
            "add": entity.sum,
            "all": entity.all,
            "max": entity.max,
            "min": entity.min,
        }[group_agg_func]

    sources = [(name, entity.entity.get_variable(name).entity) for name in variables]
    multiple = len(sources) > 1
    result: np.ndarray | None = None
    for name, source in sources:
        if source.key == entity.entity.key:
            values = entity(name, period, options=options)
        elif reduce_group is None:
            message = (
                f"You requested to aggregate {name} (defined for {source.plural}) "
                f"to {entity.entity.plural}, but this is not yet implemented."
            )
            raise ValueError(message)
        elif source.is_person:
            values = reduce_group(entity.members(name, period, options=options))
        else:
            population = entity.simulation.populations[source.key]
            members = population.project(population(name, period, options=options))
            if group_agg_func == "add":
                members = members / population.project(population.nb_persons())
            values = reduce_group(members)

        operand = np.asanyarray(values)
        if multiple and isinstance(operand, EnumArray):
            message = "Forbidden operation on EnumArray. Compare enum items first."
            raise TypeError(message)
        if agg_func in ("logical_or", "logical_and"):
            operand = operand.astype(bool, copy=False)
        elif multiple and agg_func == "add" and operand.dtype.kind == "b":
            operand = operand.astype(np.intp)
        result = operand if result is None else combine(result, operand)
    return result


def add(
    entity: Population,
    period: Period,
    variables: list[str],
    options: list[str] | None = None,
) -> np.ndarray | None:
    """Sum variable results, counting each true flag in a multi-variable sum."""
    return for_each_variable(entity, period, variables, options=options)


def and_(
    entity: Population,
    period: Period,
    variables: list[str],
    options: list[str] | None = None,
) -> ArrayType[np.bool_] | None:
    """Test whether every variable is truthy after aggregation."""
    return for_each_variable(
        entity, period, variables, agg_func="logical_and", options=options
    )


def or_(
    entity: Population,
    period: Period,
    variables: list[str],
    options: list[str] | None = None,
) -> ArrayType[np.bool_] | None:
    """Test whether any variable is truthy after aggregation."""
    return for_each_variable(
        entity, period, variables, agg_func="logical_or", options=options
    )


any_ = or_


def multiply(
    entity: Population,
    period: Period,
    variables: list[str],
    options: list[str] | None = None,
) -> np.ndarray | None:
    """Multiply variable results after aggregation."""
    return for_each_variable(
        entity, period, variables, agg_func="multiply", options=options
    )


select = np.select


clip = np.clip
inf = np.inf

WEEKS_IN_YEAR = 52
MONTHS_IN_YEAR = 12


def amount_over(amount: ArrayLike, threshold: float) -> ArrayLike:
    """Calculates the amounts over a threshold.

    Args:
        amount (ArrayLike): The amount to calculate for.
        threshold_1 (float): The threshold.

    Returns:
        ArrayLike: The amounts over the threshold.

    """
    logging.debug("amount_over(x, y) is deprecated, use max_(x - y, 0) instead.")
    return max_(0, amount - threshold)


def amount_between(
    amount: _ArrayLike, threshold_1: _ArrayLike, threshold_2: _ArrayLike | None
) -> np.ndarray | np.generic:
    """Return the amount in the interval, with None for an open upper end.

    Raise ValueError if any unmasked broadcast pair has a lower threshold
    above the upper threshold. Validate the bounds even for empty or masked
    amounts and before any caller filters rows. NaNs propagate through the
    calculation without hiding reversed pairs elsewhere.
    """
    if threshold_2 is not None and np.any(np.greater(threshold_1, threshold_2)):
        message = "The lower threshold must not exceed the upper threshold."
        raise ValueError(message)
    return np.subtract(clip(amount, threshold_1, threshold_2), threshold_1)


def random(population):
    """Raise an error for formula-time randomness.

    Random values should be created during data construction and exposed to
    formulas as ordinary input variables, so simulations remain reproducible and
    calibration outputs stay tied to the records that were calibrated.
    """
    raise RuntimeError(
        "Formula-time randomness is not allowed. Create random seeds or draws "
        "during microdata construction and read them through input variables "
        "inside formulas."
    )


def is_in(values: _ArrayLike, *targets: object) -> ArrayType[np.bool_] | np.bool_:
    """Test membership against separate targets or a single list.

    With no targets, return an all-false Boolean array of the input shape.
    Scalars, zero-dimensional arrays and ragged sequences get a NumPy
    Boolean scalar. With targets, use the input's own equality operation.
    """
    items = (
        targets[0] if len(targets) == 1 and isinstance(targets[0], list) else targets
    )
    comparisons = [values == target for target in items]
    if comparisons:
        return np.any(comparisons, axis=0)
    try:
        shape = np.asarray(values).shape
    except ValueError:
        return np.False_
    return np.zeros(shape, dtype=bool) if shape else np.False_


def between(
    values: ArrayLike, lower: float, upper: float, inclusive: str = "both"
) -> ArrayLike:
    """Returns true if values are between lower and upper.

    Args:
        values (ArrayLike): The input array.
        lower (float): The lower bound.
        upper (float): The upper bound.
        inclusive (bool, optional): Whether to include or exclude the bounds. Defaults to True.

    Returns:
        ArrayLike: The resulting array.

    """
    return pd.Series(values).between(lower, upper, inclusive=inclusive)


def uprated(by: str = None, start_year: int = 2015) -> Callable:
    """Attaches a formula applying an uprating factor to input variables (going back as far as 2015).

    Args:
        by (str, optional): The name of the parameter (under parameters.uprating). Defaults to None (no uprating applied).

    Returns:
        Callable: A class decorator.

    """

    def uprater(variable: type[Variable]) -> type:
        formula_names = [
            name for name in variable.__dict__ if name.startswith("formula")
        ]
        if formula_names:
            raise ValueError(
                f'Variable "{variable.__name__}" uses @uprated and has a formula. '
                "Uprating is only supported for input variables; formulas "
                "should handle their own time behavior explicitly."
            )
        if "adds" in variable.__dict__ or "subtracts" in variable.__dict__:
            raise ValueError(
                f'Variable "{variable.__name__}" uses @uprated and has '
                "adds/subtracts. Uprating is only supported for input "
                "variables without formula, adds/subtracts, or uprating "
                "metadata."
            )
        if "uprating" in variable.__dict__:
            raise ValueError(
                f'Variable "{variable.__name__}" uses @uprated and has '
                "uprating. Uprating is only supported for input variables "
                "without formula, adds/subtracts, or uprating metadata."
            )

        variable.metadata = {
            "uprating": by,
        }

        def formula_start_year(entity, period, parameters):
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


def carried_over(variable: type) -> type:
    return uprated()(variable)


def _variable_formula(variables: list[str] | str, aggregate: Callable) -> Callable:
    def formula(
        entity: Population, period: Period, parameters: Callable
    ) -> np.ndarray | None:
        names = variables
        if isinstance(names, str):
            node = parameters(period)
            for name in names.split("."):
                node = getattr(node, name)
            names = node
        return aggregate(entity, period, names)

    return formula


def sum_of_variables(variables: list[str] | str) -> Callable:
    """Build a deprecated sum formula from names or a parameter path."""
    warn(
        "Sum-of-variables formulas are deprecated, use adds or subtracts instead.",
        stacklevel=2,
    )
    return _variable_formula(variables, add)


def any_of_variables(variables: list[str] | str) -> Callable:
    """Build a deprecated Boolean OR formula from names or a parameter path."""
    warn("Any-of-variables formulas are deprecated, use or_ instead.", stacklevel=2)
    return _variable_formula(variables, or_)


class _ArrayLookup(Protocol):
    def __getitem__(self, key: np.ndarray, /) -> "_ArrayLookup | np.ndarray": ...


def index_(
    into: np.ndarray | ParameterNodeAtInstant | VectorialParameterNodeAtInstant,
    indices: np.ndarray | Sequence[np.ndarray],
    where: ArrayType[np.bool_],
    fill: float = 0,
) -> np.ndarray:
    """Look up active rows through one or more keys, filling the other rows.

    An enum key returns a plain array with the table's dtype. Parameter
    lookups and other keys use float64. A masked first key retains masks
    from active lookups. All-inactive results are plain.
    """
    keys = [indices] if isinstance(indices, np.ndarray) else indices
    enum_key = any(isinstance(key, EnumArray) for key in keys)
    dtype = into.dtype if enum_key and isinstance(into, np.ndarray) else np.float64
    if not where.any():
        return np.full(where.shape, fill, dtype=dtype)

    result = np.empty_like(keys[0], dtype=dtype, subok=np.ma.isMaskedArray(keys[0]))
    # Parameter nodes accept array keys, though their annotations only name str.
    selected = cast("_ArrayLookup", into)
    for key in keys:
        selected = selected[key[where]]
    result[where] = np.asanyarray(selected)
    result[~where] = fill
    return result
