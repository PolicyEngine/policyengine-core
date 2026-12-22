from __future__ import annotations

from typing import TYPE_CHECKING, Optional, TypeVar

import sortedcontainers

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import ArrayLike

    from policyengine_core import variables
    from policyengine_core.parameters import ParameterNode
    from policyengine_core.periods import Period
    from policyengine_core.populations import Population
    from policyengine_core.tracers import TracingParameterNode

_Key = TypeVar("_Key")
_Value = TypeVar("_Value")


def get_annualized_variable(
    variable: variables.Variable, annualization_period: Period | None = None
) -> variables.Variable:
    """Returns a clone of ``variable`` that is annualized for the period
    ``annualization_period``.
    When annualized, a variable's formula is only called for a January calculation, and
    the results for other months are assumed to be identical.
    """

    def make_annual_formula(
        original_formula: Callable[..., ArrayLike],
        annualization_period: Period | None = None,
    ) -> Callable[..., ArrayLike]:
        def annual_formula(
            population: Population,
            period: Period,
            parameters: ParameterNode | TracingParameterNode,
        ) -> ArrayLike:
            if period.start.month != 1 and (
                annualization_period is None or annualization_period.contains(period)
            ):
                return population(variable.name, period.this_year.first_month)
            if original_formula.__code__.co_argcount == 2:
                return original_formula(population, period)
            return original_formula(population, period, parameters)

        return annual_formula

    new_variable = variable.clone()
    new_variable.formulas = sortedcontainers.sorteddict.SortedDict(
        {
            key: make_annual_formula(formula, annualization_period)
            for key, formula in variable.formulas.items()
        }
    )

    return new_variable


def get_neutralized_variable(variable: variables.Variable) -> variables.Variable:
    """Return a new neutralized variable (to be used by reforms).
    A neutralized variable always returns its default value, and does not cache
    anything.
    """
    result = variable.clone()
    result.is_neutralized = True
    result.label = (
        "[Neutralized]" if variable.label is None else f"[Neutralized] {variable.label}"
    )

    return result


def _partition(
    dict: Mapping[_Key, _Value], predicate: Callable[[_Key, _Value], bool]
) -> tuple[dict[_Key, _Value], dict[_Key, _Value]]:
    true_dict = {}
    false_dict = {}

    for key, value in dict.items():
        if predicate(key, value):
            true_dict[key] = value
        else:
            false_dict[key] = value

    return true_dict, false_dict
