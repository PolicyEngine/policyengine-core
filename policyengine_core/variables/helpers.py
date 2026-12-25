"""Build modified copies of a variable, and split a dict in two by a predicate.

``get_annualized_variable`` and ``get_neutralized_variable`` return clones of
a variable with changed formulas or behaviour; ``Variable.__init__`` uses
``_partition`` to separate formula methods from other class attributes.
"""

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

# A formula with this many arguments takes a population and a period but no
# parameters.
_FORMULA_ARGUMENTS_WITHOUT_PARAMETERS = 2


def get_annualized_variable(
    variable: variables.Variable, annualization_period: Period | None = None
) -> variables.Variable:
    """Return a clone of ``variable`` annualized for ``annualization_period``.

    When annualized, a variable's formula is only called for a January
    calculation, and the results for other months are assumed to be
    identical: for a period that starts in another month, and that
    ``annualization_period`` contains when one is given, each formula returns
    the variable's value for January of the period's year. A formula that
    takes two arguments is called without the parameters.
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
            if (
                original_formula.__code__.co_argcount
                == _FORMULA_ARGUMENTS_WITHOUT_PARAMETERS
            ):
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

    The variable is a clone of ``variable`` with ``is_neutralized`` set. A
    neutralized variable always returns its default value, and does not
    cache anything.
    """
    result = variable.clone()
    result.is_neutralized = True
    result.label = (
        "[Neutralized]" if variable.label is None else f"[Neutralized] {variable.label}"
    )

    return result


def _partition(
    mapping: Mapping[_Key, _Value], predicate: Callable[[_Key, _Value], bool]
) -> tuple[dict[_Key, _Value], dict[_Key, _Value]]:
    """Split ``mapping`` into the items ``predicate(key, value)`` accepts and the rest.

    Returns the two new dicts, accepted items first.
    """
    true_dict = {}
    false_dict = {}

    for key, value in mapping.items():
        if predicate(key, value):
            true_dict[key] = value
        else:
            false_dict[key] = value

    return true_dict, false_dict
