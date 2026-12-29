"""Country packages keep every name they read from ``model_api``'s star import.

Country packages start their variable files with
``from policyengine_core.model_api import *`` and read some names only through
it: policyengine-us reads ``List`` and ``Type`` that way, and policyengine-uk
reads ``numpy``. ``model_api`` lists each of these names in its ``__all__``,
the ones it imports from ``policyengine_core.commons.formulas`` included, so a
star import hands every one of them over, imports included. Style fixes in
either module must keep each name, bound to the same object.
"""

import types
import warnings

import numpy as np
import pytest

import policyengine_core.commons.formulas as formulas_module
import policyengine_core.model_api as model_api_module
from policyengine_core._public_names import read_public_names
from policyengine_core._public_names.deprecation import (
    CoreDeprecationWarning,
    deprecated_names,
    deprecation_message,
)

#: Every name ``model_api`` binds, as written before the style fixes.
NAMES_COUNTRY_PACKAGES_READ = [
    "ADD",
    "Any",
    "ArrayLike",
    "ArrayType",
    "BENEFIT",
    "CONSUMPTION",
    "Callable",
    "DAY",
    "DEMOGRAPHIC",
    "DIVIDE",
    "Dict",
    "ETERNITY",
    "Enum",
    "FLOW",
    "INCOME",
    "List",
    "MONTH",
    "MONTHS_IN_YEAR",
    "Parameter",
    "ParameterNode",
    "ParameterScale",
    "ParameterScaleBracket",
    "Period",
    "Population",
    "Projector",
    "QuantityType",
    "Reform",
    "STOCK",
    "Sequence",
    "T",
    "TAX",
    "Type",
    "TypeVar",
    "Union",
    "Variable",
    "VariableCategory",
    "WEALTH",
    "WEEKS_IN_YEAR",
    "YEAR",
    "add",
    "amount_between",
    "amount_over",
    "and_",
    "any_",
    "any_of_variables",
    "apply_thresholds",
    "between",
    "calculate_output_add",
    "calculate_output_divide",
    "carried_over",
    "cast",
    "clip",
    "concat",
    "date",
    "for_each_variable",
    "index_",
    "inf",
    "is_in",
    "json",
    "load_parameter_file",
    "logging",
    "max_",
    "min_",
    "multiply",
    "not_",
    "np",
    "numpy",
    "or_",
    "pd",
    "period",
    "random",
    "round_",
    "select",
    "set_input_dispatch_by_period",
    "set_input_divide_by_period",
    "sum_of_variables",
    "switch",
    "uprated",
    "warn",
    "where",
]

#: The names formula files may use: the 42 that policyengine-us, -uk, -canada,
#: -il or -ng read outside tests, plus random.
APPROVED_NAMES = [
    "ADD",
    "ArrayLike",
    "BENEFIT",
    "Callable",
    "DAY",
    "DIVIDE",
    "ETERNITY",
    "Enum",
    "FLOW",
    "List",
    "MONTH",
    "MONTHS_IN_YEAR",
    "Parameter",
    "ParameterNode",
    "Period",
    "Population",
    "Reform",
    "STOCK",
    "TAX",
    "Type",
    "Variable",
    "WEEKS_IN_YEAR",
    "YEAR",
    "add",
    "and_",
    "any_",
    "calculate_output_add",
    "clip",
    "date",
    "inf",
    "is_in",
    "max_",
    "min_",
    "not_",
    "np",
    "numpy",
    "pd",
    "random",
    "round_",
    "select",
    "set_input_dispatch_by_period",
    "set_input_divide_by_period",
    "where",
]

#: The names ``commons.formulas`` defines, which it hands to ``model_api``.
FORMULAS_NAMES = [
    "MONTHS_IN_YEAR",
    "T",
    "WEEKS_IN_YEAR",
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

MODEL_API = "policyengine_core.model_api"
#: Two people, as far as the formula helpers below read a population when they
#: are given no variables.
PEOPLE = types.SimpleNamespace(count=2, empty_array=lambda: np.zeros(2))
#: A simulation that returns what ``calculate_divide`` was asked for.
SIMULATION = types.SimpleNamespace(calculate_divide=lambda *request: request)


def value_of_added_formula(decorator):
    """Return what the formula ``decorator`` adds to a variable gives for 2026.

    The variable's value for 2025 is 100, which the formula carries over.
    """
    variable = decorator(type("rent", (), {}))
    values = {("rent", "2025"): 100}
    year = types.SimpleNamespace(last_year="2025")
    return variable.formula_2015(lambda *request: values[request], year, None)


#: The deprecated names that are core's own functions: a call of each, and the
#: value it returns.
DEPRECATED_HELPER_CALLS = {
    "amount_between": (lambda helper: helper(np.array([1, 5, 9]), 2, 6), [0, 3, 4]),
    "amount_over": (lambda helper: helper(np.array([1, 5, 9]), 2), [0, 3, 7]),
    "any_of_variables": (lambda helper: helper([])(PEOPLE, "2026", None), [0, 0]),
    "apply_thresholds": (
        lambda helper: helper(np.array([4, 6, 8]), [5, 7], [10, 15, 20]),
        [10, 15, 20],
    ),
    "between": (lambda helper: helper(np.array([1, 5, 9]), 2, 6), [False, True, False]),
    "calculate_output_divide": (
        lambda helper: helper(SIMULATION, "rent", "2026-01"),
        ["rent", "2026-01"],
    ),
    "carried_over": (value_of_added_formula, 100),
    "concat": (lambda helper: helper(np.array(["a"]), np.array(["b"])), ["ab"]),
    "for_each_variable": (lambda helper: helper(PEOPLE, "2026", []), [0, 0]),
    "index_": (
        lambda helper: helper(
            into=np.array([1, 2, 3]),
            indices=np.array([2, 0]),
            where=np.array([True, False]),
            fill=7,
        ),
        [3, 7],
    ),
    "multiply": (lambda helper: helper(PEOPLE, "2026", []), [1, 1]),
    "or_": (lambda helper: helper(PEOPLE, "2026", []), [0, 0]),
    "sum_of_variables": (lambda helper: helper([])(PEOPLE, "2026", None), [0, 0]),
    "switch": (
        lambda helper: helper(np.array([1, 2, 1]), {1: 80, 2: 90}),
        [80, 90, 80],
    ),
    "uprated": (lambda helper: value_of_added_formula(helper()), 100),
}


def test_model_api_keeps_the_names_country_packages_read():
    exposed = vars(model_api_module)
    missing = [name for name in NAMES_COUNTRY_PACKAGES_READ if name not in exposed]
    assert missing == []
    formulas = vars(formulas_module)
    rebound = [
        name
        for name in NAMES_COUNTRY_PACKAGES_READ
        if name in formulas and exposed[name] is not formulas[name]
    ]
    assert rebound == []
    assert exposed["numpy"] is np
    assert exposed["np"] is np
    assert exposed["where"] is np.where
    assert exposed["select"] is formulas["select"]
    assert exposed["select"] is np.select


def test_approved_names():
    """``model_api`` approves 43 names, and lists them first in ``__all__``.

    The other 37 names a star import used to hand over follow them, so no
    formula file loses one before core 4.0.0.
    """
    approved = getattr(model_api_module, "APPROVED_NAMES", ())
    assert sorted(approved) == sorted(APPROVED_NAMES)
    assert len(approved) == 43
    exported = getattr(model_api_module, "__all__", [])
    assert exported[:43] == list(approved)
    assert sorted(exported) == sorted(NAMES_COUNTRY_PACKAGES_READ)


def test_formulas_exports_only_the_names_it_defines():
    """A star import of ``commons.formulas`` hands over no other library's names."""
    exported = getattr(formulas_module, "__all__", ())
    assert sorted(exported) == sorted(FORMULAS_NAMES)
    different_objects = [
        name
        for name in exported
        if getattr(model_api_module, name) is not getattr(formulas_module, name)
    ]
    assert different_objects == []


def test_every_other_star_name_is_recorded():
    """The 37 names that aren't approved are in the record of deprecated names.

    The 15 that are core's own functions have a first_release, since they
    warn. The other 22 are constants, modules, other libraries' names or names
    that stay public elsewhere, whose use core can't detect.
    """
    prefix = f"{MODEL_API}."
    recorded = {
        name.removeprefix(prefix): entry
        for name, entry in deprecated_names().items()
        if name.startswith(prefix)
    }
    star_names = read_public_names()["modules"][MODEL_API]
    assert sorted(recorded) == sorted(set(star_names) - set(APPROVED_NAMES))
    assert len(recorded) == 37
    warning_names = [name for name, entry in recorded.items() if entry.first_release]
    assert sorted(warning_names) == sorted(DEPRECATED_HELPER_CALLS)
    assert len(warning_names) == 15


@pytest.mark.parametrize("name", sorted(DEPRECATED_HELPER_CALLS))
def test_unused_formula_helpers_warn(name):
    """Each deprecated helper warns once when it is called, and still works."""
    call, expected = DEPRECATED_HELPER_CALLS[name]
    helper = getattr(model_api_module, name)
    with pytest.warns(CoreDeprecationWarning) as caught:
        result = call(helper)
    assert [str(warning.message) for warning in caught] == [
        deprecation_message(f"{MODEL_API}.{name}")
    ]
    assert caught[0].filename == __file__
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(("name", "expected"), [("add", 0), ("any_", 0), ("and_", 1)])
def test_approved_combination_helpers_do_not_warn(name, expected):
    """The approved helpers share code with deprecated ones, and don't warn."""
    helper = getattr(model_api_module, name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", CoreDeprecationWarning)
        result = helper(PEOPLE, "2026", [])
    assert [
        warning for warning in caught if warning.category is CoreDeprecationWarning
    ] == []
    np.testing.assert_array_equal(result, [expected, expected])
