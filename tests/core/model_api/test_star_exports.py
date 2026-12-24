"""Country packages keep every name they read from ``model_api``'s star import.

Country packages start their variable files with
``from policyengine_core.model_api import *`` and read some names only through
it: policyengine-us reads ``List`` and ``Type`` that way, and policyengine-uk
reads ``numpy``. ``model_api`` lists each of these names in its ``__all__``,
the ones it imports from ``policyengine_core.commons.formulas`` included, so a
star import hands every one of them over, imports included. Style fixes in
either module must keep each name, bound to the same object.
"""

import numpy as np

import policyengine_core.commons.formulas as formulas_module
import policyengine_core.model_api as model_api_module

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

#: The names formula files may use: the 40 that policyengine-us, -uk, -canada,
#: -il or -ng read outside tests, plus ADD, DIVIDE and random.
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
