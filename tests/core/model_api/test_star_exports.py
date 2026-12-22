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
