"""Names that country packages import to write variables, formulas and reforms.

Formula files start with ``from policyengine_core.model_api import *``. It
gathers core's classes for variables, parameters, periods, enums and reforms;
the helpers that set inputs and calculate outputs over other periods; the
period-conversion options ``ADD`` and ``DIVIDE``; short names for quantity
types and variable categories; the formula helpers of ``commons.formulas``;
some NumPy functions under short names (``max_``, ``min_``, ``not_``,
``round_``, ``select``, ``where``); and the libraries and types that formula
files read, such as ``np``, ``pd`` and ``List``.

``APPROVED_NAMES`` holds the names formula files may use. The rest of
``__all__`` is deprecated.
"""

import json
import logging
from collections.abc import Callable, Sequence
from datetime import date
from typing import Any, Dict, List, Type, TypeVar, Union, cast
from warnings import warn

import numpy
import numpy as np
import pandas as pd
from numpy import logical_not as not_
from numpy import maximum as max_
from numpy import minimum as min_
from numpy import round as round_
from numpy import select, where

from policyengine_core.commons.formulas import (
    MONTHS_IN_YEAR,
    WEEKS_IN_YEAR,
    T,
    add,
    amount_between,
    amount_over,
    and_,
    any_,
    any_of_variables,
    apply_thresholds,
    between,
    carried_over,
    clip,
    concat,
    for_each_variable,
    index_,
    inf,
    is_in,
    multiply,
    or_,
    random,
    sum_of_variables,
    switch,
    uprated,
)
from policyengine_core.enums import Enum
from policyengine_core.holders import (
    set_input_dispatch_by_period,
    set_input_divide_by_period,
)
from policyengine_core.parameters import (
    Parameter,
    ParameterNode,
    ParameterScale,
    ParameterScaleBracket,
    load_parameter_file,
)
from policyengine_core.periods import DAY, ETERNITY, MONTH, YEAR, Period, period
from policyengine_core.populations import ADD, DIVIDE, Population
from policyengine_core.projectors import Projector
from policyengine_core.reforms import Reform
from policyengine_core.simulations import (
    calculate_output_add,
    calculate_output_divide,
)
from policyengine_core.types import ArrayLike, ArrayType
from policyengine_core.variables import (
    QuantityType,
    Variable,
    VariableCategory,
)

STOCK = QuantityType.STOCK
FLOW = QuantityType.FLOW

INCOME = VariableCategory.INCOME
DEMOGRAPHIC = VariableCategory.DEMOGRAPHIC
CONSUMPTION = VariableCategory.CONSUMPTION
WEALTH = VariableCategory.WEALTH
TAX = VariableCategory.TAX
BENEFIT = VariableCategory.BENEFIT

# The approved names: the 42 country packages' files read outside tests, and
# random, which tells a formula author not to draw random values.
__all__ = [
    "ADD",
    "BENEFIT",
    "DAY",
    "DIVIDE",
    "ETERNITY",
    "FLOW",
    "MONTH",
    "MONTHS_IN_YEAR",
    "STOCK",
    "TAX",
    "WEEKS_IN_YEAR",
    "YEAR",
    "ArrayLike",
    "Callable",
    "Enum",
    "List",
    "Parameter",
    "ParameterNode",
    "Period",
    "Population",
    "Reform",
    "Type",
    "Variable",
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
APPROVED_NAMES = tuple(__all__)

# The deprecated names. A star import still hands them over, so that no
# formula file loses a name without notice. deprecated_names.toml, in
# policyengine_core/_public_names, gives each one's replacement.
__all__ += [
    "CONSUMPTION",
    "DEMOGRAPHIC",
    "INCOME",
    "WEALTH",
    "Any",
    "ArrayType",
    "Dict",
    "ParameterScale",
    "ParameterScaleBracket",
    "Projector",
    "QuantityType",
    "Sequence",
    "T",
    "TypeVar",
    "Union",
    "VariableCategory",
    "amount_between",
    "amount_over",
    "any_of_variables",
    "apply_thresholds",
    "between",
    "calculate_output_divide",
    "carried_over",
    "cast",
    "concat",
    "for_each_variable",
    "index_",
    "json",
    "load_parameter_file",
    "logging",
    "multiply",
    "or_",
    "period",
    "sum_of_variables",
    "switch",
    "uprated",
    "warn",
]
