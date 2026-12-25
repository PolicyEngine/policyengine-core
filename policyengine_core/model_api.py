"""Names that country packages import to write variables, formulas and reforms.

It gathers core's classes for variables, parameters, periods, enums and
reforms; the helpers that set inputs and calculate outputs over other periods;
the period-conversion options ``ADD`` and ``DIVIDE``; short names for quantity
types and variable categories; the formula helpers of ``commons.formulas``;
and some NumPy functions under short names (``max_``, ``min_``, ``not_``,
``round_``, ``select``, ``where``).
"""

from datetime import date

from numpy import logical_not as not_
from numpy import maximum as max_
from numpy import minimum as min_
from numpy import round as round_
from numpy import select, where

# The names only commons.formulas binds, which this module used to take with
# a star import. The names both modules bind are the same objects.
from policyengine_core.commons.formulas import (
    MONTHS_IN_YEAR,
    WEEKS_IN_YEAR,
    Any,
    ArrayLike,
    ArrayType,
    Callable,
    Dict,
    List,
    Period,
    Population,
    Projector,
    Sequence,
    T,
    Type,
    TypeVar,
    Union,
    add,
    amount_between,
    amount_over,
    and_,
    any_,
    any_of_variables,
    apply_thresholds,
    between,
    carried_over,
    cast,
    clip,
    concat,
    for_each_variable,
    index_,
    inf,
    is_in,
    json,
    logging,
    multiply,
    np,
    numpy,
    or_,
    pd,
    random,
    sum_of_variables,
    switch,
    uprated,
    warn,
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
from policyengine_core.periods import DAY, ETERNITY, MONTH, YEAR, period
from policyengine_core.populations import ADD, DIVIDE
from policyengine_core.reforms import Reform
from policyengine_core.simulations import (
    calculate_output_add,
    calculate_output_divide,
)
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

# Every name a star import of this module handed over before it declared
# __all__, so that declaring it changes no formula file's names.
__all__ = [
    "ADD",
    "BENEFIT",
    "CONSUMPTION",
    "DAY",
    "DEMOGRAPHIC",
    "DIVIDE",
    "ETERNITY",
    "FLOW",
    "INCOME",
    "MONTH",
    "MONTHS_IN_YEAR",
    "STOCK",
    "TAX",
    "WEALTH",
    "WEEKS_IN_YEAR",
    "YEAR",
    "Any",
    "ArrayLike",
    "ArrayType",
    "Callable",
    "Dict",
    "Enum",
    "List",
    "Parameter",
    "ParameterNode",
    "ParameterScale",
    "ParameterScaleBracket",
    "Period",
    "Population",
    "Projector",
    "QuantityType",
    "Reform",
    "Sequence",
    "T",
    "Type",
    "TypeVar",
    "Union",
    "Variable",
    "VariableCategory",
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
