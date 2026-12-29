"""Variables: the ``Variable`` base class, its settings and its helpers.

Exports ``Variable`` with the ``QuantityType`` and ``VariableCategory``
constants, the value-type settings and formula name prefix from ``config``,
the ``Formula`` type alias, and the helpers that build annualized and
neutralized copies of a variable.
"""

from .config import FORMULA_NAME_PREFIX, VALUE_TYPES
from .helpers import get_annualized_variable, get_neutralized_variable
from .typing import Formula
from .variable import QuantityType, Variable, VariableCategory
