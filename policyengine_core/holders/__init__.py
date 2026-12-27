"""Store variable values: ``Holder`` and two ``set_input`` helpers.

``set_input_dispatch_by_period`` and ``set_input_divide_by_period`` store an
input set for a period other than one of a variable's own periods.
"""

from .helpers import set_input_dispatch_by_period, set_input_divide_by_period
from .holder import Holder
