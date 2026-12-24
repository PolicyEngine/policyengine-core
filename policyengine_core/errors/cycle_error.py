"""The ``CycleError`` exception, for a circular definition of a variable.

A simulation raises it when calculating a variable for a period needs the same
variable for the same period.
"""


class CycleError(Exception):
    """Simulation error."""
