"""The ``SpiralError`` exception, for a variable whose calculation nests too deeply.

A simulation raises it when calculating a variable needs the same variable for
other periods, nested at least ``max_spiral_loops`` times.
"""


class SpiralError(Exception):
    """Simulation error."""


class SpiralLimitWarning(UserWarning):
    """A calculation used the default before reaching an earlier input."""
