"""A table's column that names no variable."""


class UnknownColumnWarning(UserWarning):
    """A table's column names no variable of the system, so it is skipped.

    See ``Simulation.set_inputs_from_table``.
    """
