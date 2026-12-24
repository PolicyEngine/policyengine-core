"""The ``ReadOnlySimulationError`` exception, for a change to a read-only simulation.

``refuse_on_read_only`` raises it when given a read-only simulation.
"""


class ReadOnlySimulationError(RuntimeError):
    """An operation would change a simulation made read-only.

    Raised by an operation that would change the inputs, stored values or
    tax-benefit system of a simulation after ``Simulation.make_read_only()``,
    and by its next calculation once its parameters have changed (see
    ``Simulation.make_read_only``).
    """


def refuse_on_read_only(simulation: object, operation: str) -> None:
    """Raise :class:`ReadOnlySimulationError` if ``simulation`` is read-only.

    ``operation`` names what was refused, for the message. ``simulation`` may
    be ``None``, or a stand-in object without the flag: neither is read-only.
    """
    if getattr(simulation, "read_only", False):
        msg = (
            f"{operation} would change a read-only simulation. "
            "make_read_only() was called on it, so it refuses changes to its "
            "inputs, stored values and tax-benefit system. Make the change on "
            "a branch (get_branch) or a clone instead."
        )
        raise ReadOnlySimulationError(msg)
