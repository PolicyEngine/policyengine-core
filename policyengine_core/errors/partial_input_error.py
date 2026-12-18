"""What goes wrong where only some records supplied a value."""


class PartialInputError(Exception):
    """Only some records supplied the value, and it has not been calculated.

    ``Holder.get_array`` raises it rather than return ``None``, which would
    read as no input, and lose the values supplied. It is not a ``ValueError``,
    so that code ignoring those does not lose them either. See
    ``policyengine_core.holders.partial_inputs``.
    """


class PartialInputNotCarriedWarning(UserWarning):
    """A later year with no formula does not take an earlier partial input."""
